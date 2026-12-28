import timm
import torch
import torch.nn.functional as F
from torch import nn
from torchvision.ops import FeaturePyramidNetwork


# --------- small utils ----------
def Norm(c, sync=False):
    return nn.SyncBatchNorm(c) if sync else nn.BatchNorm2d(c)


def conv_bn_relu(cin, cout, k, s=1, p=None, d=1, groups=1, sync=False):
    if p is None:
        p = (k // 2) * d
    return nn.Sequential(
        nn.Conv2d(cin, cout, k, s, p, dilation=d, groups=groups, bias=False), Norm(cout, sync), nn.ReLU(inplace=True)
    )


# --------- 1) SSP: Scale-Selective Pooling ----------
class SSP(nn.Module):
    """像素级尺度选择：S 个空洞率的 depthwise-separable conv + 1x1融合，最后用 softmax 输出每个像素对各尺度的权重。 返回：(fused, scale_weights).
    """

    def __init__(self, cin, cout, rates=(1, 3, 6, 12), sync=False):
        super().__init__()
        self.branches = nn.ModuleList(
            [
                nn.Sequential(
                    conv_bn_relu(cin, cin, 3, d=r, groups=cin, sync=sync),  # depthwise
                    conv_bn_relu(cin, cout, 1, sync=sync),  # pointwise
                )
                for r in rates
            ]
        )
        self.gate = nn.Conv2d(cout * len(rates), len(rates), 1, bias=True)
        self.proj = conv_bn_relu(cout * len(rates), cout, 1, sync=sync)
        self.rates = rates

    def forward(self, x):
        feats = [b(x) for b in self.branches]  # list of [B,cout,h,w]
        cat = torch.cat(feats, dim=1)  # [B,cout*S,h,w]
        logits = self.gate(cat)  # [B,S,h,w]
        weights = torch.softmax(logits, dim=1)  # per-pixel scale weights
        # 按尺度权重重构融合特征
        B, _, H, W = cat.shape
        S = len(self.rates)
        cat_reshaped = cat.view(B, S, -1, H, W)  # [B,S,cout,h,w]
        fused = (weights.unsqueeze(2) * cat_reshaped).sum(dim=1)  # [B,cout,h,w]
        fused = self.proj(torch.cat(feats, dim=1)) + fused
        return fused, weights


# --------- 2) TGC: Tokenized Global Context ----------
class TGC(nn.Module):
    """将 c4 池化成 T 个 token（g×g 网格），用轻量 cross-attn 与中层特征交互。 返回：(contexted, attn_maps) 其中 attn_maps: [B,T,h,w].
    """

    def __init__(self, c_mid, c_deep, cout, grid=7, sync=False):
        super().__init__()
        self.grid = grid
        self.q = conv_bn_relu(c_mid, cout, 1, sync=sync)  # pixel queries
        self.k = conv_bn_relu(c_deep, cout, 1, sync=sync)  # token keys
        self.v = conv_bn_relu(c_deep, cout, 1, sync=sync)  # token values
        self.out = conv_bn_relu(cout * 2, cout, 1, sync=sync)

    def forward(self, c_mid, c_deep):
        H, W = c_mid.shape[-2:]
        # tokens from deep
        tokens = F.adaptive_avg_pool2d(c_deep, (self.grid, self.grid))  # [B,C,g,g]
        K = self.k(tokens)  # [B,cout,g,g]
        V = self.v(tokens)  # [B,cout,g,g]
        B, C, g, _ = K.shape
        T = g * g

        Q = self.q(c_mid)  # [B,cout,H,W]

        # flatten tokens
        K.view(B, C, T)  # [B,C,T]
        Vf = V.view(B, C, T)  # [B,C,T]
        Q.view(B, C, H * W)  # [B,C,HW]

        # attention: per-pixel dot with tokens
        # Reshape Q to (B, C, H*W) and K to (B, C, T)
        # Then perform batch matrix multiplication (B, H*W, C) @ (B, C, T) -> (B, H*W, T)
        # This is equivalent to einsum('bchw,bct->bhtw', Q, K) but more explicit for matrix mult
        att = torch.bmm(Q.view(B, C, H * W).permute(0, 2, 1), K.view(B, C, T)) / (C**0.5)  # [B, HW, T]
        att = att.permute(0, 2, 1).view(B, T, H, W)  # [B, T, H, W]

        att_soft = torch.softmax(att, dim=1)  # [B,T,H,W]

        # aggregate token values
        # Reshape att_soft to (B, T, H*W) and Vf to (B, C, T)
        # Then perform batch matrix multiplication (B, C, T) @ (B, T, H*W) -> (B, C, H*W)
        ctx = torch.bmm(Vf, att_soft.view(B, T, H * W))  # [B, C, HW]
        ctx = ctx.view(B, C, H, W)  # [B, C, H, W]

        out = self.out(torch.cat([Q, ctx], dim=1))  # [B,C,H,W]
        return out, att_soft


# --------- 3) TriGate: 三源可解释融合 ----------
class TriGate(nn.Module):
    """将 {low, mid, global} 三源融合：输出权重 [B,3,h,w] 与融合结果。."""

    def __init__(self, clow, cmid, cglob, cout, sync=False):
        super().__init__()
        self.pl = conv_bn_relu(clow, cout, 1, sync=sync)
        self.pm = conv_bn_relu(cmid, cout, 1, sync=sync)
        self.pg = conv_bn_relu(cglob, cout, 1, sync=sync)
        self.gate = nn.Conv2d(cout * 3, 3, 1, bias=True)

    def forward(self, low, mid, glob):
        H, W = mid.shape[-2:]
        if low.shape[-2:] != (H, W):
            low = F.interpolate(low, (H, W), mode="bilinear", align_corners=False)
        if glob.shape[-2:] != (H, W):
            glob = F.interpolate(glob, (H, W), mode="bilinear", align_corners=False)

        L = self.pl(low)
        M = self.pm(mid)
        G = self.pg(glob)
        cat = torch.cat([L, M, G], dim=1)
        logits = self.gate(cat)  # [B,3,H,W]
        w = torch.softmax(logits, dim=1)  # [B,3,H,W]
        fused = L * w[:, 0:1] + M * w[:, 1:2] + G * w[:, 2:3]
        return fused, w


# --------- 4) ProtoDecoder: 原型可解释解码 ----------
class ProtoDecoder(nn.Module):
    """每类 K 个原型，使用归一化卷积当作原型相似度（cosine conv）。 输出：(seg_logits, proto_maps, top_proto)。.
    """

    def __init__(self, cin, num_classes, K=2):
        super().__init__()
        self.num_classes = num_classes
        self.K = K
        self.weight = nn.Parameter(torch.randn(num_classes * K, cin, 1, 1))
        nn.init.kaiming_normal_(self.weight, nonlinearity="relu")
        self.bias = nn.Parameter(torch.zeros(num_classes))

    def forward(self, x):
        # cosine conv
        w = F.normalize(self.weight, dim=1)
        x_n = F.normalize(x, dim=1)
        proto_maps = F.conv2d(x_n, w)  # [B, C*K, H, W]

        # 组内池化得到类 logit（简单：每类取 K 个原型的 max 或 mean）
        B, _, H, W = proto_maps.shape
        pm = proto_maps.view(B, self.num_classes, self.K, H, W)
        cls_maps = pm.max(dim=2).values  # [B, C, H, W]  (也可 mean)

        seg_logits = cls_maps + self.bias.view(1, -1, 1, 1)

        # 选出每张图 top 原型（便于可视化回溯）
        with torch.no_grad():
            # Ensure that the dimensions for amax are correct
            # pm is [B, num_classes, K, H, W]
            # We want to get the max score for each class across K prototypes and spatial dimensions
            # This should result in [B, num_classes]
            scores = pm.amax(dim=(2, 3, 4))  # [B, C]
            top_idx = scores.topk(k=min(5, self.num_classes), dim=1).indices  # [B,top]
            # top_prototypes should be a list of lists of (cls, pid, score)
            # For simplicity, I'll just return the class index for now, as requested in the explain dict
            # If more detailed info is needed, this part can be expanded.
            top_prototypes_list = []
            for b_idx in range(B):
                batch_top_protos = []
                for i, cls_idx in enumerate(top_idx[b_idx]):
                    # Find the prototype ID (pid) and its score for this class
                    # This is a simplified representation. A full implementation might track
                    # which specific prototype (out of K) was max, and its spatial location.
                    # For now, just returning the class index is sufficient for 'top_prototypes'
                    # as per the explain dict's example.
                    batch_top_protos.append(
                        (cls_idx.item(), -1, scores[b_idx, cls_idx].item())
                    )  # -1 for pid placeholder
                top_prototypes_list.append(batch_top_protos)

        return seg_logits, proto_maps.detach(), top_prototypes_list


# --------- X-Head (Unified & Explainable) ----------
class XHead(nn.Module):
    def __init__(
        self,
        in_channels=(96, 192, 384, 768),
        fpn_out=128,
        ssp_out=192,
        tgc_out=192,
        fuse_out=192,
        head_mid=192,
        num_classes=104,
        proto_k=2,
        sync=False,
    ):
        super().__init__()
        self.fpn_out = fpn_out  # Store fpn_out as an attribute
        _c1, _c2, c3, c4 = in_channels

        # 低层细节聚合（轻FPN：只收敛到一个尺度）
        self.low_align = FeaturePyramidNetwork([in_channels[0], in_channels[1]], fpn_out)
        # Layer to reduce channels after concatenating FPN outputs
        self.low_align_reducer = conv_bn_relu(fpn_out * 2, fpn_out, 1, sync=sync)

        # 中层 SSP
        self.ssp = SSP(c3, ssp_out, rates=(1, 3, 6, 12), sync=sync)

        # 全局：TGC （使用 c3 作为 pixel query，c4 作为 token 来源）
        self.tgc = TGC(c_mid=c3, c_deep=c4, cout=tgc_out, grid=7, sync=sync)

        # 三源融合
        self.tri = TriGate(fpn_out, ssp_out, tgc_out, fuse_out, sync=sync)

        # 共享表示
        self.shared = conv_bn_relu(fuse_out, head_mid, 3, sync=sync)

        # heads
        self.seg_head = ProtoDecoder(head_mid, num_classes, K=proto_k)
        self.boundary_head = nn.Sequential(
            conv_bn_relu(head_mid, head_mid // 4, 3, sync=sync), nn.Conv2d(head_mid // 4, 1, 1)
        )
        self.aux_head = nn.Sequential(
            conv_bn_relu(c3, c3 // 4, 3, sync=sync), nn.Dropout(0.1), nn.Conv2d(c3 // 4, num_classes, 1)
        )

    def forward(self, feats, out_size=None):
        c1, c2, c3, c4 = feats

        # Always permute from HWC to CHW as timm Swin returns HWC
        c1, c2, c3, c4 = [t.permute(0, 3, 1, 2) for t in (c1, c2, c3, c4)]

        # 低层 FPN 聚合
        low_dict = self.low_align({"l1": c1, "l2": c2})

        target_h, target_w = low_dict["l1"].shape[-2:]

        low_aligned = [
            low_dict["l1"],
            F.interpolate(low_dict["l2"], (target_h, target_w), mode="bilinear", align_corners=False),
        ]
        low = torch.cat(low_aligned, dim=1)  # [B, fpn_out + fpn_out, h, w]

        low = self.low_align_reducer(low)  # Use the defined reducer module

        # 中层 SSP
        ssp, scale_w = self.ssp(c3)  # [B,ssp_out,h3,w3], [B,S,h3,w3]

        # 全局 TGC（用 c3 做 Q，c4 提供 token K/V）
        glob, g_attn = self.tgc(c3, c4)  # [B,tgc_out,h3,w3], [B,T,h3,w3]

        # 三源融合
        fused, tri_w = self.tri(low, ssp, glob)  # [B,fuse_out,h3,w3], [B,3,h3,w3]

        # 共享表示
        shared = self.shared(fused)

        # 输出 heads
        seg_logits, proto_maps, top_proto = self.seg_head(shared)
        boundary_logits = self.boundary_head(shared)
        aux_logits = self.aux_head(c3)

        explain = {
            "trigate_weights": tri_w.detach(),
            "scale_weights": scale_w.detach(),
            "global_attn": g_attn.detach(),
            "boundary_conf": torch.sigmoid(boundary_logits).detach(),
            "proto_maps": proto_maps,  # [B,C*K,h,w]
            "top_prototypes": top_proto,  # [B,top]
        }

        if out_size is not None:
            seg_logits = F.interpolate(seg_logits, out_size, mode="bilinear", align_corners=False)
            boundary_logits = F.interpolate(boundary_logits, out_size, mode="bilinear", align_corners=False)
            aux_logits = F.interpolate(aux_logits, out_size, mode="bilinear", align_corners=False)

        return seg_logits, boundary_logits, aux_logits, explain


class XHeadModel(nn.Module):
    def __init__(
        self,
        backbone_name="swin_base_patch4_window7_224",
        pretrained=True,
        num_classes=104,
        fpn_out=192,
        ssp_out=256,
        tgc_out=256,
        fuse_out=256,
        head_mid=256,
        proto_k=2,
        sync_bn=False,
    ):
        super().__init__()
        self.backbone = self._build_backbone(backbone_name, pretrained)

        # Get feature channel dimensions from backbone
        feature_info = self.backbone.feature_info
        in_channels = [info["num_chs"] for info in feature_info]

        self.x_head = XHead(
            in_channels=in_channels,
            fpn_out=fpn_out,
            ssp_out=ssp_out,
            tgc_out=tgc_out,
            fuse_out=fuse_out,
            head_mid=head_mid,
            num_classes=num_classes,
            proto_k=proto_k,
            sync=sync_bn,
        )

    def _build_backbone(self, backbone_name, pretrained):
        # This function is adapted from the original model.py
        # It assumes a timm backbone that returns feature maps.
        # For Swin Transformer, ensure it's configured to return features from multiple stages.
        # timm.create_model(..., features_only=True) is usually the way.

        # Example for Swin:
        if "swin" in backbone_name:
            backbone = timm.create_model(
                backbone_name, pretrained=pretrained, features_only=True, out_indices=(0, 1, 2, 3)
            )
        elif "efficientnet" in backbone_name:
            backbone = timm.create_model(
                backbone_name, pretrained=pretrained, features_only=True, out_indices=(1, 2, 3, 4)
            )  # c1,c2,c3,c4 for effnet
        else:
            raise ValueError(f"Unsupported backbone: {backbone_name}")
        return backbone

    def forward(self, x):
        # Store original input size for final upsampling
        original_size = x.shape[-2:]

        # Resize input to backbone's expected size (224x224 for swin_base_patch4_window7_224)
        # This is a temporary resize for the backbone input only
        if original_size != (224, 224):
            x_resized = F.interpolate(x, size=(224, 224), mode="bilinear", align_corners=False)
        else:
            x_resized = x

        # Get features from backbone
        features = self.backbone(x_resized)  # Should return a list of c1, c2, c3, c4

        # Pass features to XHead, and specify original_size for final upsampling
        seg_logits, boundary_logits, aux_logits, explain = self.x_head(features, out_size=original_size)

        return seg_logits, boundary_logits, aux_logits, explain
