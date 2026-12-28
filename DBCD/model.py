import torch
import torch.nn.functional as F
from torch import nn

# =============================================================
# Custom Backbone designed for food segmentation
# "FoodNeXt-LK" — a light ConvNeXt-style CNN with large‑kernel
# depthwise convs + Squeeze-Excitation, 4 stages (1/4, 1/8, 1/16, 1/32)
# =============================================================


class SqueezeExcite(nn.Module):
    def __init__(self, ch, r=16):
        super().__init__()
        hidden = max(ch // r, 4)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc1 = nn.Conv2d(ch, hidden, 1)
        self.fc2 = nn.Conv2d(hidden, ch, 1)

    def forward(self, x):
        w = self.pool(x)
        w = F.relu(self.fc1(w), inplace=True)
        w = torch.sigmoid(self.fc2(w))
        return x * w


class DWLargeKernelBlock(nn.Module):
    """Inverted residual with depthwise large-kernel convolution (k=7/9), SE, and 1x1 pointwise convs. Inspired by
    ConvNeXt/RepLK/MBConv families.
    """

    def __init__(self, in_ch, out_ch, k=7, stride=1, exp_ratio=4, se_ratio=16, drop_path=0.0):
        super().__init__()
        mid = int(in_ch * exp_ratio)
        self.stride = stride
        self.expand = nn.Conv2d(in_ch, mid, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(mid)
        self.dw = nn.Conv2d(mid, mid, k, stride=stride, padding=k // 2, groups=mid, bias=False)
        self.bn2 = nn.BatchNorm2d(mid)
        self.se = SqueezeExcite(mid, r=se_ratio)
        self.project = nn.Conv2d(mid, out_ch, 1, bias=False)
        self.bn3 = nn.BatchNorm2d(out_ch)
        self.act = nn.GELU()
        self.use_res = stride == 1 and in_ch == out_ch
        self.drop_path = DropPath(drop_path) if drop_path > 0 else nn.Identity()

    def forward(self, x):
        identity = x
        x = self.act(self.bn1(self.expand(x)))
        x = self.act(self.bn2(self.dw(x)))
        x = self.se(x)
        x = self.bn3(self.project(x))
        if self.use_res:
            x = identity + self.drop_path(x)
        return self.act(x)


class DropPath(nn.Module):
    """Stochastic depth per sample (when applied in main path of residual blocks)."""

    def __init__(self, drop_prob=0.0):
        super().__init__()
        self.drop_prob = drop_prob

    def forward(self, x):
        if self.drop_prob == 0.0 or not self.training:
            return x
        keep_prob = 1 - self.drop_prob
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        random_tensor = keep_prob + torch.rand(shape, dtype=x.dtype, device=x.device)
        random_tensor.floor_()
        return x.div(keep_prob) * random_tensor


class FoodNeXtLK(nn.Module):
    """Custom backbone: - Stem: /4 resolution - Stage1: /4 -> c1 - Stage2: /8 -> c2 - Stage3: /16 -> c3 - Stage4: /32 ->
    c4 channels = [64, 128, 256, 512].
    """

    def __init__(
        self,
        in_ch=3,
        channels=(64, 128, 256, 512),
        depths=(2, 2, 3, 2),
        kernels=(7, 7, 9, 9),
        exp_ratio=4,
        se_ratio=16,
        drop_path_rate=0.1,
    ):
        super().__init__()
        c1, c2, c3, c4 = channels
        d1, d2, d3, d4 = depths
        k1, k2, k3, k4 = kernels
        # Stem to /4
        self.stem = nn.Sequential(
            nn.Conv2d(in_ch, c1 // 2, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(c1 // 2),
            nn.GELU(),
            nn.Conv2d(c1 // 2, c1, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(c1),
            nn.GELU(),
        )
        dp_rates = torch.linspace(0, drop_path_rate, d1 + d2 + d3 + d4).tolist()
        idx = 0
        # Stage1 (/4)
        self.stage1 = nn.Sequential(
            *[
                DWLargeKernelBlock(
                    c1 if i == 0 else c1,
                    c1,
                    k=k1,
                    stride=1,
                    exp_ratio=exp_ratio,
                    se_ratio=se_ratio,
                    drop_path=dp_rates[idx + i],
                )
                for i in range(d1)
            ]
        )
        idx += d1
        # Stage2 (/8)
        self.down2 = nn.Conv2d(c1, c2, 3, stride=2, padding=1, bias=False)
        self.down2_bn = nn.BatchNorm2d(c2)
        self.stage2 = nn.Sequential(
            *[
                DWLargeKernelBlock(
                    c2 if i == 0 else c2,
                    c2,
                    k=k2,
                    stride=1,
                    exp_ratio=exp_ratio,
                    se_ratio=se_ratio,
                    drop_path=dp_rates[idx + i],
                )
                for i in range(d2)
            ]
        )
        idx += d2
        # Stage3 (/16)
        self.down3 = nn.Conv2d(c2, c3, 3, stride=2, padding=1, bias=False)
        self.down3_bn = nn.BatchNorm2d(c3)
        self.stage3 = nn.Sequential(
            *[
                DWLargeKernelBlock(
                    c3 if i == 0 else c3,
                    c3,
                    k=k3,
                    stride=1,
                    exp_ratio=exp_ratio,
                    se_ratio=se_ratio,
                    drop_path=dp_rates[idx + i],
                )
                for i in range(d3)
            ]
        )
        idx += d3
        # Stage4 (/32)
        self.down4 = nn.Conv2d(c3, c4, 3, stride=2, padding=1, bias=False)
        self.down4_bn = nn.BatchNorm2d(c4)
        self.stage4 = nn.Sequential(
            *[
                DWLargeKernelBlock(
                    c4 if i == 0 else c4,
                    c4,
                    k=k4,
                    stride=1,
                    exp_ratio=exp_ratio,
                    se_ratio=se_ratio,
                    drop_path=dp_rates[idx + i],
                )
                for i in range(d4)
            ]
        )
        self.out_channels = channels

    def forward(self, x):
        x = self.stem(x)  # /4
        c1 = self.stage1(x)  # /4
        x = F.gelu(self.down2_bn(self.down2(c1)))
        c2 = self.stage2(x)  # /8
        x = F.gelu(self.down3_bn(self.down3(c2)))
        c3 = self.stage3(x)  # /16
        x = F.gelu(self.down4_bn(self.down4(c3)))
        c4 = self.stage4(x)  # /32
        return [c1, c2, c3, c4]


# =============================================================
# Context & decoder modules (from DBCD design)
# =============================================================


class Squeeze(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.conv(x)


class ASPP(nn.Module):
    def __init__(self, in_channels, out_channels, atrous_rates=(3, 6, 12)):
        super().__init__()
        modules = [
            nn.Sequential(
                nn.Conv2d(in_channels, out_channels, 1, bias=False),
                nn.BatchNorm2d(out_channels),
                nn.ReLU(inplace=True),
            )
        ]
        for r in atrous_rates:
            modules.append(
                nn.Sequential(
                    nn.Conv2d(in_channels, out_channels, 3, padding=r, dilation=r, bias=False),
                    nn.BatchNorm2d(out_channels),
                    nn.ReLU(inplace=True),
                )
            )
        self.convs = nn.ModuleList(modules)
        self.project = nn.Sequential(
            nn.Conv2d(len(modules) * out_channels, out_channels, 1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Dropout(0.1),
        )

    def forward(self, x):
        feats = [m(x) for m in self.convs]
        x = torch.cat(feats, dim=1)
        return self.project(x)


class PPM(nn.Module):
    def __init__(self, in_channels, out_channels, pool_scales=(1, 2, 3, 6)):
        super().__init__()
        self.stages = nn.ModuleList(
            [
                nn.Sequential(
                    nn.AdaptiveAvgPool2d(s),
                    nn.Conv2d(in_channels, out_channels, 1, bias=False),
                    nn.BatchNorm2d(out_channels),
                    nn.ReLU(inplace=True),
                )
                for s in pool_scales
            ]
        )
        self.identity = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )
        self.proj = nn.Sequential(
            nn.Conv2d(out_channels * (len(pool_scales) + 1), out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        size = x.shape[-2:]
        feats = [self.identity(x)]
        feats += [F.interpolate(m(x), size, mode="bilinear", align_corners=False) for m in self.stages]
        return self.proj(torch.cat(feats, dim=1))


class AttentionFusionSoftmax(nn.Module):
    def __init__(self, ch_high, ch_low, ch_out):
        super().__init__()
        self.proj_high = Squeeze(ch_high, ch_out)
        self.proj_low = Squeeze(ch_low, ch_out)
        self.attn = nn.Sequential(
            nn.Conv2d(ch_out * 2, ch_out, 3, padding=1, bias=False),
            nn.BatchNorm2d(ch_out),
            nn.ReLU(inplace=True),
            nn.Conv2d(ch_out, 2, 1, bias=False),
        )

    def forward(self, feat_high, feat_low):
        feat_low = F.interpolate(feat_low, size=feat_high.shape[-2:], mode="bilinear", align_corners=False)
        h = self.proj_high(feat_high)
        l = self.proj_low(feat_low)
        w = torch.softmax(self.attn(torch.cat([h, l], dim=1)), dim=1)
        return h * w[:, 0:1] + l * w[:, 1:2]


class DepthwiseSeparableConv(nn.Module):
    def __init__(self, in_ch, out_ch, k=3, s=1, p=1):
        super().__init__()
        self.dw = nn.Sequential(
            nn.Conv2d(in_ch, in_ch, k, s, p, groups=in_ch, bias=False),
            nn.BatchNorm2d(in_ch),
            nn.ReLU(inplace=True),
        )
        self.pw = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 1, 1, 0, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.pw(self.dw(x))


class BoundaryFlow(nn.Module):
    def __init__(self, c1, c2, mid_ch=128, out_ch=128):
        super().__init__()
        self.c1_proj = DepthwiseSeparableConv(c1, mid_ch, 3, 1, 1)
        self.c2_proj = DepthwiseSeparableConv(c2, mid_ch, 1, 1, 0)
        self.fuse = DepthwiseSeparableConv(mid_ch * 2, out_ch, 3, 1, 1)
        self.edge_att = nn.Sequential(
            nn.Conv2d(out_ch, out_ch // 2, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch // 2),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch // 2, 1, 1),
            nn.Sigmoid(),
        )
        self.boundary_head = nn.Sequential(
            nn.Conv2d(out_ch, out_ch // 2, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch // 2),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch // 2, 1, 1),
        )

    def forward(self, c1, c2):
        c2u = F.interpolate(c2, size=c1.shape[-2:], mode="bilinear", align_corners=False)
        f1 = self.c1_proj(c1)
        f2 = self.c2_proj(c2u)
        x = torch.cat([f1, f2], dim=1)
        x = self.fuse(x)
        edge_mask = self.edge_att(x)
        boundary_logits = self.boundary_head(x)
        return x, edge_mask, boundary_logits


class SemanticFlow(nn.Module):
    def __init__(self, c3, c4, aspp_out=256, ppm_out=256, fused_out=256):
        super().__init__()
        self.aspp = ASPP(c3, aspp_out, atrous_rates=(3, 6, 12))
        self.ppm = PPM(c4, ppm_out, pool_scales=(1, 2, 3, 6))
        self.fuse = AttentionFusionSoftmax(aspp_out, ppm_out, fused_out)

    def forward(self, c3, c4):
        a = self.aspp(c3)
        p = self.ppm(c4)
        f = self.fuse(a, p)
        return f, a, p


class CrossGuidance(nn.Module):
    def __init__(self, ch_sem, ch_bnd, alpha=0.7, beta=0.7):
        super().__init__()
        self.alpha = alpha
        self.beta = beta
        self.sem_gate = nn.Sequential(
            nn.Conv2d(ch_sem, ch_sem, 1, bias=False),
            nn.BatchNorm2d(ch_sem),
            nn.ReLU(inplace=True),
            nn.Conv2d(ch_sem, 1, 1),
            nn.Sigmoid(),
        )
        self.bnd_gate = nn.Sequential(
            nn.Conv2d(ch_bnd, ch_bnd, 1, bias=False),
            nn.BatchNorm2d(ch_bnd),
            nn.ReLU(inplace=True),
            nn.Conv2d(ch_bnd, 1, 1),
            nn.Sigmoid(),
        )

    def forward(self, sem_feat, bnd_feat, edge_mask):
        sem_refined = sem_feat * (1 + self.alpha * edge_mask)
        s_gate = self.sem_gate(sem_feat)
        bnd_refined = bnd_feat * (1 + self.beta * s_gate)
        b_gate = self.bnd_gate(bnd_feat)
        bnd_refined = bnd_refined * (0.5 + 0.5 * b_gate)
        return sem_refined, bnd_refined


class AuxiliaryHead(nn.Module):
    def __init__(self, in_ch, num_classes):
        super().__init__()
        mid = max(in_ch // 4, 32)
        self.head = nn.Sequential(
            nn.Conv2d(in_ch, mid, 3, padding=1, bias=False),
            nn.BatchNorm2d(mid),
            nn.ReLU(inplace=True),
            nn.Dropout(0.1),
            nn.Conv2d(mid, num_classes, 1),
        )

    def forward(self, x):
        return self.head(x)


# =============================================================
# Main model: DBCD with custom FoodNeXt-LK backbone
# =============================================================


class DBCD(nn.Module):
    def __init__(self, num_classes=104, backbone_channels=(64, 128, 256, 512), sem_out=256, bnd_mid=128, bnd_out=128):
        super().__init__()
        # Backbone
        self.backbone = FoodNeXtLK(channels=backbone_channels)
        c1, c2, c3, c4 = backbone_channels
        # Streams
        self.semantic = SemanticFlow(c3, c4, aspp_out=sem_out, ppm_out=sem_out, fused_out=sem_out)
        self.boundary = BoundaryFlow(c1, c2, mid_ch=bnd_mid, out_ch=bnd_out)
        # Cross (operate at C2 scale -> 1/8)
        self.cross = CrossGuidance(ch_sem=sem_out, ch_bnd=bnd_out, alpha=0.7, beta=0.7)
        self.sem_align_to_c2 = nn.Sequential(
            nn.Conv2d(sem_out, sem_out, 3, padding=1, bias=False), nn.BatchNorm2d(sem_out), nn.ReLU(inplace=True)
        )
        self.bnd_align_to_c2 = nn.Sequential(
            nn.Conv2d(bnd_out, bnd_out, 3, padding=1, bias=False), nn.BatchNorm2d(bnd_out), nn.ReLU(inplace=True)
        )
        # Heads
        head_in = sem_out + bnd_out
        self.final_proj = nn.Sequential(
            DepthwiseSeparableConv(head_in, 256, 3, 1, 1),
            DepthwiseSeparableConv(256, 256, 3, 1, 1),
        )
        self.seg_head = nn.Conv2d(256, num_classes, 1)
        self.boundary_logits_refine = nn.Sequential(
            DepthwiseSeparableConv(bnd_out, bnd_out // 2, 3, 1, 1),
            nn.Conv2d(bnd_out // 2, 1, 1),
        )
        self.aux_head = AuxiliaryHead(c3, num_classes)

    def forward(self, images):
        _N, _, H, W = images.shape
        c1, c2, c3, c4 = self.backbone(images)
        # Semantic (1/16 -> up to 1/8)
        sem_fused, _, _ = self.semantic(c3, c4)
        sem_up = F.interpolate(sem_fused, size=c2.shape[-2:], mode="bilinear", align_corners=False)
        sem_up = self.sem_align_to_c2(sem_up)
        # Boundary (1/4 -> down to 1/8)
        bnd_feat_raw, edge_mask_1x, _ = self.boundary(c1, c2)
        bnd_to_c2 = F.interpolate(bnd_feat_raw, size=c2.shape[-2:], mode="bilinear", align_corners=False)
        bnd_to_c2 = self.bnd_align_to_c2(bnd_to_c2)
        edge_mask_c2 = F.interpolate(edge_mask_1x, size=c2.shape[-2:], mode="bilinear", align_corners=False)
        # Cross guidance
        sem_refined, bnd_refined = self.cross(sem_up, bnd_to_c2, edge_mask_c2)
        # Heads
        fused = torch.cat([sem_refined, bnd_refined], dim=1)
        fused = self.final_proj(fused)
        seg_logits = self.seg_head(fused)
        bnd_logits_c2 = self.boundary_logits_refine(bnd_refined)
        # Upsample to input size; aux from C3
        seg_logits = F.interpolate(seg_logits, size=(H, W), mode="bilinear", align_corners=False)
        boundary_logits = F.interpolate(bnd_logits_c2, size=(H, W), mode="bilinear", align_corners=False)
        aux_logits = F.interpolate(self.aux_head(c3), size=(H, W), mode="bilinear", align_corners=False)
        return seg_logits, boundary_logits.squeeze(1), aux_logits


# =============================================================
# Quick sanity test
# =============================================================
if __name__ == "__main__":
    x = torch.randn(1, 3, 512, 512)
    model = DBCD(num_classes=104)
    with torch.no_grad():
        y = model(x)
    for i, t in enumerate(y):
        print(f"out[{i}] ->", t.shape)
