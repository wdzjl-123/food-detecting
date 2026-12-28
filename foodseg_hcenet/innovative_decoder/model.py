import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    import timm
    TIMM_AVAILABLE = True
except Exception:
    TIMM_AVAILABLE = False

# -------------------------
# Utility Blocks / Helpers
# -------------------------
class ConvBNReLU(nn.Module):
    def __init__(self, in_ch, out_ch, k=3, p=1, stride=1):
        super().__init__()
        self.conv = nn.Conv2d(in_ch, out_ch, k, stride=stride, padding=p, bias=False)
        self.bn = nn.BatchNorm2d(out_ch)
        self.act = nn.ReLU(inplace=True)
    def forward(self, x):
        return self.act(self.bn(self.conv(x)))

# -------------------------
# Edge Guidance (shallow)
# -------------------------
class EdgeGuidance(nn.Module):
    """
    生成边界提示，输入为高分辨率浅层特征 (C1)，输出 boundary map in [0,1].
    对应挑战 (2): 边界模糊 -> 用来增强 BA-ASPP。
    """
    def __init__(self, in_ch, mid_ch=None):
        super().__init__()
        if mid_ch is None:
            mid_ch = max(in_ch // 4, 32)
        self.net = nn.Sequential(
            ConvBNReLU(in_ch, mid_ch, k=3, p=1),
            ConvBNReLU(mid_ch, mid_ch//2, k=3, p=1),
            nn.Conv2d(mid_ch//2, 1, 1)
        )
    def forward(self, x):
        # x: (B, C1, H1, W1)
        e = self.net(x)    # (B,1,H1,W1)
        return torch.sigmoid(e)

# -------------------------
# Boundary-aware ASPP (B-ASPP)
# -------------------------
class BoundaryASPP(nn.Module):
    """
    BA-ASPP: 在 ASPP 前引入边界调制。
    Input: feature (B,C,H,W), edge_hint upsampled to same size (B,1,H,W)
    Output: (B,out_ch,H,W)
    对应挑战 (2) & (3): 通过多尺度空洞卷积处理尺度多样 & 增强边界敏感性。
    """
    def __init__(self, in_ch, out_ch=256, rates=(1,6,12,18)):
        super().__init__()
        self.alpha = nn.Parameter(torch.tensor(0.3))  # 学习边界调制强度
        self.branches = nn.ModuleList()
        for r in rates:
            if r == 1:
                self.branches.append(nn.Sequential(
                    nn.Conv2d(in_ch, out_ch, 1, bias=False),
                    nn.BatchNorm2d(out_ch),
                    nn.ReLU(inplace=True)
                ))
            else:
                self.branches.append(nn.Sequential(
                    nn.Conv2d(in_ch, out_ch, 3, padding=r, dilation=r, bias=False),
                    nn.BatchNorm2d(out_ch),
                    nn.ReLU(inplace=True)
                ))
        self.proj = nn.Sequential(
            nn.Conv2d(len(self.branches)*out_ch, out_ch, 1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True)
        )

    def forward(self, x, edge_hint):
        # x: (B,C,H,W), edge_hint: (B,1,H,W) in [0,1]
        # modulate feature by boundary hint (spatial gating)
        # x' = x * (1 + alpha * edge)
        x_mod = x * (1.0 + self.alpha * edge_hint)
        feats = [b(x_mod) for b in self.branches]
        x_cat = torch.cat(feats, dim=1)
        return self.proj(x_cat)

# -------------------------
# Category-aware PPM (CA-PPM)
# -------------------------
class CategoryAwarePPM(nn.Module):
    """
    CA-PPM: PPM + 类别原型条件融合
    - Prototypes maintained as a buffer (K x D)
    - 在 forward 时，将特征投影到 D 维，做 pool branches，融合后与 proto-context 融合
    对应挑战 (1) & (3): 通过全局池化 + 类别感知增强对相似类的区分与大尺度建模。
    """
    def __init__(self, in_ch, out_ch=256, pool_scales=(1,2,3,6), proto_k=104, proto_dim=256):
        super().__init__()
        D = proto_dim
        self.pool_scales = pool_scales
        self.proj_in = nn.Conv2d(in_ch, D, 1, bias=False)
        self.branch_convs = nn.ModuleList([nn.Conv2d(D, D, 1, bias=False) for _ in pool_scales])
        self.proj_out = nn.Sequential(nn.Conv2d(D*len(pool_scales), out_ch, 1, bias=False),
                                      nn.BatchNorm2d(out_ch),
                                      nn.ReLU(inplace=True))
        # prototypes: buffer updated externally (or via EMA in training loop)
        self.register_buffer("prototypes", F.normalize(torch.randn(proto_k, D), dim=1))  # (K,D)

    def forward(self, x, cls_logits=None):
        # x: (B, in_ch, H, W)
        q = self.proj_in(x)  # (B,D,H,W)
        B, D, H, W = q.shape
        pools = []
        for idx, s in enumerate(self.pool_scales):
            pooled = F.adaptive_avg_pool2d(q, output_size=(s,s))   # (B,D,s,s)
            pooled = self.branch_convs[idx](pooled)               # (B,D,s,s)
            pooled = F.interpolate(pooled, size=(H,W), mode='bilinear', align_corners=False)
            pools.append(pooled)
        ctx = torch.cat(pools, dim=1)  # (B, D*|S|, H, W)
        ctx = self.proj_out(ctx)       # (B, out_ch, H, W)  -> global pooled fusion

        # class-aware proto context
        # flatten q for attention with prototypes
        q_flat = q.view(B, D, -1).permute(0,2,1)  # (B, HW, D)
        P = self.prototypes    # (K, D)
        # compute attention: (B, HW, K)
        attn = torch.softmax(torch.matmul(q_flat, P.t()) / (D ** 0.5), dim=-1)
        proto_ctx = torch.matmul(attn, P)        # (B, HW, D)
        proto_ctx = proto_ctx.permute(0,2,1).contiguous().view(B, D, H, W)  # (B,D,H,W)

        # project proto_ctx into out_ch scale if needed (simple add, shapes differ)
        # if ctx.shape[1] != proto_ctx.shape[1]:
        #     # simple 1x1 projection to out_ch
        #     proj_proto = nn.Conv2d(proto_ctx.shape[1], ctx.shape[1], 1).to(proto_ctx.device)
        #     proto_ctx = proj_proto(proto_ctx)

        fused = ctx + proto_ctx
        return fused  # (B, out_ch, H, W)

# -------------------------
# Cross-level Context Interaction (CCI)
# -------------------------
class CrossLevelContextInteraction(nn.Module):
    """
    CCI: 对 F3 (B-ASPP 输出) 和 F4 (CA-PPM 输出) 做双向交互，
    同时引入 gate g to softly blend BA-ASPP and CA-PPM outputs if needed.
    输出增强后的 F3', F4'
    对应：主要解决 (2) 边界 & (1) 类相似，通过交互补偿彼此短板。
    """
    def __init__(self, ch3, ch4, inter_ch=256):
        super().__init__()
        # project to common dims for attention
        self.proj3_q = nn.Conv2d(ch3, inter_ch, 1, bias=False)
        self.proj3_k = nn.Conv2d(ch3, inter_ch, 1, bias=False)
        self.proj3_v = nn.Conv2d(ch3, inter_ch, 1, bias=False)

        self.proj4_q = nn.Conv2d(ch4, inter_ch, 1, bias=False)
        self.proj4_k = nn.Conv2d(ch4, inter_ch, 1, bias=False)
        self.proj4_v = nn.Conv2d(ch4, inter_ch, 1, bias=False)

        # small gating MLP for each direction
        self.gate_3to4 = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(inter_ch, inter_ch//4, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(inter_ch//4, 1, 1),
            nn.Sigmoid()
        )
        self.gate_4to3 = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(inter_ch, inter_ch//4, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(inter_ch//4, 1, 1),
            nn.Sigmoid()
        )

    def attend(self, q, k, v):
        # q: (B,Cq,Hq,Wq), k: (B,Ck,Hk,Wk), v: (B,Cv,Hk,Wk)
        B, Cq, Hq, Wq = q.shape
        _, Ck, Hk, Wk = k.shape
        _, Cv, _, _ = v.shape # Unpack Cv from v.shape
        qf = q.view(B, Cq, -1).permute(0,2,1)     # (B, Hq*Wq, Cq)
        kf = k.view(B, Ck, -1)                    # (B, Ck, Hk*Wk)
        vf = v.view(B, Cv, -1).permute(0,2,1)     # (B, Hk*Wk, Cv)
        attn = torch.softmax(torch.matmul(qf, kf) / (Cq ** 0.5), dim=-1)  # (B, HWq, HWk)
        out = torch.matmul(attn, vf)   # (B, HWq, Cv)
        out = out.permute(0,2,1).contiguous().view(B, vf.shape[-1], Hq, Wq)  # (B, Cv, Hq, Wq)
        return out

    def forward(self, f3, f4):
        # f3: (B, ch3, H3, W3), f4: (B, ch4, H4, W4)
        q3 = self.proj3_q(f3); k3 = self.proj3_k(f3); v3 = self.proj3_v(f3)
        q4 = self.proj4_q(f4); k4 = self.proj4_k(f4); v4 = self.proj4_v(f4)

        # 3 <- 4 : use q3 with (k4,v4) ; upsample v4->H3W3 is handled in attend via shapes (we handle by matching dims)
        # We need to align spatial dims: we'll upsample the lower-res features to higher-res before attention keys/values
        # choose larger spatial size as target. We'll upsample k4/v4 to f3 size
        k4_up = F.interpolate(k4, size=f3.shape[-2:], mode='bilinear', align_corners=False)
        v4_up = F.interpolate(v4, size=f3.shape[-2:], mode='bilinear', align_corners=False)
        attn_3 = self.attend(q3, k4_up, v4_up)   # (B, Cv, H3, W3)
        g_4to3 = self.gate_4to3(attn_3)          # (B,1,1,1)
        f3_new = f3 + g_4to3 * attn_3

        # 4 <- 3 : downsample k3/v3 to f4 size for efficiency
        k3_down = F.adaptive_avg_pool2d(k3, output_size=f4.shape[-2:])
        v3_down = F.adaptive_avg_pool2d(v3, output_size=f4.shape[-2:])
        attn_4 = self.attend(q4, k3_down, v3_down)  # (B, Cv, H4, W4)
        g_3to4 = self.gate_3to4(attn_4)
        f4_new = f4 + g_3to4 * attn_4

        return f3_new, f4_new, g_4to3, g_3to4

# -------------------------
# Innovative Decoder Modules
# -------------------------
class BoundaryAwareModule(nn.Module):
    def __init__(self, in_channels):
        super(BoundaryAwareModule, self).__init__()
        self.conv = nn.Conv2d(in_channels, 1, kernel_size=3, padding=1)
    
    def forward(self, x):
        edge_map = torch.sigmoid(self.conv(x))  # [B,1,H,W]
        return edge_map

class SEBlock(nn.Module):
    def __init__(self, channels, reduction=16):
        super(SEBlock, self).__init__()
        self.fc1 = nn.Conv2d(channels, channels // reduction, kernel_size=1)
        self.fc2 = nn.Conv2d(channels // reduction, channels, kernel_size=1)
    
    def forward(self, x):
        w = F.adaptive_avg_pool2d(x, 1)
        w = F.relu(self.fc1(w))
        w = torch.sigmoid(self.fc2(w))
        return x * w

class AdaptiveSemanticFusion(nn.Module):
    def __init__(self, in_channels_list, out_channels):
        super(AdaptiveSemanticFusion, self).__init__()
        self.proj = nn.ModuleList([
            nn.Conv2d(c, out_channels, kernel_size=1) for c in in_channels_list
        ])
        self.se_blocks = nn.ModuleList([
            SEBlock(out_channels) for _ in in_channels_list
        ])

    def forward(self, features):
        # features: [F2, F3, F4]
        resized = []
        size = features[0].shape[2:]  # target H,W (1/4 分辨率)
        for proj, se, f in zip(self.proj, self.se_blocks, features):
            f = proj(f)
            f = se(f)
            f = F.interpolate(f, size=size, mode="bilinear", align_corners=False)
            resized.append(f)
        fused = torch.stack(resized, dim=0).sum(0)  # 加权融合
        return fused

class ScaleGuidedGate(nn.Module):
    def __init__(self, channels):
        super(ScaleGuidedGate, self).__init__()
        self.fc = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, channels // 4, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels // 4, 3, 1),  # 三个尺度权重
            nn.Softmax(dim=1)
        )

    def forward(self, x):
        # x: [B,C,H,W]
        weights = self.fc(x)  # [B,3,1,1]
        # 我们这里简单模拟: 小物体 (1), 中物体 (2), 大物体 (3)
        # 实际用时可以在训练中学到分配策略
        out = x * (weights[:, 0:1] + weights[:, 1:2] + weights[:, 2:3])
        return out

class InnovativeDecoder(nn.Module):
    def __init__(self, in_channels_list, out_channels):
        super(InnovativeDecoder, self).__init__()
        self.bam = BoundaryAwareModule(in_channels_list[0])  # 中层特征做边界
        self.asf = AdaptiveSemanticFusion(in_channels_list, out_channels)
        self.sgg = ScaleGuidedGate(out_channels)
        self.out_conv = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1)

    def forward(self, features):
        # features = [F2, F3, F4] (from backbone, at 1/4, 1/8, 1/16 resolution)
        # F2 is features[0]
        boundary_map = self.bam(features[0])  # 边界引导
        fused = self.asf(features)            # 自适应语义融合
        gated = self.sgg(fused)               # 尺度门控
        out = self.out_conv(gated * (1 + boundary_map))  # 边界增强
        return out

class SegHeads(nn.Module):
    def __init__(self, in_ch, num_classes):
        super().__init__()
        self.shared = nn.Sequential(
            ConvBNReLU(in_ch, in_ch, k=3, p=1),
            ConvBNReLU(in_ch, in_ch//2, k=3, p=1)
        )
        self.seg = nn.Conv2d(in_ch//2, num_classes, 1)
        self.bdry = nn.Conv2d(in_ch//2, 1, 1)
        self.aux = nn.Conv2d(in_ch, num_classes, 1)  # applied to mid-level feature
    def forward(self, fused_feature, aux_feature):
        x = self.shared(fused_feature)
        seg_logits = self.seg(x)
        bdry_logits = self.bdry(x)
        aux_logits = self.aux(aux_feature)
        return seg_logits, bdry_logits, aux_logits

# -------------------------
# Full Model: FoodSeg_HCENet
# -------------------------
class FoodSeg_HCENet(nn.Module):
    """
    完整模型整合:
      - backbone -> produces c1,c2,c3,c4
      - EdgeGuidance (from c1)
      - BA-ASPP on c3 (with edge)
      - CA-PPM on c4
      - CCI (cross-level interaction) between BA-ASPP(c3) and CA-PPM(c4)
      - Decoder: fuse shallow + enhanced mid features
      - Heads: seg, boundary, aux
    """
    def __init__(self, num_classes=104, backbone_name="swin_large_patch4_window7_224", use_timm=True):
        super().__init__()
        self.num_classes = num_classes

        # --- backbone (attempt to use timm, otherwise a minimal conv encoder) ---
        if TIMM_AVAILABLE and use_timm:
            # features_only=True returns list of features from 4 stages (shape may be B,H,W,C)
            self.backbone = timm.create_model(backbone_name, features_only=True, pretrained=True, img_size=512)
            # determine channels after creating model
            feat_info = self.backbone.feature_info.channels()  # e.g. [192,384,768,1536]
            self.backbone_out_chs = feat_info
            self.use_timm = True
        else:
            # Fallback tiny conv backbone for debug/demo
            self.use_timm = False
            self.backbone = None
            self.backbone_out_chs = [64, 128, 256, 512]

        c1, c2, c3, c4 = self.backbone_out_chs

        # modules
        self.edge_guidance = EdgeGuidance(c1, mid_ch=max(c1//4,32))
        self.ba_aspp = BoundaryASPP(in_ch=c3, out_ch=192)      # BA-ASPP 用于中层 -> 边界敏感 (挑战2)
        self.ca_ppm  = CategoryAwarePPM(in_ch=c4, out_ch=192, proto_k=num_classes, proto_dim=192)  # CA-PPM 用于深层 -> 类别感知 (挑战1)
        self.cci = CrossLevelContextInteraction(ch3=192, ch4=192, inter_ch=192)  # 双向交互 -> 协调局部/全局

        # decoder fusion: we provide c1,c2 and enhanced c3', c4' channels. ensure channel list matches.
        # For simplicity, project c1,c2 to same out channel:
        self.proj_c1 = nn.Conv2d(c1, 192, 1, bias=False)
        self.proj_c2 = nn.Conv2d(c2, 192, 1, bias=False)
        # c3' and c4' already 192
        # Use InnovativeDecoder instead of SimpleFPNDecoder
        self.decoder = InnovativeDecoder(in_channels_list=[c2, c3, c4], out_channels=192)
        self.heads = SegHeads(192, num_classes)

    def _backbone_forward(self, x):
        # return c1,c2,c3,c4 in (B,C,H,W) format
        if self.use_timm:
            feats = self.backbone(x)  # list of tensors; timm usually returns [B, H, W, C]
            feats = [f.permute(0, 3, 1, 2) for f in feats] # Permute to [B, C, H, W]
            # ensure shapes: feats[0]..feats[3]
            c1,c2,c3,c4 = feats
        else:
            # Fallback simple conv stack
            b = x
            c1 = F.max_pool2d(ConvBNReLU(3, self.backbone_out_chs[0])(b), 1)
            c2 = F.max_pool2d(ConvBNReLU(self.backbone_out_chs[0], self.backbone_out_chs[1])(c1), 2)
            c3 = F.max_pool2d(ConvBNReLU(self.backbone_out_chs[1], self.backbone_out_chs[2])(c2), 2)
            c4 = F.max_pool2d(ConvBNReLU(self.backbone_out_chs[2], self.backbone_out_chs[3])(c3), 2)
        return c1, c2, c3, c4

    def forward(self, x):
        """
        x: (B,3,H,W) e.g. H=W=512
        returns:
          seg_logits: (B,num_classes,H,W)
          bdry_prob: (B,1,H,W)
          aux_logits: (B,num_classes,H,W)
          extra: dict with gates/edge for visualization
        """
        B,_,H,W = x.shape
        c1, c2, c3, c4 = self._backbone_forward(x)   # e.g. shapes: c1(H/4), c2(H/8), c3(H/16), c4(H/32) depending on backbone
        # ensure we know spatial sizes:
        # edge guidance from c1
        edge = self.edge_guidance(c1)  # (B,1,H1,W1)

        # upsample edge to c3/c4 sizes when needed
        edge_c3 = F.interpolate(edge, size=c3.shape[-2:], mode='bilinear', align_corners=False)
        edge_c4 = F.interpolate(edge, size=c4.shape[-2:], mode='bilinear', align_corners=False)

        # BA-ASPP on c3 (middle)
        f3 = self.ba_aspp(c3, edge_c3)  # (B,256,H3,W3)

        # CA-PPM on c4 (deep)
        f4 = self.ca_ppm(c4)            # (B,256,H4,W4)

        # Cross-level interaction: produce enhanced f3', f4' and gates
        f3p, f4p, gate_4to3, gate_3to4 = self.cci(f3, f4)   # f3p(H3), f4p(H4)

        # Pass features to InnovativeDecoder
        # InnovativeDecoder expects [F2, F3, F4] which are c2, c3, c4 from backbone
        # It will handle its own internal upsampling/fusion
        fused_base = self.decoder([c2, c3, c4]) # Pass backbone features directly

        seg_logits, bdry_logits, aux_logits = self.heads(fused_base, f3p)

        # upsample all heads to input resolution HxW
        seg_logits = F.interpolate(seg_logits, size=(H,W), mode='bilinear', align_corners=False)
        bdry_logits = F.interpolate(bdry_logits, size=(H,W), mode='bilinear', align_corners=False)
        aux_logits = F.interpolate(aux_logits, size=(H,W), mode='bilinear', align_corners=False)

        out = {
            "seg_logits": seg_logits,           # (B,num_classes,H,W)
            "bdry_logits": bdry_logits,         # (B,1,H,W)
            "aux_logits": aux_logits,           # (B,num_classes,H,W)
            "gates": (gate_4to3.detach(), gate_3to4.detach()),
            "edge": edge.detach()
        }
        return out

# -------------------------
# Loss Helpers
# -------------------------
def seg_loss_fn(pred_logits, target, ignore_index=255):
    """
    CrossEntropy + optional Lovasz (omitted here). Pred_logits: (B,C,H,W), target: (B,H,W)
    """
    ce = F.cross_entropy(pred_logits, target.long(), ignore_index=ignore_index)
    return ce

def boundary_bce_loss(pred_bdry, gt_bdry):
    """
    BCE on predicted boundary logits/probabilities and GT boundary map (0/1)
    pred_bdry: (B,1,H,W) logits (not sigmoid) or probabilities; ensure compatibility
    """
    pred = pred_bdry.squeeze(1) if pred_bdry.shape[1] == 1 else pred_bdry
    # use BCE with logits for stability
    return F.binary_cross_entropy_with_logits(pred, gt_bdry.float())

def context_consistency_loss(pred1_logits, pred2_logits, mask=None, T=1.0):
    """
    KL divergence between two prediction distributions (multi-scale consistency).
    pred? logits shape: (B,C,H,W) or already upsampled to same spatial size.
    mask: optional (B,1,H,W) to weight boundary regions more.
    """
    p1 = F.log_softmax(pred1_logits / T, dim=1)
    p2 = F.softmax(pred2_logits / T, dim=1)
    # KL per pixel
    kl = F.kl_div(p1, p2, reduction='none').sum(dim=1, keepdim=True)  # (B,1,H,W)
    if mask is not None:
        return (kl * mask).mean()
    else:
        return kl.mean()

def prototype_contrastive_loss(embeddings, labels, prototypes, temperature=0.07):
    """
    embeddings: (B, D, H, W) -> flatten to (N, D)
    labels: (B, H, W) -> flatten to (N,)
    prototypes: (K, D)
    For each pixel embedding, compute InfoNCE with its class prototype as positive, others negative.
    """
    B, D, H, W = embeddings.shape
    emb = embeddings.view(B, D, -1).permute(0,2,1).reshape(-1, D)  # (N,D)
    lab = labels.view(-1)  # (N,)
    # only compute for valid labels (>=0)
    valid_mask = (lab >= 0)
    if valid_mask.sum() == 0:
        return torch.tensor(0., device=embeddings.device)
    emb = emb[valid_mask]
    lab = lab[valid_mask]
    emb = F.normalize(emb, dim=1)
    prot = F.normalize(prototypes, dim=1)  # (K,D)
    logits = torch.matmul(emb, prot.t()) / temperature  # (N,K)
    # positive indices
    pos_logits = logits[torch.arange(logits.size(0), device=logits.device), lab.long()]
    # compute InfoNCE loss
    loss = - pos_logits + torch.logsumexp(logits, dim=1)
    return loss.mean()

# -------------------------
# Example usage / sanity check
# -------------------------
if __name__ == "__main__":
    # quick shape sanity run
    model = FoodSeg_HCENet(num_classes=104, use_timm=False)  # use conv fallback for demo
    model.eval()
    dummy = torch.randn(2,3,512,512)   # B=2
    with torch.no_grad():
        out = model(dummy)
    print("seg_logits:", out["seg_logits"].shape)
    print("bdry_logits:", out["bdry_logits"].shape)
    print("aux_logits:", out["aux_logits"].shape)
    print("gate shapes:", [g.shape for g in out["gates"]])
    print("edge shape:", out["edge"].shape)