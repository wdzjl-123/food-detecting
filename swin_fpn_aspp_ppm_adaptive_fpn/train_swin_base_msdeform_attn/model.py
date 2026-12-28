import timm
import torch
import torch.nn.functional as F
from mmcv.ops import DeformConv2d
from mmcv.ops import MultiScaleDeformableAttention as MSDeformAttention
from torch import nn


# --- Helper function to build the backbone ---
def build_backbone(config):
    backbone_name = config.get("backbone_name", "swin_small_patch4_window7_224")  # Changed to Swin-Small
    pretrained = config.get("pretrained", True)
    img_size = config.get("img_size", 512)  # Increased resolution
    out_indices = config.get("out_indices", (0, 1, 2, 3))
    print(f"Building backbone: {backbone_name} for image size {img_size}x{img_size}")
    backbone = timm.create_model(
        backbone_name, pretrained=pretrained, features_only=True, out_indices=out_indices, img_size=img_size
    )
    backbone.feature_info = backbone.feature_info.get_dicts()
    print(f"  - Feature channels: {[info['num_chs'] for info in backbone.feature_info]}")
    return backbone


# --- Building Block Modules ---


class SemanticGuidedDeformConv(nn.Module):
    """Applies Deformable Convolution to Top-K regions guided by a semantic map (e.g., boundary prediction) and Standard
    Convolution to the rest.
    """

    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=1, deform_groups=1, top_k_ratio=0.2):
        super().__init__()
        self.top_k_ratio = top_k_ratio
        self.deform_groups = deform_groups

        # Deformable convolution branch
        # The number of channels for offset_conv should be deform_groups * 2 * kernel_size * kernel_size
        self.offset_conv = nn.Conv2d(
            in_channels,
            self.deform_groups * 2 * kernel_size * kernel_size,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
        )
        self.deform_conv = DeformConv2d(
            in_channels,
            out_channels,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
            deform_groups=deform_groups,
        )

        # Standard convolution branch
        self.standard_conv = nn.Conv2d(
            in_channels, out_channels, kernel_size=kernel_size, stride=stride, padding=padding, bias=False
        )

        # Shared components after fusion
        self.bn = nn.SyncBatchNorm(out_channels)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x, guide_map):
        # 1. Generate mask from the guide map (reverted to hard mask)
        b, _, h, w = x.shape
        guide_map_resized = F.interpolate(guide_map, size=(h, w), mode="bilinear", align_corners=False).float()

        # Reverted to hard Top-K thresholding
        num_elements = h * w
        k = max(1, int(self.top_k_ratio * num_elements))

        guide_flat = guide_map_resized.view(b, -1)
        top_k_values, _ = torch.topk(guide_flat, k, dim=1)
        threshold = top_k_values[:, -1].view(b, 1, 1, 1)

        # Create binary mask
        mask = (guide_map_resized >= threshold).float()

        # 2. Compute both convolution paths
        offset = self.offset_conv(x)
        deform_out = self.deform_conv(x, offset)
        standard_out = self.standard_conv(x)

        # 3. Fuse results using the mask
        output = deform_out * mask + standard_out * (1 - mask)

        # 4. Apply shared batch norm and activation
        return self.relu(self.bn(output))


class PPM(nn.Module):
    def __init__(self, in_channels, out_channels, pool_scales=(1, 2, 3, 6)):
        super().__init__()
        self.pool_layers = nn.ModuleList(
            [
                nn.Sequential(
                    nn.AdaptiveAvgPool2d(scale),
                    nn.Conv2d(in_channels, out_channels, 1, bias=False),
                    nn.SyncBatchNorm(out_channels),
                    nn.ReLU(inplace=True),
                )
                for scale in pool_scales
            ]
        )
        self.conv_original = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 1, bias=False), nn.SyncBatchNorm(out_channels), nn.ReLU(inplace=True)
        )
        self.conv_last = nn.Sequential(
            nn.Conv2d(out_channels * (len(pool_scales) + 1), out_channels, 3, padding=1, bias=False),
            nn.SyncBatchNorm(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        target_size = x.shape[-2:]
        feats = [self.conv_original(x)]
        feats.extend(
            [F.interpolate(pool(x), target_size, mode="bilinear", align_corners=False) for pool in self.pool_layers]
        )
        x = torch.cat(feats, dim=1)
        return self.conv_last(x)


class ASPP(nn.Module):
    def __init__(self, in_channels, out_channels, atrous_rates=(3, 6, 12)):
        super().__init__()
        modules = []
        modules.append(
            nn.Sequential(
                nn.Conv2d(in_channels, out_channels, 1, bias=False),
                nn.SyncBatchNorm(out_channels),
                nn.ReLU(inplace=True),
            )
        )
        for rate in atrous_rates:
            modules.append(
                nn.Sequential(
                    nn.Conv2d(in_channels, out_channels, 3, padding=rate, dilation=rate, bias=False),
                    nn.SyncBatchNorm(out_channels),
                    nn.ReLU(inplace=True),
                )
            )
        self.convs = nn.ModuleList(modules)
        self.project = nn.Sequential(
            nn.Conv2d(len(self.convs) * out_channels, out_channels, 1, bias=False),
            nn.SyncBatchNorm(out_channels),
            nn.ReLU(inplace=True),
            nn.Dropout(0.1),
        )

    def forward(self, x):
        res = []
        for conv in self.convs:
            res.append(conv(x))
        res = torch.cat(res, dim=1)
        return self.project(res)


class AttentionFusion(nn.Module):
    def __init__(self, in_channels_high, in_channels_low, out_channels):
        super().__init__()
        self.conv_low = nn.Sequential(
            nn.Conv2d(in_channels_low, out_channels, 1, bias=False),
            nn.SyncBatchNorm(out_channels),
            nn.ReLU(inplace=True),
        )
        self.conv_high = nn.Sequential(
            nn.Conv2d(in_channels_high, out_channels, 1, bias=False),
            nn.SyncBatchNorm(out_channels),
            nn.ReLU(inplace=True),
        )
        self.attention = nn.Sequential(
            nn.Conv2d(out_channels * 2, out_channels, 3, padding=1, bias=False),
            nn.SyncBatchNorm(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, 2, 1, bias=False),
            nn.Sigmoid(),
        )

    def forward(self, high_res_feat, low_res_feat):
        low_res_feat_upsampled = F.interpolate(
            low_res_feat, size=high_res_feat.shape[-2:], mode="bilinear", align_corners=False
        )

        high_res_proj = self.conv_high(high_res_feat)
        low_res_proj = self.conv_low(low_res_feat_upsampled)

        combined = torch.cat([high_res_proj, low_res_proj], dim=1)
        weights = self.attention(combined)

        fused = high_res_proj * weights[:, 0:1, :, :] + low_res_proj * weights[:, 1:2, :, :]
        return fused


class AuxiliaryHead(nn.Module):
    def __init__(self, in_channels, num_classes):
        super().__init__()
        self.head = nn.Sequential(
            nn.Conv2d(in_channels, in_channels // 4, 3, padding=1, bias=False),
            nn.SyncBatchNorm(in_channels // 4),
            nn.ReLU(inplace=True),
            nn.Dropout(0.1),
            nn.Conv2d(in_channels // 4, num_classes, 1),
        )

    def forward(self, x):
        return self.head(x)


class AdaptiveFPN(nn.Module):
    def __init__(self, in_channels_list, out_channels, top_k_ratio=0.2):
        super().__init__()

        self.in_channels_list = in_channels_list
        self.out_channels = out_channels

        # High-resolution path with LARGER Deformable Conv Kernel
        k_high_res = 7
        self.offset_conv1 = nn.Conv2d(
            in_channels_list[0], 2 * k_high_res * k_high_res, k_high_res, padding=(k_high_res - 1) // 2
        )
        self.dcn1 = DeformConv2d(
            in_channels_list[0], out_channels, k_high_res, padding=(k_high_res - 1) // 2, deform_groups=1
        )

        # Mid-level shape-aware path using Semantic Guided Deformable Convolution
        self.semantic_guided_conv = SemanticGuidedDeformConv(
            in_channels=in_channels_list[1],
            out_channels=out_channels,
            kernel_size=3,
            padding=1,
            top_k_ratio=top_k_ratio,
        )

        # Low-resolution path with MSDeformAttention
        self.deform_attn = MSDeformAttention(
            embed_dims=in_channels_list[2],
            num_heads=8,
            num_levels=1,
            num_points=4,
            im2col_step=64,  # default value
            dropout=0.1,
            batch_first=True,  # Input is (B, N, C)
        )
        self.lateral_conv3 = nn.Conv2d(in_channels_list[2], out_channels, 1)

        # Other lateral and output convolutions
        self.output_convs = nn.ModuleList()

        for _ in range(len(in_channels_list)):
            self.output_convs.append(nn.Conv2d(out_channels, out_channels, 3, padding=1))

    def forward(self, x, boundary_pred):
        names = list(x.keys())
        x = list(x.values())

        # High-resolution path
        offsets1 = self.offset_conv1(x[0])
        feat1 = self.dcn1(x[0], offsets1)

        # Mid-level shape-aware path (NEW)
        feat2 = self.semantic_guided_conv(x[1], boundary_pred)

        # Low-resolution path with MSDeformAttention
        src = x[2]
        b, c, h, w = src.shape

        # Prepare inputs for MSDeformAttention
        spatial_shapes = torch.as_tensor([(h, w)], dtype=torch.long, device=src.device)
        level_start_index = torch.cat((spatial_shapes.new_zeros((1,)), spatial_shapes.prod(1).cumsum(0)[:-1]))

        # Flatten input
        src_flat = src.flatten(2).transpose(1, 2)  # (B, H*W, C)

        # Generate reference points
        ref_y, ref_x = torch.meshgrid(
            torch.linspace(0.5, h - 0.5, h, dtype=torch.float32, device=src.device),
            torch.linspace(0.5, w - 0.5, w, dtype=torch.float32, device=src.device),
        )
        ref = torch.stack((ref_x.flatten(), ref_y.flatten()), -1)  # (H*W, 2)
        ref = ref[None, :, None, :] / torch.as_tensor([w, h], dtype=torch.float32, device=src.device)  # (1, H*W, 1, 2)
        reference_points = ref.repeat(b, 1, 1, 1)  # (B, H*W, 1, 2)

        # Apply MSDeformAttention
        attn_output = self.deform_attn(
            query=src_flat,
            value=None,
            reference_points=reference_points,
            spatial_shapes=spatial_shapes,
            level_start_index=level_start_index,
        )

        # Reshape and project
        feat3 = attn_output.transpose(1, 2).view(b, c, h, w)  # (B, C, H, W)
        feat3 = self.lateral_conv3(feat3)

        # Build top-down path
        laterals = [feat1, feat2, feat3]

        results = []
        # Start from the deepest feature
        prev_feature = laterals[2]
        results.append(self.output_convs[2](prev_feature))

        # Go up the pyramid
        for i in range(len(laterals) - 2, -1, -1):
            prev_feature = F.interpolate(
                prev_feature, size=laterals[i].shape[-2:], mode="bilinear", align_corners=False
            )
            prev_feature = prev_feature + laterals[i]
            results.insert(0, self.output_convs[i](prev_feature))

        # Create a dictionary of results
        out = {k: v for k, v in zip(names, results)}
        return out


# --- Main Model: SwinFPNASPPPPM ---
class SwinFPNASPPPPM(nn.Module):
    def __init__(self, config):
        super().__init__()
        print("Initializing SwinFPNASPPPPM...")

        # 1. Backbone
        backbone_config = config.get("backbone", {})
        backbone_config["img_size"] = config.get("img_size", 512)
        self.backbone = build_backbone(backbone_config)
        backbone_channels = [info["num_chs"] for info in self.backbone.feature_info]

        # 2. Context Modules at different levels
        sota_config = config.get("sota", {})
        self.aspp_mid = ASPP(in_channels=backbone_channels[2], out_channels=sota_config["aspp_out_channels"])
        self.ppm_deep = PPM(in_channels=backbone_channels[3], out_channels=sota_config["ppm_out_channels"])

        # 3. Fusion Module
        self.fusion = AttentionFusion(
            in_channels_high=sota_config["aspp_out_channels"],
            in_channels_low=sota_config["ppm_out_channels"],
            out_channels=sota_config["fusion_out_channels"],
        )

        # 4. Neck (FPN)
        fpn_in_channels = [*backbone_channels[:2], sota_config["fusion_out_channels"]]
        fpn_out_channels = config.get("fpn_out_channels", 256)
        top_k_ratio = config.get("top_k_ratio", 0.2)  # Get top_k_ratio from config
        self.fpn = AdaptiveFPN(fpn_in_channels, out_channels=fpn_out_channels, top_k_ratio=top_k_ratio)

        # 5. Shared Head for final predictions
        num_classes = config.get("num_classes", 104)
        head_out_channels = 256  # Increased channels
        self.shared_head = nn.Sequential(
            nn.Conv2d(fpn_out_channels * len(fpn_in_channels), head_out_channels, 3, padding=1, bias=False),
            nn.SyncBatchNorm(head_out_channels),
            nn.ReLU(inplace=True),
        )

        # 6. Final Prediction Heads
        self.seg_head = nn.Conv2d(head_out_channels, num_classes, 1)
        self.boundary_head = nn.Sequential(
            nn.Conv2d(head_out_channels, head_out_channels // 4, 3, padding=1, bias=False),
            nn.SyncBatchNorm(head_out_channels // 4),
            nn.ReLU(inplace=True),
            nn.Conv2d(head_out_channels // 4, 1, 1),
        )

        # 7. Auxiliary Head
        self.aux_head = AuxiliaryHead(in_channels=backbone_channels[2], num_classes=num_classes)

        # 8. Pre-boundary Head for AdaptiveFPN
        self.pre_boundary_head = nn.Sequential(nn.Conv2d(backbone_channels[2], 1, 1))

        print("SwinFPNASPPPPM assembled successfully.")

    def forward(self, images):
        target_size = images.shape[-2:]

        features = self.backbone(images)
        c1, c2, c3, c4 = [f.permute(0, 3, 1, 2).contiguous() if f.ndim == 4 else f for f in features]

        # --- Multi-level context fusion ---
        aspp_out = self.aspp_mid(c3)
        ppm_out = self.ppm_deep(c4)
        fused_features = self.fusion(aspp_out, ppm_out)

        # --- Pre-boundary prediction ---
        pre_boundary_pred = self.pre_boundary_head(c3)

        # --- FPN Neck ---
        fpn_input = {"feat0": c1, "feat1": c2, "feat2": fused_features}
        fpn_output = self.fpn(fpn_input, pre_boundary_pred)
        fpn_features = list(fpn_output.values())

        # --- Final Prediction Heads ---
        # Upsample all FPN features to the same size before concatenating
        base_size = fpn_features[0].shape[-2:]
        processed_fpn_features = [fpn_features[0]]
        processed_fpn_features.extend(
            [F.interpolate(feature, base_size, mode="bilinear", align_corners=False) for feature in fpn_features[1:]]
        )
        concatenated_features = torch.cat(processed_fpn_features, dim=1)
        shared_features = self.shared_head(concatenated_features)

        seg_logits = self.seg_head(shared_features)
        boundary_logits = self.boundary_head(shared_features)

        # --- Auxiliary Head ---
        aux_logits = self.aux_head(c3)

        # Upsample all outputs to target size
        seg_logits = F.interpolate(seg_logits, target_size, mode="bilinear", align_corners=False)
        boundary_logits = F.interpolate(boundary_logits, target_size, mode="bilinear", align_corners=False)
        aux_logits = F.interpolate(aux_logits, target_size, mode="bilinear", align_corners=False)

        return seg_logits, boundary_logits.squeeze(1), aux_logits
