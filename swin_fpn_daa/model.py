import timm
import torch
import torch.nn.functional as F
from torch import nn
from torchvision.ops import FeaturePyramidNetwork


# --- Helper function to build the backbone ---
def build_backbone(config):
    backbone_name = config.get("backbone_name", "swin_large_patch4_window7_224")  # Upgraded backbone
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


# --- Start of New DATA (Dual Attention Alignment) Module ---
class ChannelAttention(nn.Module):
    def __init__(self, in_channels, reduction_ratio=16):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(in_channels, in_channels // reduction_ratio, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(in_channels // reduction_ratio, in_channels, bias=False),
            nn.Sigmoid(),
        )

    def forward(self, x):
        b, c, _, _ = x.size()
        y = self.avg_pool(x).view(b, c)
        y = self.fc(y).view(b, c, 1, 1)
        return x * y.expand_as(x)


class SpatialAttention(nn.Module):
    def __init__(self, kernel_size=7):
        super().__init__()
        self.conv = nn.Conv2d(2, 1, kernel_size, padding=kernel_size // 2, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        y = torch.cat([avg_out, max_out], dim=1)
        y = self.conv(y)
        return x * self.sigmoid(y)


class DATA(nn.Module):
    def __init__(self, in_channels, reduction_ratio=16, kernel_size=7):
        super().__init__()
        self.channel_attn = ChannelAttention(in_channels, reduction_ratio)
        self.spatial_attn = SpatialAttention(kernel_size)

    def forward(self, x):
        x = self.channel_attn(x)
        x = self.spatial_attn(x)
        return x


# --- End of New DATA Module ---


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


# --- Main Model: SwinBiFPNDAA ---
class SwinBiFPNDAA(nn.Module):
    def __init__(self, config):
        super().__init__()
        print("Initializing SwinBiFPNDAA (Swin + ASPP + PPM + DATA)...")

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

        # 4. *** NEW DATA MODULE ***
        self.data = DATA(in_channels=sota_config["fusion_out_channels"])

        # 5. Neck (FPN)
        fpn_in_channels = [*backbone_channels[:2], sota_config["fusion_out_channels"]]
        fpn_out_channels = config.get("fpn_out_channels", 256)
        self.fpn = FeaturePyramidNetwork(fpn_in_channels, out_channels=fpn_out_channels)

        # 6. Shared Head for final predictions
        num_classes = config.get("num_classes", 104)
        head_out_channels = 256  # Increased channels
        self.shared_head = nn.Sequential(
            nn.Conv2d(fpn_out_channels * len(fpn_in_channels), head_out_channels, 3, padding=1, bias=False),
            nn.SyncBatchNorm(head_out_channels),
            nn.ReLU(inplace=True),
        )

        # 7. Final Prediction Heads
        self.seg_head = nn.Conv2d(head_out_channels, num_classes, 1)
        self.boundary_head = nn.Sequential(
            nn.Conv2d(head_out_channels, head_out_channels // 4, 3, padding=1, bias=False),
            nn.SyncBatchNorm(head_out_channels // 4),
            nn.ReLU(inplace=True),
            nn.Conv2d(head_out_channels // 4, 1, 1),
        )

        # 8. Auxiliary Head
        self.aux_head = AuxiliaryHead(in_channels=backbone_channels[2], num_classes=num_classes)

        print("SwinBiFPNDAA assembled successfully.")

    def forward(self, images):
        target_size = images.shape[-2:]

        features = self.backbone(images)
        c1, c2, c3, c4 = features

        # Permute features if necessary (from HWC to CHW)
        c1, c2, c3, c4 = [f.permute(0, 3, 1, 2) if f.ndim == 4 else f for f in [c1, c2, c3, c4]]

        # --- Multi-level context fusion ---
        aspp_out = self.aspp_mid(c3)
        ppm_out = self.ppm_deep(c4)
        fused_features = self.fusion(aspp_out, ppm_out)

        # *** APPLY DATA MODULE ***
        fused_features = self.data(fused_features)

        # --- FPN Neck ---
        fpn_input = {"feat0": c1, "feat1": c2, "feat2": fused_features}
        fpn_output = self.fpn(fpn_input)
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
