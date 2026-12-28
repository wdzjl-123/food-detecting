import timm
import torch
import torch.nn.functional as F
from torch import nn
from torchvision.ops import FeaturePyramidNetwork


# --- Helper function to build the backbone ---
def build_backbone(config):
    backbone_name = config.get("backbone_name", "swin_base_patch4_window7_224")
    pretrained = config.get("pretrained", True)
    img_size = config.get("img_size", 448)
    out_indices = config.get("out_indices", (0, 1, 2, 3))
    print(f"Building backbone: {backbone_name} for image size {img_size}x{img_size}")
    backbone = timm.create_model(
        backbone_name, pretrained=pretrained, features_only=True, out_indices=out_indices, img_size=img_size
    )
    backbone.feature_info = backbone.feature_info.get_dicts()
    print(f"  - Feature channels: {[info['num_chs'] for info in backbone.feature_info]}")
    return backbone


# --- Main Model: GourmetNetV2_Boundary ---
class GourmetNetV2_Boundary(nn.Module):
    def __init__(self, config):
        super().__init__()
        print("Initializing GourmetNetV2_Boundary (Swin + PPM + Boundary Head)...")

        # 1. Backbone
        backbone_config = config.get("backbone", {})
        backbone_config["img_size"] = config.get("img_size", 448)
        self.backbone = build_backbone(backbone_config)
        backbone_channels = [info["num_chs"] for info in self.backbone.feature_info]

        # 2. PPM for the deepest feature
        ppm_config = config.get("ppm", {})
        ppm_in_channels = backbone_channels[-1]
        ppm_out_channels = ppm_config.get("out_channels", 512)
        self.ppm = PPM(in_channels=ppm_in_channels, out_channels=ppm_out_channels)

        # 3. Neck (FPN)
        fpn_in_channels = [*backbone_channels[:-1], ppm_out_channels]
        fpn_out_channels = config.get("fpn_out_channels", 256)
        self.fpn = FeaturePyramidNetwork(fpn_in_channels, out_channels=fpn_out_channels)

        # 4. Shared Head
        num_classes = config.get("num_classes", 104)
        head_out_channels = 128  # As in the original baseline
        self.shared_head = SharedFPNHead(
            in_channels_list=[fpn_out_channels] * len(fpn_in_channels),
            out_channels=head_out_channels,
        )

        shared_feature_channels = len(fpn_in_channels) * head_out_channels

        # 5. Segmentation Head
        self.seg_head = nn.Conv2d(shared_feature_channels, num_classes, kernel_size=1)

        # 6. Boundary Head
        self.boundary_head = nn.Sequential(
            nn.Conv2d(shared_feature_channels, shared_feature_channels // 4, 3, padding=1, bias=False),
            nn.BatchNorm2d(shared_feature_channels // 4),
            nn.ReLU(inplace=True),
            nn.Conv2d(shared_feature_channels // 4, 1, 1),
        )

        print("GourmetNetV2_Boundary assembled successfully.")

    def forward(self, images):
        target_size = images.shape[-2:]

        features = self.backbone(images)

        # The swin transformer from timm returns features with shape (B, H, W, C)
        # We need to permute them to (B, C, H, W) for the rest of the network
        # Note: This logic might need adjustment based on the exact timm version
        permuted_features = []
        for i, f in enumerate(features):
            if f.ndim == 4 and f.shape[1] != self.backbone.feature_info[i]["num_chs"]:
                permuted_features.append(f.permute(0, 3, 1, 2))
            else:
                permuted_features.append(f)
        features = permuted_features

        # Enhance the deepest feature with PPM
        deepest_feature = features[-1]
        ppm_out = self.ppm(deepest_feature)

        # Replace the original deepest feature with the PPM one
        features_for_fpn = [*features[:-1], ppm_out]

        fpn_input = {f"feat{i}": f for i, f in enumerate(features_for_fpn)}
        fpn_output = self.fpn(fpn_input)
        fpn_features = list(fpn_output.values())

        # Get shared features from the head
        shared_features = self.shared_head(fpn_features)

        # --- Two branches ---
        # 1. Segmentation branch
        seg_logits = self.seg_head(shared_features)
        seg_logits = F.interpolate(seg_logits, target_size, mode="bilinear", align_corners=False)

        # 2. Boundary branch
        boundary_logits = self.boundary_head(shared_features)
        boundary_logits = F.interpolate(boundary_logits, target_size, mode="bilinear", align_corners=False)

        return seg_logits, boundary_logits.squeeze(1)  # Squeeze channel dim for BCE loss


# --- Reusable modules ---
class PPM(nn.Module):
    def __init__(self, in_channels, out_channels, pool_scales=(1, 2, 3, 6)):
        super().__init__()
        self.pool_layers = nn.ModuleList(
            [
                nn.Sequential(
                    nn.AdaptiveAvgPool2d(scale),
                    nn.Conv2d(in_channels, out_channels, 1, bias=False),
                    nn.BatchNorm2d(out_channels),
                    nn.ReLU(inplace=True),
                )
                for scale in pool_scales
            ]
        )
        self.conv_original = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 1, bias=False), nn.BatchNorm2d(out_channels), nn.ReLU(inplace=True)
        )
        self.conv_last = nn.Sequential(
            nn.Conv2d(out_channels * (len(pool_scales) + 1), out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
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


class SharedFPNHead(nn.Module):
    """The head is now shared: it fuses FPN features and returns the fused feature map for different branches
    (segmentation, boundary) to use.
    """

    def __init__(self, in_channels_list, out_channels):
        super().__init__()
        self.convs = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
                    nn.BatchNorm2d(out_channels),
                    nn.ReLU(inplace=True),
                )
                for in_channels in in_channels_list
            ]
        )

    def forward(self, features):
        base_size = features[0].shape[-2:]
        processed_features = [self.convs[0](features[0])]
        processed_features.extend(
            [
                F.interpolate(self.convs[i](features[i]), base_size, mode="bilinear", align_corners=False)
                for i in range(1, len(features))
            ]
        )
        x = torch.cat(processed_features, dim=1)
        return x
