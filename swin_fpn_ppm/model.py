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


# --- Main Model: GourmetNetV2_PurePPM (without text fusion) ---
class SwinFPNPPM(nn.Module):
    def __init__(self, config):
        super().__init__()
        print("Initializing GourmetNetV2_PurePPM (Swin + PPM)...")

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

        # 4. Head
        num_classes = config.get("num_classes", 104)
        self.head = FPNSegmentationHead(
            in_channels_list=[fpn_out_channels] * len(fpn_in_channels), out_channels=128, num_classes=num_classes
        )

        print("GourmetNetV2_PurePPM assembled successfully.")

    def forward(self, images):
        target_size = images.shape[-2:]

        features = self.backbone(images)
        # Permute features if necessary (from HWC to CHW)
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

        logits = self.head(fpn_features, target_size)

        return logits


# --- Reusable modules from previous versions ---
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


class FPNSegmentationHead(nn.Module):
    def __init__(self, in_channels_list, out_channels, num_classes):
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
        self.final_conv = nn.Conv2d(len(in_channels_list) * out_channels, num_classes, 1)

    def forward(self, features, target_size):
        base_size = features[0].shape[-2:]
        processed_features = [self.convs[0](features[0])]
        processed_features.extend(
            [
                F.interpolate(self.convs[i](features[i]), base_size, mode="bilinear", align_corners=False)
                for i in range(1, len(features))
            ]
        )
        x = torch.cat(processed_features, dim=1)
        x = self.final_conv(x)
        return F.interpolate(x, target_size, mode="bilinear", align_corners=False)
