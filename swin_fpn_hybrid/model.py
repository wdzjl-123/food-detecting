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


# --- Building Block Modules ---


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


class _ASPPConv(nn.Module):
    def __init__(self, in_channels, out_channels, atrous_rate):
        super().__init__()
        self.module = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=atrous_rate, dilation=atrous_rate, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.module(x)


class _ImagePool(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.module = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(in_channels, out_channels, 1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        target_size = x.shape[-2:]
        x = self.module(x)
        return F.interpolate(x, size=target_size, mode="bilinear", align_corners=False)


class ASPP(nn.Module):
    def __init__(self, in_channels, out_channels, atrous_rates=(6, 12, 18)):
        super().__init__()
        modules = []
        modules.append(
            nn.Sequential(
                nn.Conv2d(in_channels, out_channels, 1, bias=False), nn.BatchNorm2d(out_channels), nn.ReLU(inplace=True)
            )
        )
        for rate in atrous_rates:
            modules.append(_ASPPConv(in_channels, out_channels, rate))
        modules.append(_ImagePool(in_channels, out_channels))
        self.convs = nn.ModuleList(modules)
        self.project = nn.Sequential(
            nn.Conv2d(len(self.convs) * out_channels, out_channels, 1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Dropout(0.1),
        )

    def forward(self, x):
        res = []
        for conv in self.convs:
            res.append(conv(x))
        res = torch.cat(res, dim=1)
        return self.project(res)


class SEAttention(nn.Module):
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


class HybridModule(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        # Each module outputs half the channels
        ppm_out_channels = out_channels // 2
        aspp_out_channels = out_channels // 2

        self.ppm = PPM(in_channels, out_channels=ppm_out_channels)
        self.aspp = ASPP(in_channels, out_channels=aspp_out_channels)

        # Fusion layer
        self.fusion_conv = nn.Sequential(
            nn.Conv2d(ppm_out_channels + aspp_out_channels, out_channels, 1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )
        self.attention = SEAttention(out_channels)

    def forward(self, x):
        ppm_out = self.ppm(x)
        aspp_out = self.aspp(x)
        x = torch.cat([ppm_out, aspp_out], dim=1)
        x = self.fusion_conv(x)
        x = self.attention(x)
        return x


# --- Main Model: GourmetNetV2_Hybrid ---
class SwinFPNHybrid(nn.Module):
    def __init__(self, config):
        super().__init__()
        print("Initializing GourmetNetV2_Hybrid (Swin + PPM + ASPP + Attention)...")

        # 1. Backbone
        backbone_config = config.get("backbone", {})
        backbone_config["img_size"] = config.get("img_size", 448)
        self.backbone = build_backbone(backbone_config)
        backbone_channels = [info["num_chs"] for info in self.backbone.feature_info]

        # 2. Hybrid Module for the deepest feature
        hybrid_config = config.get("hybrid", {})
        hybrid_in_channels = backbone_channels[-1]
        hybrid_out_channels = hybrid_config.get("out_channels", 512)
        self.hybrid_module = HybridModule(in_channels=hybrid_in_channels, out_channels=hybrid_out_channels)

        # 3. Neck (FPN)
        fpn_in_channels = [*backbone_channels[:-1], hybrid_out_channels]
        fpn_out_channels = config.get("fpn_out_channels", 256)
        self.fpn = FeaturePyramidNetwork(fpn_in_channels, out_channels=fpn_out_channels)

        # 4. Head
        num_classes = config.get("num_classes", 104)
        self.head = FPNSegmentationHead(
            in_channels_list=[fpn_out_channels] * len(fpn_in_channels), out_channels=128, num_classes=num_classes
        )

        print("GourmetNetV2_Hybrid assembled successfully.")

    def forward(self, images):
        target_size = images.shape[-2:]

        features = self.backbone(images)

        # The swin transformer from timm returns features with shape (B, H, W, C)
        # We need to permute them to (B, C, H, W) for the rest of the network
        permuted_features = []
        for i, f in enumerate(features):
            if f.ndim == 4 and f.shape[1] != self.backbone.feature_info[i]["num_chs"]:
                permuted_features.append(f.permute(0, 3, 1, 2))
            else:
                permuted_features.append(f)
        features = permuted_features

        # Enhance the deepest feature with the Hybrid Module
        deepest_feature = features[-1]
        hybrid_out = self.hybrid_module(deepest_feature)

        # Replace the original deepest feature with the hybrid one
        features_for_fpn = [*features[:-1], hybrid_out]

        fpn_input = {f"feat{i}": f for i, f in enumerate(features_for_fpn)}
        fpn_output = self.fpn(fpn_input)
        fpn_features = list(fpn_output.values())

        logits = self.head(fpn_features, target_size)

        return logits


# --- Reusable modules from previous versions ---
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
