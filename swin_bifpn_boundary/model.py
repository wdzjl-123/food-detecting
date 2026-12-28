import timm
import torch
import torch.nn.functional as F
from torch import nn


# --- Helper function to build the backbone ---
def build_backbone(config):
    backbone_name = config.get("backbone_name", "swin_large_patch4_window7_224")
    pretrained = config.get("pretrained", True)
    img_size = config.get("img_size", 512)
    out_indices = config.get("out_indices", (0, 1, 2, 3))
    backbone = timm.create_model(
        backbone_name, pretrained=pretrained, features_only=True, out_indices=out_indices, img_size=img_size
    )
    backbone.feature_info = backbone.feature_info.get_dicts()
    return backbone


# --- Reusable Building Blocks ---
class AuxiliaryHead(nn.Module):
    def __init__(self, in_channels, num_classes):
        super().__init__()
        self.head = nn.Sequential(
            nn.Conv2d(in_channels, in_channels // 4, 3, padding=1, bias=False),
            nn.BatchNorm2d(in_channels // 4),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Conv2d(in_channels // 4, num_classes, 1),
        )

    def forward(self, x):
        return self.head(x)


class BiFPNBlock(nn.Module):
    def __init__(self, num_channels, epsilon=1e-4):
        super().__init__()
        self.epsilon = epsilon
        # Using depth-wise separable convolutions for efficiency
        self.conv_up = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Conv2d(num_channels, num_channels, 3, padding=1, groups=num_channels, bias=False),
                    nn.BatchNorm2d(num_channels),
                    nn.ReLU(),
                )
                for _ in range(3)
            ]
        )
        self.conv_down = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Conv2d(num_channels, num_channels, 3, padding=1, groups=num_channels, bias=False),
                    nn.BatchNorm2d(num_channels),
                    nn.ReLU(),
                )
                for _ in range(4)
            ]
        )

        self.w_up = nn.Parameter(torch.ones(3, 2, dtype=torch.float32), requires_grad=True)
        self.w_down = nn.Parameter(torch.ones(4, 3, dtype=torch.float32), requires_grad=True)
        self.relu = nn.ReLU()

    def forward(self, inputs):
        p3_in, p4_in, p5_in, p6_in = inputs
        # Normalize weights safely (not in-place)
        w_up = self.relu(self.w_up)
        w_up = w_up / (torch.sum(w_up, dim=1, keepdim=True) + self.epsilon)
        w_down = self.relu(self.w_down)
        w_down = w_down / (torch.sum(w_down, dim=1, keepdim=True) + self.epsilon)

        # Top-down pathway
        p6_up = F.interpolate(p6_in, size=p5_in.shape[-2:], mode="bilinear", align_corners=False)
        p5_td = self.conv_up[0](w_up[0, 0] * p5_in + w_up[0, 1] * p6_up)
        p5_up = F.interpolate(p5_td, size=p4_in.shape[-2:], mode="bilinear", align_corners=False)
        p4_td = self.conv_up[1](w_up[1, 0] * p4_in + w_up[1, 1] * p5_up)
        p4_up = F.interpolate(p4_td, size=p3_in.shape[-2:], mode="bilinear", align_corners=False)
        p3_out = self.conv_up[2](w_up[2, 0] * p3_in + w_up[2, 1] * p4_up)

        # Bottom-up pathway
        p3_down = F.max_pool2d(p3_out, kernel_size=2, stride=2)
        p4_out = self.conv_down[0](w_down[0, 0] * p4_in + w_down[0, 1] * p4_td + w_down[0, 2] * p3_down)
        p4_down = F.max_pool2d(p4_out, kernel_size=2, stride=2)
        p5_out = self.conv_down[1](w_down[1, 0] * p5_in + w_down[1, 1] * p5_td + w_down[1, 2] * p4_down)
        p5_down = F.max_pool2d(p5_out, kernel_size=2, stride=2)
        p6_out = self.conv_down[2](w_down[2, 0] * p6_in + w_down[2, 1] * p5_down)

        return [p3_out, p4_out, p5_out, p6_out]


# --- Main Model with BiFPN and Boundary Head ---
class SwinBiFPNBoundary(nn.Module):
    def __init__(self, config):
        super().__init__()
        print("Initializing SwinBiFPNBoundary (Swin-L + BiFPN + Boundary Head)...")

        self.backbone = build_backbone(config.get("backbone", {}))
        backbone_channels = [info["num_chs"] for info in self.backbone.feature_info]

        bifpn_channels = config.get("bifpn_channels", 256)
        self.bifpn_convs = nn.ModuleList(
            [nn.Sequential(nn.Conv2d(c, bifpn_channels, 1), nn.ReLU()) for c in backbone_channels]
        )
        self.bifpn = nn.Sequential(*[BiFPNBlock(bifpn_channels) for _ in range(config.get("bifpn_repeats", 3))])

        num_classes = config.get("num_classes", 104)
        head_out_channels = config.get("head_channels", 256)

        # Shared Head for final predictions
        self.shared_head = nn.Sequential(
            nn.Conv2d(bifpn_channels * 4, head_out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(head_out_channels),
            nn.ReLU(inplace=True),
        )

        # Final Prediction Heads
        self.seg_head = nn.Conv2d(head_out_channels, num_classes, 1)
        self.boundary_head = nn.Sequential(
            nn.Conv2d(head_out_channels, head_out_channels // 4, 3, padding=1, bias=False),
            nn.BatchNorm2d(head_out_channels // 4),
            nn.ReLU(inplace=True),
            nn.Conv2d(head_out_channels // 4, 1, 1),
        )

        # Auxiliary Head
        self.aux_head = AuxiliaryHead(in_channels=backbone_channels[2], num_classes=num_classes)

        print("SwinBiFPNBoundary assembled successfully.")

    def forward(self, images):
        target_size = images.shape[-2:]

        features = self.backbone(images)
        c1, c2, c3, c4 = features
        # In case features are not in CHW format
        c1, c2, c3, c4 = [
            f.permute(0, 3, 1, 2) if f.ndim == 4 and f.shape[1] > f.shape[3] else f for f in [c1, c2, c3, c4]
        ]

        # Prepare features for BiFPN
        p_features = [conv(f) for conv, f in zip(self.bifpn_convs, [c1, c2, c3, c4])]

        # BiFPN Neck
        bifpn_features = self.bifpn(p_features)

        # Upsample and concatenate all features from BiFPN
        base_size = bifpn_features[0].shape[-2:]
        processed_features = [bifpn_features[0]]
        processed_features.extend(
            [F.interpolate(f, base_size, mode="bilinear", align_corners=False) for f in bifpn_features[1:]]
        )
        concatenated_features = torch.cat(processed_features, dim=1)

        # Pass through shared and then final heads
        shared_features = self.shared_head(concatenated_features)
        seg_logits = self.seg_head(shared_features)
        boundary_logits = self.boundary_head(shared_features)

        # Auxiliary Head
        aux_logits = self.aux_head(c3)

        # Upsample all outputs to target size
        seg_logits = F.interpolate(seg_logits, target_size, mode="bilinear", align_corners=False)
        boundary_logits = F.interpolate(boundary_logits, target_size, mode="bilinear", align_corners=False)
        aux_logits = F.interpolate(aux_logits, target_size, mode="bilinear", align_corners=False)

        return seg_logits, boundary_logits.squeeze(1), aux_logits
