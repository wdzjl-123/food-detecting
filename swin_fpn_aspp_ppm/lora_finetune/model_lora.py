import math

import timm
import torch
import torch.nn.functional as F
from torch import nn
from torchvision.ops import FeaturePyramidNetwork

# --- LoRA Implementation ---


class LoRALayer(nn.Module):
    """Wraps a linear layer with LoRA."""

    def __init__(
        self,
        original_layer: nn.Linear,
        rank: int,
        alpha: int,
    ):
        super().__init__()
        self.original_layer = original_layer

        in_features = original_layer.in_features
        out_features = original_layer.out_features

        # Freeze the original layer
        self.original_layer.weight.requires_grad = False
        if original_layer.bias is not None:
            original_layer.bias.requires_grad = False

        # Create LoRA matrices
        self.lora_A = nn.Linear(in_features, rank, bias=False)
        self.lora_B = nn.Linear(rank, out_features, bias=False)

        # Scaling factor
        self.scaling = alpha / rank

        # Initialize weights
        nn.init.kaiming_uniform_(self.lora_A.weight, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B.weight)

    def forward(self, x: torch.Tensor):
        original_output = self.original_layer(x)
        lora_output = self.lora_B(self.lora_A(x)) * self.scaling
        return original_output + lora_output


def inject_lora_into_swin(model: nn.Module, rank: int, alpha: int, target_modules=None):
    """Recursively finds and replaces specified nn.Linear layers with LoRALayer."""
    if target_modules is None:
        target_modules = ["qkv"]
    layers_to_modify = {}
    # First, find all the layers to be modified
    for name, module in model.named_modules():
        if isinstance(module, nn.Linear) and any(target in name.split(".")[-1] for target in target_modules):
            layers_to_modify[name] = module

    if not layers_to_modify:
        print("Warning: No target modules found for LoRA injection.")
        return

    # Now, replace them
    for name, module in layers_to_modify.items():
        try:
            parent_name = ".".join(name.split(".")[:-1])
            child_name = name.split(".")[-1]
            parent_module = model.get_submodule(parent_name)

            # Replace the layer
            lora_layer = LoRALayer(module, rank, alpha)
            setattr(parent_module, child_name, lora_layer)
        except Exception as e:
            print(f"Failed to replace {name}: {e}")


# --- Base Model Components (Copied from original model.py) ---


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


# --- Main Model with LoRA Injected ---
class SwinFPNASPPPMLoRA(nn.Module):
    def __init__(self, config):
        super().__init__()
        print("Initializing SwinFPNASPPPPM with LoRA...")

        # 1. Backbone
        backbone_config = config.get("backbone", {})
        backbone_config["img_size"] = config.get("img_size", 512)
        self.backbone = build_backbone(backbone_config)

        # --- Inject LoRA layers into the backbone ---
        lora_config = config.get("lora", {})
        if lora_config.get("enable", False):
            print(f"Injecting LoRA with rank={lora_config['rank']} and alpha={lora_config['alpha']}...")
            inject_lora_into_swin(self.backbone, rank=lora_config["rank"], alpha=lora_config["alpha"])
            print("LoRA injection complete.")

        backbone_channels = [info["num_chs"] for info in self.backbone.feature_info]

        # The rest of the architecture is the same as the original model
        sota_config = config.get("sota", {})
        self.aspp_mid = ASPP(in_channels=backbone_channels[2], out_channels=sota_config["aspp_out_channels"])
        self.ppm_deep = PPM(in_channels=backbone_channels[3], out_channels=sota_config["ppm_out_channels"])

        # Using a simpler fusion for this example
        self.fusion_conv = nn.Conv2d(
            sota_config["aspp_out_channels"] + sota_config["ppm_out_channels"],
            sota_config["fusion_out_channels"],
            1,
            bias=False,
        )

        fpn_in_channels = [*backbone_channels[:2], sota_config["fusion_out_channels"]]
        fpn_out_channels = config.get("fpn_out_channels", 256)
        self.fpn = FeaturePyramidNetwork(fpn_in_channels, out_channels=fpn_out_channels)

        num_classes = config.get("num_classes", 104)
        head_out_channels = 256
        self.shared_head = nn.Sequential(
            nn.Conv2d(fpn_out_channels * len(fpn_in_channels), head_out_channels, 3, padding=1, bias=False),
            nn.SyncBatchNorm(head_out_channels),
            nn.ReLU(inplace=True),
        )

        self.seg_head = nn.Conv2d(head_out_channels, num_classes, 1)
        self.boundary_head = nn.Sequential(
            nn.Conv2d(head_out_channels, head_out_channels // 4, 3, padding=1, bias=False),
            nn.SyncBatchNorm(head_out_channels // 4),
            nn.ReLU(inplace=True),
            nn.Conv2d(head_out_channels // 4, 1, 1),
        )

        self.aux_head = AuxiliaryHead(in_channels=backbone_channels[2], num_classes=num_classes)

        print("SwinFPNASPPPPM with LoRA assembled successfully.")

    def forward(self, images):
        target_size = images.shape[-2:]

        features = self.backbone(images)
        c1, c2, c3, c4 = features

        c1, c2, c3, c4 = [
            f.permute(0, 3, 1, 2) if f.ndim == 4 and f.shape[3] in [192, 384, 768, 1536] else f
            for f in [c1, c2, c3, c4]
        ]

        aspp_out = self.aspp_mid(c3)
        ppm_out = self.ppm_deep(c4)

        ppm_upsampled = F.interpolate(ppm_out, size=aspp_out.shape[-2:], mode="bilinear", align_corners=False)
        fused_features = self.fusion_conv(torch.cat([aspp_out, ppm_upsampled], dim=1))

        fpn_input = {"feat0": c1, "feat1": c2, "feat2": fused_features}
        fpn_output = self.fpn(fpn_input)
        fpn_features = list(fpn_output.values())

        base_size = fpn_features[0].shape[-2:]
        processed_fpn_features = [fpn_features[0]]
        processed_fpn_features.extend(
            [F.interpolate(feature, base_size, mode="bilinear", align_corners=False) for feature in fpn_features[1:]]
        )
        concatenated_features = torch.cat(processed_fpn_features, dim=1)
        shared_features = self.shared_head(concatenated_features)

        seg_logits = self.seg_head(shared_features)
        boundary_logits = self.boundary_head(shared_features)

        aux_logits = self.aux_head(c3)

        seg_logits = F.interpolate(seg_logits, target_size, mode="bilinear", align_corners=False)
        boundary_logits = F.interpolate(boundary_logits, target_size, mode="bilinear", align_corners=False)
        aux_logits = F.interpolate(aux_logits, target_size, mode="bilinear", align_corners=False)

        return seg_logits, boundary_logits.squeeze(1), aux_logits
