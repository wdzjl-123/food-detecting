import timm
import torch
import torch.nn.functional as F
from torch import nn
from torchvision.ops import FeaturePyramidNetwork

VALID_ABLATION_MODES = {"full", "no_csdaf", "spatial_only", "channel_only"}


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


class ASPP(nn.Module):
    def __init__(self, in_channels, out_channels, atrous_rates=(3, 6, 12)):
        super().__init__()
        modules = []
        modules.append(
            nn.Sequential(
                nn.Conv2d(in_channels, out_channels, 1, bias=False), nn.BatchNorm2d(out_channels), nn.ReLU(inplace=True)
            )
        )
        modules.extend(
            [
                nn.Sequential(
                    nn.Conv2d(in_channels, out_channels, 3, padding=rate, dilation=rate, bias=False),
                    nn.BatchNorm2d(out_channels),
                    nn.ReLU(inplace=True),
                )
                for rate in atrous_rates
            ]
        )
        self.convs = nn.ModuleList(modules)
        self.project = nn.Sequential(
            nn.Conv2d(len(self.convs) * out_channels, out_channels, 1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Dropout(0.1),
        )

    def forward(self, x):
        res = [conv(x) for conv in self.convs]
        return self.project(torch.cat(res, dim=1))


class AuxiliaryHead(nn.Module):
    def __init__(self, in_channels, num_classes):
        super().__init__()
        self.head = nn.Sequential(
            nn.Conv2d(in_channels, in_channels // 4, 3, padding=1, bias=False),
            nn.BatchNorm2d(in_channels // 4),
            nn.ReLU(inplace=True),
            nn.Dropout(0.1),
            nn.Conv2d(in_channels // 4, num_classes, 1),
        )

    def forward(self, x):
        return self.head(x)


class CSDAF(nn.Module):
    def __init__(self, high_res_channels, low_res_channels, out_channels, reduction_ratio=16, mode="full"):
        super().__init__()
        if mode not in VALID_ABLATION_MODES:
            raise ValueError(f"Unsupported ablation mode: {mode}. Valid modes: {sorted(VALID_ABLATION_MODES)}")
        self.mode = mode
        self.low_res_adapter = nn.Conv2d(low_res_channels, high_res_channels, 1, bias=False)
        self.spatial_attn_conv = nn.Sequential(
            nn.Conv2d(high_res_channels, high_res_channels // 4, 3, padding=1, bias=False),
            nn.BatchNorm2d(high_res_channels // 4),
            nn.ReLU(inplace=True),
            nn.Conv2d(high_res_channels // 4, 1, 1),
            nn.Sigmoid(),
        )
        self.high_res_adapter = nn.Conv2d(high_res_channels, low_res_channels, 1, bias=False)
        self.channel_attn_pool = nn.AdaptiveAvgPool2d(1)
        self.channel_attn_fc = nn.Sequential(
            nn.Linear(low_res_channels, low_res_channels // reduction_ratio, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(low_res_channels // reduction_ratio, low_res_channels, bias=False),
            nn.Sigmoid(),
        )
        self.fusion_conv = nn.Sequential(
            nn.Conv2d(high_res_channels + low_res_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, f_high, f_low):
        f_low_upsampled = F.interpolate(f_low, size=f_high.shape[-2:], mode="bilinear", align_corners=False)

        if self.mode == "no_csdaf":
            fused = torch.cat([f_high, f_low_upsampled], dim=1)
            return self.fusion_conv(fused)

        if self.mode in {"full", "spatial_only"}:
            spatial_attn = self.spatial_attn_conv(self.low_res_adapter(f_low_upsampled))
            f_high_attended = f_high * spatial_attn
        else:
            f_high_attended = f_high

        if self.mode in {"full", "channel_only"}:
            b, c, _, _ = f_low_upsampled.size()
            channel_attn = self.channel_attn_pool(self.high_res_adapter(f_high))
            channel_attn = self.channel_attn_fc(channel_attn.view(b, c)).view(b, c, 1, 1)
            f_low_attended = f_low_upsampled * channel_attn
        else:
            f_low_attended = f_low_upsampled

        fused = torch.cat([f_high_attended, f_low_attended], dim=1)
        return self.fusion_conv(fused)


class ChampionModelCSDAF(nn.Module):
    def __init__(self, config):
        super().__init__()
        ablation_mode = config.get("ablation_mode", "full")
        print(f"Initializing ChampionModelCSDAF (Swin-L + ASPP + CSDAF + FPN), mode={ablation_mode}...")

        self.backbone = build_backbone(config.get("backbone", {}))
        backbone_channels = [info["num_chs"] for info in self.backbone.feature_info]

        self.aspp = ASPP(in_channels=backbone_channels[2], out_channels=256)
        self.csdaf = CSDAF(
            high_res_channels=backbone_channels[1],
            low_res_channels=256,
            out_channels=512,
            mode=ablation_mode,
        )

        fpn_in_channels = {"feat0": backbone_channels[0], "feat1": 512}
        self.fpn = FeaturePyramidNetwork(list(fpn_in_channels.values()), out_channels=256)
        self.fpn_feature_names = list(fpn_in_channels.keys())

        num_classes = config.get("num_classes", 104)
        self.shared_head = nn.Sequential(
            nn.Conv2d(len(fpn_in_channels) * 256, 256, 3, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
        )
        self.seg_head = nn.Conv2d(256, num_classes, 1)
        self.aux_head = AuxiliaryHead(in_channels=backbone_channels[2], num_classes=num_classes)

        print("ChampionModelCSDAF assembled successfully.")

    def forward(self, images):
        target_size = images.shape[-2:]

        features = self.backbone(images)
        c1, c2, c3, c4 = features

        c1, c2, c3, c4 = [f.permute(0, 3, 1, 2) if f.ndim == 4 else f for f in [c1, c2, c3, c4]]

        enhanced_c3 = self.aspp(c3)
        fused_features = self.csdaf(c2, enhanced_c3)

        fpn_input = {"feat0": c1, "feat1": fused_features}
        fpn_output = self.fpn(fpn_input)

        fpn_features = [fpn_output[name] for name in self.fpn_feature_names]

        base_size = fpn_features[0].shape[-2:]
        processed_fpn_features = [
            F.interpolate(f, base_size, mode="bilinear", align_corners=False) for f in fpn_features
        ]

        concatenated_features = torch.cat(processed_fpn_features, dim=1)
        shared_features = self.shared_head(concatenated_features)

        seg_logits = self.seg_head(shared_features)
        aux_logits = self.aux_head(c3)

        seg_logits = F.interpolate(seg_logits, target_size, mode="bilinear", align_corners=False)
        aux_logits = F.interpolate(aux_logits, target_size, mode="bilinear", align_corners=False)

        return seg_logits, None, aux_logits
