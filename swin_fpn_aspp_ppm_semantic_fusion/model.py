import timm
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.ops import deform_conv2d
import os

# --- Helper function to build the backbone ---
def build_backbone(config):
    backbone_name = config.get('backbone_name', 'swin_large_patch4_window7_224')
    pretrained = config.get('pretrained', True)
    img_size = config.get('img_size', 512)
    out_indices = config.get('out_indices', (0, 1, 2, 3))
    print(f"Building backbone: {backbone_name} for image size {img_size}x{img_size}")
    backbone = timm.create_model(
        backbone_name, pretrained=pretrained, features_only=True,
        out_indices=out_indices, img_size=img_size
    )
    backbone.feature_info = backbone.feature_info.get_dicts()
    print(f"  - Feature channels: {[info['num_chs'] for info in backbone.feature_info]}")
    return backbone

# --- Building Block Modules ---

class DeformableConv2d(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=1, dilation=1, groups=1, bias=False):
        super(DeformableConv2d, self).__init__()
        
        self.padding = padding
        self.stride = stride
        self.dilation = dilation
        self.groups = groups
        
        # Standard convolution to generate offsets
        self.offset_conv = nn.Conv2d(in_channels, 2 * kernel_size * kernel_size, kernel_size=kernel_size, 
                                     stride=stride, padding=padding, bias=True)
        
        # Main convolution weights
        self.weight = nn.Parameter(torch.Tensor(out_channels, in_channels // groups, kernel_size, kernel_size))
        self.bias = nn.Parameter(torch.Tensor(out_channels)) if bias else None

        self.reset_parameters()

    def reset_parameters(self):
        nn.init.kaiming_uniform_(self.weight, a=0)
        if self.bias is not None:
            nn.init.zeros_(self.bias)
        nn.init.zeros_(self.offset_conv.weight)
        nn.init.zeros_(self.offset_conv.bias)

    def forward(self, x):
        offset = self.offset_conv(x)
        return deform_conv2d(x, offset, self.weight, self.bias, stride=self.stride, padding=self.padding, 
                             dilation=self.dilation)

class AdaptiveFPN(nn.Module):
    def __init__(self, in_channels_list, out_channels):
        super(AdaptiveFPN, self).__init__()
        self.lateral_convs = nn.ModuleList()
        self.fpn_convs = nn.ModuleList()

        for in_channels in in_channels_list:
            self.lateral_convs.append(nn.Conv2d(in_channels, out_channels, 1))
        
        # Use DeformableConv for top-down path, except for the highest level
        for _ in range(len(in_channels_list) - 1):
            self.fpn_convs.append(DeformableConv2d(out_channels, out_channels, kernel_size=3, padding=1))

    def forward(self, inputs):
        # inputs is a list of features from backbone, e.g., [c2, c3, c4, c5]
        
        # Build laterals
        laterals = [
            lat_conv(inputs[i])
            for i, lat_conv in enumerate(self.lateral_convs)
        ]

        # Build top-down path
        used_backbone_levels = len(laterals)
        results = []
        
        # Start from the highest level feature
        prev_feature = laterals[-1]
        results.append(prev_feature)

        for i in range(used_backbone_levels - 2, -1, -1):
            # Upsample previous feature and add to current lateral
            top_down_feature = F.interpolate(prev_feature, scale_factor=2.0, mode='nearest')
            current_lateral = laterals[i]
            fused_feature = current_lateral + top_down_feature
            
            # Apply deformable conv for smoothing
            smoothed_feature = self.fpn_convs[i](fused_feature)
            results.insert(0, smoothed_feature)
            prev_feature = smoothed_feature
            
        return results

class AuxiliaryHead(nn.Module):
    def __init__(self, in_channels, num_classes):
        super().__init__()
        self.head = nn.Sequential(
            nn.Conv2d(in_channels, in_channels // 4, 3, padding=1, bias=False),
            nn.SyncBatchNorm(in_channels // 4),
            nn.ReLU(inplace=True),
            nn.Dropout(0.1),
            nn.Conv2d(in_channels // 4, num_classes, 1)
        )
    def forward(self, x):
        return self.head(x)

# --- Main Model: SwinAdaptiveFPN ---
class SwinAdaptiveFPN(nn.Module):
    def __init__(self, config):
        super().__init__()
        print("Initializing SwinAdaptiveFPN...")
        
        # 1. Backbone
        backbone_config = config.get('backbone', {})
        backbone_config['img_size'] = config.get('img_size', 512)
        self.backbone = build_backbone(backbone_config)
        backbone_channels = [info['num_chs'] for info in self.backbone.feature_info]
        
        # 2. Neck (AdaptiveFPN)
        fpn_out_channels = config.get('fpn_out_channels', 256)
        # We typically use features from c2, c3, c4, c5 for FPN
        self.fpn = AdaptiveFPN(in_channels_list=backbone_channels, out_channels=fpn_out_channels)
        
        # 3. Shared Head for final predictions
        num_classes = config.get('num_classes', 104)
        head_out_channels = 256
        self.shared_head = nn.Sequential(
            nn.Conv2d(fpn_out_channels * len(backbone_channels), head_out_channels, 3, padding=1, bias=False),
            nn.SyncBatchNorm(head_out_channels),
            nn.ReLU(inplace=True)
        )

        # 4. Final Prediction Heads
        self.seg_head = nn.Conv2d(head_out_channels, num_classes, 1)
        self.boundary_head = nn.Sequential(
            nn.Conv2d(head_out_channels, head_out_channels // 4, 3, padding=1, bias=False),
            nn.SyncBatchNorm(head_out_channels // 4),
            nn.ReLU(inplace=True),
            nn.Conv2d(head_out_channels // 4, 1, 1)
        )
        
        # 5. Auxiliary Head (attached to a mid-level backbone feature)
        self.aux_head = AuxiliaryHead(in_channels=backbone_channels[2], num_classes=num_classes)

        print("SwinAdaptiveFPN assembled successfully.")

    def forward(self, images):
        target_size = images.shape[-2:]
        
        features = self.backbone(images)
        c1, c2, c3, c4 = features

        # CRITICAL BUG FIX: timm Swin models with features_only=True output (B, H, W, C).
        # This line is NECESSARY to convert them to (B, C, H, W) for subsequent layers.
        c1, c2, c3, c4 = [f.permute(0, 3, 1, 2) if f.ndim == 4 else f for f in [c1, c2, c3, c4]]

        # --- FPN Neck ---
        fpn_features = self.fpn([c1, c2, c3, c4])
        
        # --- Final Prediction Heads ---
        # Upsample all FPN features to the same size (size of the first FPN output) before concatenating
        base_size = fpn_features[0].shape[-2:]
        processed_fpn_features = [fpn_features[0]]
        processed_fpn_features.extend([
            F.interpolate(feature, base_size, mode='bilinear', align_corners=False)
            for feature in fpn_features[1:]
        ])
        concatenated_features = torch.cat(processed_fpn_features, dim=1)
        shared_features = self.shared_head(concatenated_features)
        
        seg_logits = self.seg_head(shared_features)
        boundary_logits = self.boundary_head(shared_features)
        
        # --- Auxiliary Head ---
        aux_logits = self.aux_head(c3)

        # Upsample all outputs to target size
        seg_logits = F.interpolate(seg_logits, target_size, mode='bilinear', align_corners=False)
        boundary_logits = F.interpolate(boundary_logits, target_size, mode='bilinear', align_corners=False)
        aux_logits = F.interpolate(aux_logits, target_size, mode='bilinear', align_corners=False)
        
        return seg_logits, boundary_logits.squeeze(1), aux_logits