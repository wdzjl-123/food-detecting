import timm
import torch
import torch.nn as nn
import torch.nn.functional as F
import os

# --- Backbone Builder ---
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

# --- Contextual Modules (ASPP & PPM) ---
class PPM(nn.Module):
    def __init__(self, in_channels, out_channels, pool_scales=(1, 2, 3, 6)):
        super().__init__()
        self.pool_layers = nn.ModuleList([
            nn.Sequential(
                nn.AdaptiveAvgPool2d(scale),
                nn.Conv2d(in_channels, out_channels, 1, bias=False),
                nn.BatchNorm2d(out_channels),
                nn.ReLU(inplace=True)
            ) for scale in pool_scales
        ])
        self.conv_original = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )
        self.conv_last = nn.Sequential(
            nn.Conv2d(out_channels * (len(pool_scales) + 1), out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        target_size = x.shape[-2:]
        feats = [self.conv_original(x)]
        feats.extend([F.interpolate(pool(x), target_size, mode='bilinear', align_corners=False) for pool in self.pool_layers])
        x = torch.cat(feats, dim=1)
        return self.conv_last(x)

class ASPP(nn.Module):
    def __init__(self, in_channels, out_channels, atrous_rates=(3, 6, 12)):
        super().__init__()
        modules = []
        modules.append(nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        ))
        for rate in atrous_rates:
            modules.append(nn.Sequential(
                nn.Conv2d(in_channels, out_channels, 3, padding=rate, dilation=rate, bias=False),
                nn.BatchNorm2d(out_channels),
                nn.ReLU(inplace=True)
            ))
        self.convs = nn.ModuleList(modules)
        self.project = nn.Sequential(
            nn.Conv2d(len(self.convs) * out_channels, out_channels, 1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Dropout(0.1)
        )

    def forward(self, x):
        res = []
        for conv in self.convs:
            res.append(conv(x))
        res = torch.cat(res, dim=1)
        return self.project(res)

# --- Fusion and Neck Modules ---
class AttentionFusion(nn.Module):
    """Simple Attention-based Fusion for ASPP and PPM outputs."""
    def __init__(self, in_channels_high, in_channels_low, out_channels):
        super().__init__()
        self.conv_low = nn.Conv2d(in_channels_low, out_channels, 1, bias=False)
        self.conv_high = nn.Conv2d(in_channels_high, out_channels, 1, bias=False)
        self.conv_out = nn.Sequential(
            nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, high_res_feat, low_res_feat):
        low_res_feat_upsampled = F.interpolate(low_res_feat, size=high_res_feat.shape[-2:], mode='bilinear', align_corners=False)
        high_proj = self.conv_high(high_res_feat)
        low_proj = self.conv_low(low_res_feat_upsampled)
        fused = high_proj + low_proj
        return self.conv_out(fused)

class ConvBlock(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )
    def forward(self, x):
        return self.block(x)

class FusionNeck(nn.Module):
    """Custom Bi-directional Fusion Neck."""
    def __init__(self, in_channels_list, out_channels):
        super().__init__()
        c1_in, c2_in, c_context_in = in_channels_list
        
        # Top-down pathway convolutions
        self.td_conv_context = ConvBlock(c_context_in, out_channels)
        self.td_conv2 = ConvBlock(c2_in + out_channels, out_channels)
        self.td_conv1 = ConvBlock(c1_in + out_channels, out_channels)
        
        # Bottom-up pathway convolutions
        self.bu_conv1 = ConvBlock(out_channels, out_channels)
        self.bu_conv2 = ConvBlock(out_channels * 2, out_channels)
        self.bu_conv_context = ConvBlock(out_channels * 2, out_channels)

    def forward(self, c1, c2, context_feat):
        # --- Top-down pathway ---
        td_feat_context = self.td_conv_context(context_feat)
        
        td_feat2_in = F.interpolate(td_feat_context, size=c2.shape[-2:], mode='bilinear', align_corners=False)
        td_feat2 = self.td_conv2(torch.cat([c2, td_feat2_in], dim=1))
        
        td_feat1_in = F.interpolate(td_feat2, size=c1.shape[-2:], mode='bilinear', align_corners=False)
        td_feat1 = self.td_conv1(torch.cat([c1, td_feat1_in], dim=1))
        
        # --- Bottom-up pathway ---
        bu_feat1 = self.bu_conv1(td_feat1)
        
        bu_feat2_in = F.interpolate(bu_feat1, size=c2.shape[-2:], mode='bilinear', align_corners=False)
        bu_feat2 = self.bu_conv2(torch.cat([td_feat2, bu_feat2_in], dim=1))
        
        bu_feat_context_in = F.interpolate(bu_feat2, size=context_feat.shape[-2:], mode='bilinear', align_corners=False)
        bu_feat_context = self.bu_conv_context(torch.cat([td_feat_context, bu_feat_context_in], dim=1))
        
        return [bu_feat1, bu_feat2, bu_feat_context]

class SegmentationHead(nn.Module):
    def __init__(self, in_channels, mid_channels, num_classes):
        super().__init__()
        self.head = nn.Sequential(
            nn.Conv2d(in_channels, mid_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(mid_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid_channels, num_classes, 1)
        )
    def forward(self, x):
        return self.head(x)

# --- Main Model: SwinFusionNet ---
class SwinFusionNet(nn.Module):
    def __init__(self, config):
        super().__init__()
        print("Initializing SwinFusionNet...")
        
        # 1. Backbone
        backbone_config = config.get('backbone', {})
        backbone_config['img_size'] = config.get('img_size', 512)
        self.backbone = build_backbone(backbone_config)
        c1_ch, c2_ch, c3_ch, c4_ch = [info['num_chs'] for info in self.backbone.feature_info]
        
        # 2. Context Modules
        fusion_config = config.get('fusion_net', {})
        ppm_out_ch = fusion_config.get('ppm_out_channels', 512)
        aspp_out_ch = fusion_config.get('aspp_out_channels', 512)
        self.ppm = PPM(in_channels=c4_ch, out_channels=ppm_out_ch)
        self.aspp = ASPP(in_channels=c3_ch, out_channels=aspp_out_ch)
        
        # 3. Context Fusion
        context_fusion_ch = fusion_config.get('context_fusion_channels', 512)
        self.context_fusion = AttentionFusion(
            in_channels_high=aspp_out_ch, 
            in_channels_low=ppm_out_ch, 
            out_channels=context_fusion_ch
        )
        
        # 4. Fusion Neck
        neck_out_ch = fusion_config.get('neck_out_channels', 256)
        self.fusion_neck = FusionNeck(
            in_channels_list=[c1_ch, c2_ch, context_fusion_ch],
            out_channels=neck_out_ch
        )
        
        # 5. Segmentation Head
        num_classes = config.get('num_classes', 104)
        head_mid_ch = fusion_config.get('head_mid_channels', 256)
        self.seg_head = SegmentationHead(
            in_channels=neck_out_ch * 3, # 3 outputs from neck
            mid_channels=head_mid_ch,
            num_classes=num_classes
        )

        print("SwinFusionNet assembled successfully.")

    def forward(self, images):
        target_size = images.shape[-2:]
        
        # --- Backbone Features ---
        features = self.backbone(images)
        c1, c2, c3, c4 = features
        
        # timm backbones can return features in channels-last (NHWC) format.
        # PyTorch modules expect channels-first (NCHW), so we permute.
        c1, c2, c3, c4 = [f.permute(0, 3, 1, 2) for f in [c1, c2, c3, c4]]

        # --- Context Extraction & Fusion ---
        ppm_out = self.ppm(c4)
        aspp_out = self.aspp(c3)
        fused_context = self.context_fusion(aspp_out, ppm_out)

        # --- Fusion Neck ---
        neck_outputs = self.fusion_neck(c1, c2, fused_context)
        
        # --- Final Prediction ---
        # Upsample all neck features to the same size (size of the first output)
        base_size = neck_outputs[0].shape[-2:]
        processed_features = [neck_outputs[0]]
        processed_features.extend([
            F.interpolate(feature, base_size, mode='bilinear', align_corners=False)
            for feature in neck_outputs[1:]
        ])
        
        concatenated_features = torch.cat(processed_features, dim=1)
        seg_logits = self.seg_head(concatenated_features)
        
        # Upsample final output to target image size
        seg_logits = F.interpolate(seg_logits, target_size, mode='bilinear', align_corners=False)
        
        # During training, the loss function might handle multiple outputs.
        # For simplicity here, we return the primary segmentation output.
        # If auxiliary losses are needed, return a dictionary of outputs.
        return seg_logits
