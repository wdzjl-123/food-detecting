import timm
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.ops import FeaturePyramidNetwork
import os

# --- Helper function to build the backbone ---
def build_backbone(config):
    backbone_name = config.get('backbone_name', 'swin_base_patch4_window7_224')
    pretrained = config.get('pretrained', True)
    img_size = config.get('img_size', 448)
    out_indices = config.get('out_indices', (0, 1, 2, 3))
    print(f"Building backbone: {backbone_name} for image size {img_size}x{img_size}")
    backbone = timm.create_model(
        backbone_name, pretrained=pretrained, features_only=True,
        out_indices=out_indices, img_size=img_size
    )
    backbone.feature_info = backbone.feature_info.get_dicts()
    print(f"  - Feature channels: {[info['num_chs'] for info in backbone.feature_info]}")
    return backbone

# --- Text-Image Fusion Module (with Gating) ---
class CrossAttentionFusion(nn.Module):
    """
    Uses Cross-Attention to fuse image features with text embeddings,
    enhanced with a gating mechanism to balance visual and semantic features.
    """
    def __init__(self, image_embed_dim, text_embed_dim, num_heads=8):
        super().__init__()
        self.image_embed_dim = image_embed_dim
        self.text_embed_dim = text_embed_dim
        
        self.text_projection = nn.Linear(text_embed_dim, image_embed_dim)
        
        self.cross_attention = nn.MultiheadAttention(
            embed_dim=image_embed_dim,
            num_heads=num_heads,
            batch_first=True
        )
        self.norm1 = nn.LayerNorm(image_embed_dim)
        self.ffn = nn.Sequential(
            nn.Linear(image_embed_dim, image_embed_dim * 4),
            nn.GELU(),
            nn.Linear(image_embed_dim * 4, image_embed_dim)
        )
        self.norm2 = nn.LayerNorm(image_embed_dim)

        # Gating mechanism
        self.gate_conv = nn.Sequential(
            nn.Conv2d(image_embed_dim, 1, kernel_size=1, bias=True),
            nn.Sigmoid()
        )

    def forward(self, image_features, text_features):
        # image_features: (B, C, H, W)
        # text_features: (NumClasses, TextEmbedDim)

        text_features = text_features.to(image_features.dtype)
        
        B, C, H, W = image_features.shape
        
        # 1. Prepare features for attention
        img_seq = image_features.flatten(2).permute(0, 2, 1)
        text_seq = self.text_projection(text_features).unsqueeze(0).expand(B, -1, -1)
        
        # 2. Apply Cross-Attention and FFN to get the text-enhanced component
        attn_output, _ = self.cross_attention(query=img_seq, key=text_seq, value=text_seq)
        text_enhanced_seq = self.norm1(img_seq + attn_output)
        text_enhanced_seq = self.norm2(text_enhanced_seq + self.ffn(text_enhanced_seq))
        
        # Reshape back to (B, C, H, W)
        text_enhanced_features = text_enhanced_seq.permute(0, 2, 1).view(B, C, H, W)
        
        # 3. Compute the adaptive gate from the original image features
        gate = self.gate_conv(image_features)
        
        # 4. Combine original and text-enhanced features using the gate
        # This allows the model to decide how much semantic info to blend in.
        fused_features = gate * text_enhanced_features + (1 - gate) * image_features
        
        return fused_features

# --- Main Model: GourmetNetV2 ---
class GourmetNetV2(nn.Module):
    def __init__(self, config):
        super().__init__()
        print("Initializing GourmetNetV2 (Swin + PPM + TextFusion)...")
        
        # 1. Backbone
        backbone_config = config.get('backbone', {})
        backbone_config['img_size'] = config.get('img_size', 448)
        self.backbone = build_backbone(backbone_config)
        backbone_channels = [info['num_chs'] for info in self.backbone.feature_info]
        
        # 2. PPM for the deepest feature
        ppm_config = config.get('ppm', {})
        ppm_in_channels = backbone_channels[-1]
        ppm_out_channels = ppm_config.get('out_channels', 512)
        self.ppm = PPM(in_channels=ppm_in_channels, out_channels=ppm_out_channels)
        
        # 3. Text Embeddings and Fusion Module
        text_embed_path = config.get('text_embeddings_path', 'gourmetnet_v2_ppm/class_embeddings.pt')
        if not os.path.exists(text_embed_path):
            raise FileNotFoundError(f"Text embeddings not found at {text_embed_path}. Please run prepare_text_embeddings.py first.")
        
        # Load embeddings and register as a non-trainable buffer
        class_embeddings = torch.load(text_embed_path, weights_only=True)
        self.register_buffer("class_embeddings", class_embeddings)
        
        # The fusion module will operate on the PPM output
        self.text_fusion = CrossAttentionFusion(
            image_embed_dim=ppm_out_channels,
            text_embed_dim=self.class_embeddings.shape[1] # Should be 512 from CLIP
        )
        
        # 4. Neck (FPN)
        fpn_in_channels = backbone_channels[:-1] + [ppm_out_channels]
        fpn_out_channels = config.get('fpn_out_channels', 256)
        self.fpn = FeaturePyramidNetwork(fpn_in_channels, out_channels=fpn_out_channels)
        
        # 5. Head
        num_classes = config.get('num_classes', 104)
        self.head = FPNSegmentationHead(
            in_channels_list=[fpn_out_channels] * len(fpn_in_channels),
            out_channels=128,
            num_classes=num_classes
        )
        
        print("GourmetNetV2 assembled successfully.")

    def forward(self, images):
        target_size = images.shape[-2:]
        
        features = self.backbone(images)
        features = [f.permute(0, 3, 1, 2) for f in features]
        
        # Enhance the deepest feature with PPM
        deepest_feature = features[-1]
        ppm_out = self.ppm(deepest_feature)
        
        # Fuse the PPM output with text embeddings
        fused_ppm_out = self.text_fusion(ppm_out, self.class_embeddings)
        
        # Replace the original deepest feature with the fused one
        features_for_fpn = features[:-1] + [fused_ppm_out]
        
        fpn_input = {f'feat{i}': f for i, f in enumerate(features_for_fpn)}
        fpn_output = self.fpn(fpn_input)
        fpn_features = list(fpn_output.values())
        
        logits = self.head(fpn_features, target_size)
        
        return logits

# --- Re-usable modules from previous versions ---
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

class FPNSegmentationHead(nn.Module):
    def __init__(self, in_channels_list, out_channels, num_classes):
        super().__init__()
        self.convs = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
                nn.BatchNorm2d(out_channels),
                nn.ReLU(inplace=True)
            ) for in_channels in in_channels_list
        ])
        self.final_conv = nn.Conv2d(len(in_channels_list) * out_channels, num_classes, 1)

    def forward(self, features, target_size):
        base_size = features[0].shape[-2:]
        processed_features = [self.convs[0](features[0])]
        processed_features.extend([
            F.interpolate(self.convs[i](features[i]), base_size, mode='bilinear', align_corners=False)
            for i in range(1, len(features))
        ])
        x = torch.cat(processed_features, dim=1)
        x = self.final_conv(x)
        return F.interpolate(x, target_size, mode='bilinear', align_corners=False)
