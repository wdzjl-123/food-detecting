import timm
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.ops import FeaturePyramidNetwork

def build_backbone(config):
    """Builds the backbone model using the timm library."""
    backbone_name = config.get('backbone_name', 'swin_base_patch4_window7_224')
    pretrained = config.get('pretrained', True)
    img_size = config.get('img_size', 224) # Get img_size from config
    out_indices = config.get('out_indices', (0, 1, 2, 3))

    print(f"Building backbone: {backbone_name} for image size {img_size}x{img_size}")
    
    backbone = timm.create_model(
        backbone_name,
        pretrained=pretrained,
        features_only=True,
        out_indices=out_indices,
        img_size=img_size # Pass the image size to the model
    )
    backbone.feature_info = backbone.feature_info.get_dicts()
    print(f"  - Feature channels: {[info['num_chs'] for info in backbone.feature_info]}")
    return backbone

class PPM(nn.Module):
    """Pyramid Pooling Module from PSPNet."""
    def __init__(self, in_channels, out_channels, pool_scales=(1, 2, 3, 6)):
        super().__init__()
        self.pool_layers = nn.ModuleList()
        for scale in pool_scales:
            self.pool_layers.append(nn.Sequential(
                nn.AdaptiveAvgPool2d(scale),
                nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False),
                nn.BatchNorm2d(out_channels),
                nn.ReLU(inplace=True)
            ))
        
        # Convolution for the original feature map
        self.conv_original = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )
        
        # Final convolution to merge all features
        self.conv_last = nn.Sequential(
            nn.Conv2d(out_channels * (len(pool_scales) + 1), out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        target_size = x.shape[-2:]
        
        # Process original feature
        feats = [self.conv_original(x)]
        
        # Process pooled features
        for pool_layer in self.pool_layers:
            pooled = pool_layer(x)
            upsampled = F.interpolate(pooled, size=target_size, mode='bilinear', align_corners=False)
            feats.append(upsampled)
            
        # Concatenate and process
        x = torch.cat(feats, dim=1)
        x = self.conv_last(x)
        return x

class STPPNLikeModel(nn.Module):
    """
    A model inspired by STPPN, using a powerful Backbone + PPM + FPN + Head.
    """
    def __init__(self, config):
        super().__init__()
        print("Initializing STPPN-Like Model...")
        
        # 1. Backbone
        backbone_config = config.get('backbone', {})
        # Pass the global img_size to the backbone config
        backbone_config['img_size'] = config.get('img_size', 224)
        self.backbone = build_backbone(backbone_config)
        backbone_channels = [info['num_chs'] for info in self.backbone.feature_info]
        
        # 2. PPM for the deepest feature
        ppm_config = config.get('ppm', {})
        ppm_in_channels = backbone_channels[-1]
        ppm_out_channels = ppm_config.get('out_channels', 512)
        self.ppm = PPM(in_channels=ppm_in_channels, out_channels=ppm_out_channels)
        
        # The input channels to FPN are now modified
        fpn_in_channels = backbone_channels[:-1] + [ppm_out_channels]
        
        # 3. Neck (FPN)
        fpn_out_channels = config.get('fpn_out_channels', 256)
        self.fpn = FeaturePyramidNetwork(fpn_in_channels, out_channels=fpn_out_channels)
        
        # 4. Head
        num_classes = config.get('num_classes', 104)
        self.head = FPNSegmentationHead(
            in_channels_list=[fpn_out_channels] * len(fpn_in_channels),
            out_channels=128,
            num_classes=num_classes
        )
        
        print("STPPN-Like Model assembled successfully.")

    def forward(self, images):
        target_size = images.shape[-2:]
        
        features = self.backbone(images)
        
        # --- FIX: Permute dimensions for Conv2d compatibility ---
        # Swin Transformer outputs (B, H, W, C), Conv2d expects (B, C, H, W)
        features = [f.permute(0, 3, 1, 2) for f in features]
        # ---------------------------------------------------------
        
        # Enhance the deepest feature with PPM
        deepest_feature = features[-1]
        ppm_out = self.ppm(deepest_feature)
        
        # Replace the original deepest feature with the PPM-enhanced one
        features_for_fpn = features[:-1] + [ppm_out]
        
        fpn_input = {f'feat{i}': f for i, f in enumerate(features_for_fpn)}
        fpn_output = self.fpn(fpn_input)
        fpn_features = list(fpn_output.values())
        
        logits = self.head(fpn_features, target_size)
        
        return logits

class FPNSegmentationHead(nn.Module): # A simple segmentation head for FPN (retained from baseline)."""
    def __init__(self, in_channels_list, out_channels, num_classes):
        super().__init__()
        self.convs = nn.ModuleList()
        for in_channels in in_channels_list:
            self.convs.append(
                nn.Sequential(
                    nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
                    nn.BatchNorm2d(out_channels),
                    nn.ReLU(inplace=True)
                )
            )
        
        self.final_conv = nn.Conv2d(len(in_channels_list) * out_channels, num_classes, kernel_size=1)

    def forward(self, features, target_size):
        base_size = features[0].shape[-2:]
        processed_features = [self.convs[0](features[0])]

        for i in range(1, len(features)):
            feat = self.convs[i](features[i])
            feat = F.interpolate(feat, size=base_size, mode='bilinear', align_corners=False)
            processed_features.append(feat)
        
        x = torch.cat(processed_features, dim=1)
        x = self.final_conv(x)
        x = F.interpolate(x, size=target_size, mode='bilinear', align_corners=False)
        return x

if __name__ == '__main__':
    print("--- Testing STPPN-Like Model ---")
    
    test_config = {
        'backbone': {
            'backbone_name': 'swin_tiny_patch4_window7_224', # Use a smaller Swin for testing
            'pretrained': False,
            'out_indices': (0, 1, 2, 3),
        },
        'ppm': {
            'out_channels': 256,
        },
        'fpn_out_channels': 128,
        'num_classes': 104
    }
    
    model = STPPNLikeModel(test_config)
    model.eval()
    
    dummy_input = torch.randn(2, 3, 224, 224)
    print(f"\nTesting forward pass with input shape: {dummy_input.shape}")
    
    with torch.no_grad():
        output = model(dummy_input)
    
    print(f"Output shape: {output.shape}")
    assert output.shape == (2, 104, 224, 224)
    print("\nTest PASSED: Model structure is correct.")