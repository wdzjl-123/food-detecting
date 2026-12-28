import timm
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.ops import FeaturePyramidNetwork

def build_backbone(config):
    """
    Builds the backbone model using the timm library.
    """
    backbone_name = config.get('backbone_name', 'resnet50')
    pretrained = config.get('pretrained', True)
    out_indices = config.get('out_indices', (1, 2, 3, 4))

    print(f"Building backbone: {backbone_name}")
    
    backbone = timm.create_model(
        backbone_name,
        pretrained=pretrained,
        features_only=True,
        out_indices=out_indices
    )
    backbone.feature_info = backbone.feature_info.get_dicts()
    print(f"  - Feature channels: {[info['num_chs'] for info in backbone.feature_info]}")
    return backbone

class FPNSegmentationHead(nn.Module):
    """A simple segmentation head for FPN."""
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
        # Upsample all features to the size of the first feature map
        base_size = features[0].shape[-2:]
        processed_features = [self.convs[0](features[0])]

        for i in range(1, len(features)):
            feat = self.convs[i](features[i])
            feat = F.interpolate(feat, size=base_size, mode='bilinear', align_corners=False)
            processed_features.append(feat)
        
        # Concatenate and make final prediction
        x = torch.cat(processed_features, dim=1)
        x = self.final_conv(x)
        
        # Upsample to the original image size
        x = F.interpolate(x, size=target_size, mode='bilinear', align_corners=False)
        return x

class FPNBaselineModel(nn.Module):
    """
    A baseline model using a standard Backbone + FPN + Segmentation Head.
    """
    def __init__(self, config):
        super().__init__()
        print("Initializing FPN Baseline Model...")
        
        # 1. Backbone
        self.backbone = build_backbone(config.get('backbone', {}))
        backbone_channels = [info['num_chs'] for info in self.backbone.feature_info]
        
        # 2. Neck (FPN)
        fpn_out_channels = config.get('fpn_out_channels', 256)
        self.fpn = FeaturePyramidNetwork(backbone_channels, out_channels=fpn_out_channels)
        
        # 3. Head
        num_classes = config.get('num_classes', 104) # 103 classes + 1 background
        self.head = FPNSegmentationHead(
            in_channels_list=[fpn_out_channels] * len(backbone_channels),
            out_channels=128,
            num_classes=num_classes
        )
        
        print("FPN Baseline Model assembled successfully.")

    def forward(self, images):
        target_size = images.shape[-2:]
        
        # Backbone features (e.g., from a ResNet)
        features = self.backbone(images)
        
        # FPN requires a dictionary of features
        fpn_input = {f'feat{i}': f for i, f in enumerate(features)}
        
        # Neck features
        fpn_output = self.fpn(fpn_input)
        
        # The output of torchvision FPN is an ordered dict, convert to list
        fpn_features = list(fpn_output.values())
        
        # Head prediction
        logits = self.head(fpn_features, target_size)
        
        return logits

if __name__ == '__main__':
    print("--- Testing FPN Baseline Model ---")
    
    test_config = {
        'backbone': {
            'backbone_name': 'resnet18',
            'pretrained': False,
            'out_indices': (1, 2, 3, 4),
        },
        'fpn_out_channels': 128,
        'num_classes': 104
    }
    
    model = FPNBaselineModel(test_config)
    model.eval()
    
    dummy_input = torch.randn(2, 3, 256, 256)
    print(f"\nTesting forward pass with input shape: {dummy_input.shape}")
    
    with torch.no_grad():
        output = model(dummy_input)
    
    print(f"Output shape: {output.shape}")
    assert output.shape == (2, 104, 256, 256)
    print("\nTest PASSED: Model structure is correct.")
