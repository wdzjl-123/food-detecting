# snake_food_segmentation/models/efficient_unet_attention.py
import torch
import torch.nn as nn
import torch.nn.functional as F
import timm

# =================================================================================
# 1. 注意力门 (Attention Gate) 模块
# =================================================================================
class AttentionGate(nn.Module):
    def __init__(self, F_g, F_l, F_int):
        super(AttentionGate, self).__init__()
        self.W_g = nn.Sequential(
            nn.Conv2d(F_g, F_int, kernel_size=1, bias=True),
            nn.BatchNorm2d(F_int)
        )
        self.W_x = nn.Sequential(
            nn.Conv2d(F_l, F_int, kernel_size=1, bias=True),
            nn.BatchNorm2d(F_int)
        )
        self.psi = nn.Sequential(
            nn.Conv2d(F_int, 1, kernel_size=1, bias=True),
            nn.BatchNorm2d(1),
            nn.Sigmoid()
        )
        self.relu = nn.ReLU(inplace=True)

    def forward(self, g, x):
        g1 = self.W_g(g)
        x1 = self.W_x(x)
        psi = self.relu(g1 + x1)
        psi = self.psi(psi)
        return x * psi

# =================================================================================
# 2. 修改后的U-Net解码器块
# =================================================================================
class DecoderBlock(nn.Module):
    def __init__(self, in_channels, skip_channels, out_channels):
        super().__init__()
        self.upsample = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
        self.attention = AttentionGate(F_g=in_channels, F_l=skip_channels, F_int=skip_channels // 2)
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels + skip_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x, skip_feature):
        x_upsampled = self.upsample(x)
        attention_map = self.attention(g=x_upsampled, x=skip_feature)
        x = torch.cat([x_upsampled, attention_map], dim=1)
        return self.conv(x)

# =================================================================================
# 3. 组装完整的 EfficientUNetAttention 模型
# =================================================================================
class UNetDecoder(nn.Module):
    def __init__(self, encoder_channels, decoder_channels):
        super().__init__()
        # Reverse channels for decoder processing (from deep to shallow)
        encoder_channels = encoder_channels[::-1]
        head_channels = encoder_channels[0]
        in_channels = [head_channels] + list(decoder_channels[:-1])
        skip_channels = list(encoder_channels[1:])
        out_channels = decoder_channels

        self.blocks = nn.ModuleList([
            DecoderBlock(in_ch, skip_ch, out_ch)
            for in_ch, skip_ch, out_ch in zip(in_channels, skip_channels, out_channels)
        ])

    def forward(self, encoder_features):
        features = encoder_features[::-1]
        x = features[0]
        skips = features[1:]
        
        for i, block in enumerate(self.blocks):
            skip_feature = skips[i]
            x = block(x, skip_feature)
            
        return x

class EfficientUNetAttention(nn.Module):
    def __init__(
        self,
        encoder_name='efficientnet_b3',
        pretrained=True,
        decoder_channels=(256, 128, 64, 32), # 4 blocks for 4 skip connections
        num_classes=1
    ):
        super().__init__()
        
        self.encoder = timm.create_model(
            encoder_name,
            features_only=True,
            pretrained=pretrained,
            out_indices=(0, 1, 2, 3, 4) # Standard practice: 5 feature maps for 4 decoder blocks
        )
        encoder_channels = [info['num_chs'] for info in self.encoder.feature_info]
        
        self.decoder = UNetDecoder(
            encoder_channels=encoder_channels,
            decoder_channels=decoder_channels
        )
        
        # Ensure the segmentation head matches the final decoder output channels
        self.segmentation_head = nn.Conv2d(decoder_channels[-1], num_classes, kernel_size=1)

    def forward(self, x):
        input_size = x.shape[2:]
        features = self.encoder(x)
        
        decoder_output = self.decoder(features)
        
        logits = self.segmentation_head(decoder_output)
        
        upsampled_logits = F.interpolate(logits, size=input_size, mode='bilinear', align_corners=False)

        return upsampled_logits

if __name__ == '__main__':
    print("--- Model Test: EfficientUNetAttention ---")
    # Test with a different encoder to ensure flexibility
    model = EfficientUNetAttention(encoder_name='efficientnet_b1', decoder_channels=(256, 128, 64, 32))
    model.eval()
    print("Model created successfully.")

    # Standard input size for testing
    dummy_input = torch.randn(2, 3, 256, 256)
    print(f"Input shape: {dummy_input.shape}")

    with torch.no_grad():
        output_logits = model(dummy_input)

    print(f"Output logits shape: {output_logits.shape}")
    # The output must match the input spatial dimensions and have the correct batch size and class number
    assert output_logits.shape == (2, 1, 256, 256)
    print("\nTest PASSED. Model is ready for training.")
