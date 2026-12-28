import torch
import torch.nn as nn
import torch.nn.functional as F
import timm


# --- 其他模块定义保持不变 ---
class SwinTransformerBlock(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=1)
        print("SwinTransformerBlock: Placeholder initialized. Actual implementation is complex.")

    def forward(self, x):
        return self.conv(x)


class AttentionGate(nn.Module):
    def __init__(self, F_g, F_l, F_int):
        super().__init__()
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


class DecoderBlock(nn.Module):
    def __init__(self, in_channels_high, in_channels_low, out_channels):
        super().__init__()
        self.upsample = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
        self.attention = AttentionGate(F_g=in_channels_high, F_l=in_channels_low, F_int=in_channels_low)
        self.conv_block = nn.Sequential(
            nn.Conv2d(in_channels_high + in_channels_low, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, high_feat, low_feat):
        high_feat_up = self.upsample(high_feat)
        low_feat_att = self.attention(g=high_feat_up, x=low_feat)
        concat_feat = torch.cat([high_feat_up, low_feat_att], dim=1)
        return self.conv_block(concat_feat)


class EdgeRefinementModule(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.semantic_path = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1)
        self.sobel_conv = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False)
        self.fusion_conv = nn.Conv2d(out_channels * 2, out_channels, kernel_size=3, padding=1)
        print("EdgeRefinementModule: Placeholder initialized.")

    def forward(self, x):
        semantic_features = self.semantic_path(x)
        edge_features = self.sobel_conv(x)
        fused = torch.cat([semantic_features, edge_features], dim=1)
        return self.fusion_conv(fused)


# -----------------  以下是修正部分  -----------------

class EfficientNetSwinUNet(nn.Module):
    def __init__(self, num_classes=1, pretrained=True):
        super().__init__()

        # 1. 编码器 (Encoder)
        self.encoder = timm.create_model('efficientnet_b3', pretrained=pretrained, features_only=True)
        encoder_channels = self.encoder.feature_info.channels()

        # 2. 瓶颈 (Bottleneck)
        self.swin_bottleneck = SwinTransformerBlock(encoder_channels[4], 512)

        # 3. 解码器 (Decoder)
        self.decoder1 = DecoderBlock(512, encoder_channels[3], 256)
        self.decoder2 = DecoderBlock(256, encoder_channels[2], 128)
        self.decoder3 = DecoderBlock(128, encoder_channels[1], 64)
        self.decoder4 = DecoderBlock(64, encoder_channels[0], 32)

        # 4. 边缘优化模块 (Edge Refinement Module)
        self.edge_module = EdgeRefinementModule(encoder_channels[0], 32)

        # 5. 最终融合与输出层 (Final Fusion and Segmentation Head)
        self.final_fusion_conv = nn.Sequential(
            nn.Conv2d(32 + 32, 32, kernel_size=3, padding=1),  # 融合解码器和边缘模块的特征
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True)
        )
        self.segmentation_head = nn.Conv2d(32, num_classes, kernel_size=1)

    def forward(self, x):
        # 编码器前向传播
        features = self.encoder(x)
        e1, e2, e3, e4, e5 = features  # 从浅到深的特征 (e1 尺寸为 128x128)

        # 瓶颈层
        bottleneck_out = self.swin_bottleneck(e5)

        # 解码器前向传播
        d1 = self.decoder1(bottleneck_out, e4)
        d2 = self.decoder2(d1, e3)
        d3 = self.decoder3(d2, e2)
        d4 = self.decoder4(d3, e1)  # d4 输出尺寸为 128x128

        # 边缘优化路径
        edge_out = self.edge_module(e1)  # edge_out 输出尺寸为 128x128

        # --- 修正后的融合逻辑 ---
        # 1. 在 128x128 分辨率下融合
        fused_features = self.final_fusion_conv(torch.cat([d4, edge_out], dim=1))

        # 2. 上采样到 256x256
        fused_upsampled = F.interpolate(fused_features, scale_factor=2, mode='bilinear', align_corners=True)

        # 3. 通过分割头得到最终输出
        output = self.segmentation_head(fused_upsampled)

        # 4. 确保最终输出尺寸与输入一致 (如果输入不是256x256)
        output = F.interpolate(output, size=x.shape[2:], mode='bilinear', align_corners=True)

        return output


# --- 使用示例保持不变 ---
if __name__ == '__main__':
    dummy_input = torch.randn(1, 3, 256, 256)
    model = EfficientNetSwinUNet(num_classes=1, pretrained=False)
    output = model(dummy_input)
    print(f"Input shape: {dummy_input.shape}")
    print(f"Output shape: {output.shape}")