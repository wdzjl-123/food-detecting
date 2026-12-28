# snake_food_segmentation/models/efficient_unet_snake.py
import torch
import torch.nn as nn
import torch.nn.functional as F
import timm
from .snake_model import SnakeConv  # 复用您项目中已有的SnakeConv模块
from ..utils import masks_to_contours # 复用您项目中已有的工具函数

# =================================================================================
# 步骤 2: 构建U-Net的解码器（上采样路径）
# =================================================================================

class DecoderBlock(nn.Module):
    """
    U-Net解码器中的一个标准块。
    它包含一个上采样层，一个拼接操作（与来自编码器的快捷连接特征），以及两个卷积层。
    """
    def __init__(self, in_channels, skip_channels, out_channels):
        super().__init__()
        # 上采样，使用双线性插值，将特征图尺寸放大两倍
        self.upsample = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
        
        # 卷积层，输入的通道数是上采样后的通道数 + 快捷连接的通道数
        # 输出通道数是指定的out_channels
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels + skip_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x, skip_feature):
        """
        前向传播。
        Args:
            x (torch.Tensor): 来自上一解码器块的输入特征图。
            skip_feature (torch.Tensor): 来自编码器对应层级的快捷连接特征图。
        Returns:
            torch.Tensor: 解码器块的输出。
        """
        x = self.upsample(x)
        x = torch.cat([x, skip_feature], dim=1)
        return self.conv(x)


class UNetDecoder(nn.Module):
    """
    U-Net的整个解码器部分，由多个DecoderBlock组成。
    """
    def __init__(self, encoder_channels, decoder_channels):
        super().__init__()
        # 反转编码器通道列表，以便从最深层开始构建解码器
        encoder_channels = encoder_channels[::-1]
        
        # 计算每个解码器块的输入通道数
        # 第一个解码器块（最深层）的输入是编码器最深层的输出
        # 后续解码器块的输入是前一个解码器块的输出
        head_channels = encoder_channels[0]
        in_channels = [head_channels] + list(decoder_channels[:-1])
        skip_channels = list(encoder_channels[1:])
        out_channels = decoder_channels

        # 根据计算出的通道数，实例化一系列的DecoderBlock
        self.blocks = nn.ModuleList([
            DecoderBlock(in_ch, skip_ch, out_ch)
            for in_ch, skip_ch, out_ch in zip(in_channels, skip_channels, out_channels)
        ])

    def forward(self, encoder_features):
        """
        前向传播。
        Args:
            encoder_features (list[torch.Tensor]): 编码器输出的一系列特征图，从浅到深。
        Returns:
            list[torch.Tensor]: 解码器在每个阶段输出的特征图，从深到浅。
        """
        # 反转编码器特征图列表，以便从最深层（列表末尾）开始处理
        features = encoder_features[::-1]
        
        x = features[0]  # 从最深层的特征开始
        skips = features[1:]
        
        decoder_outputs = []
        for i, block in enumerate(self.blocks):
            skip_feature = skips[i]
            x = block(x, skip_feature)
            decoder_outputs.append(x)
            
        return decoder_outputs


# =================================================================================
# 步骤 3 & 4 & 5: 组装完整的 EfficientUNetSnake 模型
# =================================================================================

class EfficientUNetSnake(nn.Module):
    """
    最终的模型：使用EfficientNet作为编码器，自定义解码器，并集成Snake模块。
    """
    def __init__(
        self,
        encoder_name='efficientnet_b3',
        pretrained=True,
        decoder_channels=(256, 128, 64, 32, 32),
        num_classes=1,
        num_points=128,
        iterations=3
    ):
        super().__init__()
        
        # --- 1. 创建编码器 (替换U-Net的脊梁) ---
        self.encoder = timm.create_model(
            encoder_name,
            features_only=True,
            pretrained=pretrained,
            out_indices=(0, 1, 2, 3, 4) # 获取所有5个阶段的特征
        )
        encoder_channels = [info['num_chs'] for info in self.encoder.feature_info]
        
        # --- 2. 创建解码器 ---
        self.decoder = UNetDecoder(
            encoder_channels=encoder_channels,
            decoder_channels=decoder_channels
        )
        
        # --- 3. 创建分割头 (用于生成粗略掩码) ---
        self.segmentation_head = nn.Conv2d(decoder_channels[-1], num_classes, kernel_size=1)
        
        # --- 4. 集成Snake模块 ---
        # Snake模块的输入特征维度，等于解码器最后一个块的输出通道数
        snake_feature_dim = decoder_channels[-1] 
        self.snake_conv = SnakeConv(state_dim=2, feature_dim=snake_feature_dim)
        self.num_points = num_points
        self.iterations = iterations

    def forward(self, x, scale_factor=10.0):
        """
        模型的核心前向传播逻辑。
        """
        # 1. 通过编码器提取特征
        # features是一个列表，包含了encoder在out_indices指定阶段的输出
        features = self.encoder(x)
        
        # 2. 通过解码器上采样，融合特征
        # decoder_outputs也是一个列表，包含了每个解码器块的输出
        decoder_outputs = self.decoder(features)
        
        # 3. 获取用于Snake模块的特征图和用于分割的特征图
        # 我们使用解码器最后一个块（最高分辨率）的输出作为两者的共同来源
        final_decoder_feature = decoder_outputs[-1]
        
        # 4. 生成粗略分割掩码
        logits = self.segmentation_head(final_decoder_feature)
        
        # 5. 将logits上采样到与输入图像相同的尺寸
        # 这是为了确保预测掩码和真实掩码的尺寸一致，以便计算损失
        input_size = x.shape[2:]
        upsampled_logits = F.interpolate(logits, size=input_size, mode='bilinear', align_corners=False)

        # 6. Snake模块迭代优化轮廓
        with torch.no_grad():
            # 从上采样后的掩码中提取轮廓
            coarse_mask = torch.sigmoid(upsampled_logits)
            binary_mask = (coarse_mask > 0.5).float()
            initial_contours = masks_to_contours(binary_mask, self.num_points)

        current_contours = initial_contours
        for _ in range(self.iterations):
            # 预测偏移量并更新轮廓
            # 注意：snake_conv 使用的是未上采样的 final_decoder_feature
            offsets = self.snake_conv(current_contours, final_decoder_feature)
            # --- 新增：限制偏移量范围 ---
            # 使用tanh将偏移量压缩到[-1, 1]，然后乘以一个缩放因子
            # 这可以防止坐标爆炸，是解决nan loss的关键
            offsets = torch.tanh(offsets) * scale_factor
            current_contours = current_contours + offsets
            # --- 修改：使用非原地(out-of-place)操作来裁剪坐标 ---
            # 这是为了解决 "modified by an inplace operation" 错误
            clamped_x = torch.clamp(current_contours[..., 0], min=0, max=x.shape[3] - 1)
            clamped_y = torch.clamp(current_contours[..., 1], min=0, max=x.shape[2] - 1)
            current_contours = torch.stack([clamped_x, clamped_y], dim=-1)

        # 返回上采样后的logits和最终的精细轮廓
        return upsampled_logits, current_contours

# =================================================================================
# 示例：如何使用这个模型
# =================================================================================
if __name__ == '__main__':
    # 检查timm库是否安装
    try:
        import timm
    except ImportError:
        print("请先安装timm库: pip install timm")
        exit()

    print("--- 模型测试 ---")
    # 1. 创建模型实例
    model = EfficientUNetSnake(encoder_name='efficientnet_b3', num_points=128)
    model.eval()
    print("EfficientUNetSnake 模型已成功创建。")

    # 2. 创建一个虚拟输入图像
    # EfficientNet-B3 默认输入尺寸是 (3, 300, 300)，但模型是全卷积的，可以接受不同尺寸
    dummy_input = torch.randn(2, 3, 256, 256) # (batch_size, channels, height, width)
    print(f"输入图像形状: {dummy_input.shape}")

    # 3. 执行前向传播
    with torch.no_grad():
        coarse_mask, final_contour = model(dummy_input)

    print("\n--- 模型输出 ---")
    print(f"粗略掩码 (Coarse Mask) 的形状: {coarse_mask.shape}")
    print(f"最终轮廓 (Final Contour) 的形状: {final_contour.shape}")
    print(f"轮廓点数量: {final_contour.shape[1]}")
    print("\n模型集成完毕，可以替换 train.py 中的 UNetSnake 模型进行训练。")
