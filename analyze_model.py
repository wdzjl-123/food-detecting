import torch
from snake_food_segmentation.models.efficient_unet_snake import EfficientUNetSnake

def count_parameters(model, part_name=""):
    """计算模型或模块的可训练参数数量"""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

try:
    # 实例化模型
    model = EfficientUNetSnake(encoder_name='efficientnet_b3')

    # 分别计算各主要部分的参数量
    encoder_params = count_parameters(model.encoder, "Encoder")
    decoder_params = count_parameters(model.decoder, "Decoder")
    seg_head_params = count_parameters(model.segmentation_head, "Segmentation Head")
    snake_conv_params = count_parameters(model.snake_conv, "Snake Head")
    total_params = count_parameters(model, "Total")

    print("--- EfficientUNetSnake 模型参数量分析 (基于 efficientnet-b3) ---")
    print(f"  - 编码器 (Encoder):      {encoder_params / 1e6:.2f} M")
    print(f"  - 解码器 (Decoder):      {decoder_params / 1e6:.2f} M")
    print(f"  - 分割头 (Seg Head):     {seg_head_params / 1e3:.2f} K")
    print(f"  - 蛇形头 (Snake Head):   {snake_conv_params / 1e3:.2f} K")
    print("----------------------------------------------------")
    print(f"  - ��参数量 (Total):      {total_params / 1e6:.2f} M")

except ImportError as e:
    print(f"出现导入错误: {e}")
    print("请确保timm库已安装 (pip install timm) 并且脚本在正确的目录下运行。")
except Exception as e:
    print(f"发生错误: {e}")

