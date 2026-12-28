import torch
import torch.nn as nn
import os
import yaml
from swin_fpn_aspp_ppm.model import SwinFPNASPPPPM # 确保路径正确

def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

if __name__ == '__main__':
    # 假设你的data.yaml在项目根目录
    with open('data.yaml', 'r') as f:
        data_config = yaml.safe_load(f)

    # 复制train_finetune.py中的模型配置
    model_config = {
        'num_classes': 104,
        'img_size': 512,
        'backbone': {
            'backbone_name': 'swin_large_patch4_window7_224',
            'pretrained': True, # 这里设置为True，但实际计算参数量时不会加载权重
            'out_indices': (0, 1, 2, 3),
        },
        'sota': {
            'aspp_out_channels': 256,
            'ppm_out_channels': 512,
            'fusion_out_channels': 512,
        },
        'fpn_out_channels': 256,
    }

    # --- 1. 计算所有参数都可训练时的参数量 ---
    print("--- 计算所有参数都可训练时的参数量 ---")
    model_full = SwinFPNASPPPPM(model_config)
    # 确保所有参数都是可训练的（默认情况）
    for param in model_full.parameters():
        param.requires_grad = True
    total_trainable_params = count_parameters(model_full)
    print(f"总可训练参数量: {total_trainable_params / 1e6:.2f} M") # 转换为百万

    # --- 2. 计算冻结骨干网络后的可训练参数量 ---
    print("\n--- 计算冻结骨干网络后的可训练参数量 ---")
    model_frozen = SwinFPNASPPPPM(model_config)
    # 冻结骨干网络参数
    for param in model_frozen.backbone.parameters():
        param.requires_grad = False
    
    # 确保其他部分是可训练的（默认情况）
    # 实际上，filter(lambda p: p.requires_grad, model_frozen.parameters()) 会自动处理
    
    frozen_trainable_params = count_parameters(model_frozen)
    print(f"冻结骨干网络后可训练参数量: {frozen_trainable_params / 1e6:.2f} M") # 转换为百万

    # 验证冻结是否生效
    print("\n--- 验证冻结是否生效 ---")
    for name, param in model_frozen.named_parameters():
        if "backbone" in name:
            print(f"参数 {name} (骨干网络): requires_grad={param.requires_grad}")
        else:
            print(f"参数 {name} (非骨干网络): requires_grad={param.requires_grad}")
            
