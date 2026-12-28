import torch
from .model import SwinTrueBiFPN

def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

if __name__ == '__main__':
    # Use the same config as in train.py to ensure correct model instantiation
    config = {
        'num_classes': 104,
        'bifpn_repeats': 3,
        'img_size': 512,
        'backbone': {
            'backbone_name': 'swin_large_patch4_window7_224',
            'pretrained': False, # No need to download weights for counting
            'out_indices': (0, 1, 2, 3),
        },
    }

    # Instantiate the model
    print("Initializing SwinTrueBiFPN to count parameters...")
    model = SwinTrueBiFPN(config)
    
    total_params = count_parameters(model)
    
    print("--- Parameter Count Analysis ---")
    print(f"Model: SwinTrueBiFPN")
    print(f"Total Trainable Parameters: {total_params / 1e6:.2f}M")
