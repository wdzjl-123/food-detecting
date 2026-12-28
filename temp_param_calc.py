import torch
import timm
import sys
import os

# Add the parent directory to sys.path to allow importing swin_fpn_aspp_ppm
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '.')))

from swin_fpn_aspp_ppm.model import SwinFPNASPPPPM

# Define a dummy config matching train.py defaults
config = {
    'num_classes': 104,
    'img_size': 512,
    'backbone': {
        'backbone_name': 'swin_large_patch4_window7_224',
        'pretrained': False, # Set to False to avoid downloading weights during parameter count
        'out_indices': (0, 1, 2, 3),
    },
    'sota': {
        'aspp_out_channels': 256,
        'ppm_out_channels': 512,
        'fusion_out_channels': 512,
    },
    'fpn_out_channels': 256,
}

model = SwinFPNASPPPPM(config)

print("\n--- Detailed Parameter Breakdown (Corrected) ---")

# Dictionary to store parameter counts for main components
param_counts = {
    "backbone": 0,
    "aspp_mid": 0,
    "ppm_deep": 0,
    "fusion": 0,
    "fpn": 0,
    "shared_head": 0,
    "seg_head": 0,
    "boundary_head": 0,
    "aux_head": 0,
}

# Iterate through named direct children of the model
for name, module in model.named_children():
    if name in param_counts: # Check if this is one of our top-level components
        param_counts[name] = sum(p.numel() for p in module.parameters() if p.requires_grad)
    # If there are other top-level modules not explicitly listed, they won't be counted here.
    # For this specific model, the listed components should cover all trainable parameters.

# Sum parameters for the entire model to verify
total_params_model = sum(p.numel() for p in model.parameters() if p.requires_grad)

# Print detailed counts
for component, count in param_counts.items():
    print(f"{component}: {count} ({count / 1e6:.2f}M)")

print(f"\nTotal parameters (sum of top-level components): {sum(param_counts.values())}")
print(f"Total parameters (from model.parameters()): {total_params_model}")
print(f"Total parameters (M): {total_params_model / 1e6:.2f}")

# Check if it exceeds 8M
if total_params_model > 8e6:
    print("The model has more than 8 million parameters.")
else:
    print("The model has 8 million parameters or less.")
