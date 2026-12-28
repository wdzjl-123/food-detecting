import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import transforms
from PIL import Image
import matplotlib.pyplot as plt
import numpy as np
import os
import sys

# Add parent directory to path to import model and dataset modules
sys.path.append('/home/ps/深度学习/ultralytics/swin_bifpn_aspp_lovasz')
from model import SwinBiFPNASPP, build_backbone, PPM, ASPP, AttentionFusion, AuxiliaryHead # Import all necessary components
from dataset import get_val_transforms

# --- Constants ---
MODEL_PATH = "/home/ps/深度学习/ultralytics/swin_fpn_aspp_lovasz_best.pth"
INPUT_IMAGE_PATH = "/home/ps/深度学习/ultralytics/swin_fpn_aspp_lovasz/prediction_outputs/pred_test_00000.jpg"
OUTPUT_DIR = "/home/ps/深度学习/ultralytics/feature_maps"
IMG_SIZE = 512
NUM_CLASSES = 104 # From model.py

# --- Model Configuration (minimal config to instantiate the model) ---
# This config should match how the model was originally instantiated and trained
model_config = {
    'backbone': {
        'backbone_name': 'swin_large_patch4_window7_224',
        'pretrained': True,
        'img_size': IMG_SIZE,
        'out_indices': (0, 1, 2, 3)
    },
    'sota': {
        'aspp_out_channels': 256,
        'ppm_out_channels': 512,
        'fusion_out_channels': 512
    },
    'fpn_out_channels': 256,
    'num_classes': NUM_CLASSES,
    'img_size': IMG_SIZE
}

# --- Setup ---
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Create output directory
os.makedirs(OUTPUT_DIR, exist_ok=True)

# --- Model Loading ---
model = SwinBiFPNASPP(model_config).to(device)
model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
model.eval()

# --- Image Preprocessing ---
image = np.array(Image.open(INPUT_IMAGE_PATH).convert("RGB"))
transform = get_val_transforms(IMG_SIZE)
input_tensor = transform(image=image)['image'].unsqueeze(0).to(device)

# --- Feature Extraction with Hooks ---
feature_maps = {}

def get_activation(name):
    def hook(model, input, output):
        feature_maps[name] = output.detach()
    return hook

# Register hooks for interesting layers
hooks = [
    model.backbone.layers_0.blocks[0].register_forward_hook(get_activation('backbone_layer0_block0')),
    model.backbone.layers_2.blocks[0].register_forward_hook(get_activation('backbone_layer2_block0')),
    model.backbone.layers_3.blocks[0].register_forward_hook(get_activation('backbone_layer3_block0')),
    model.aspp_mid.project.register_forward_hook(get_activation('aspp_mid_project')),
    model.ppm_deep.conv_last.register_forward_hook(get_activation('ppm_deep_conv_last')),
    model.fusion.register_forward_hook(get_activation('fusion')),
    model.fpn.inner_blocks[0].register_forward_hook(get_activation('fpn_inner_block0')),
    model.shared_head.register_forward_hook(get_activation('shared_head')),
]

# Perform a forward pass
with torch.no_grad():
    _ = model(input_tensor)

# Remove hooks
for h in hooks:
    h.remove()

# --- Visualization and Saving ---
print(f"Generating feature maps in {OUTPUT_DIR}...")
for name, features in feature_maps.items():
    # Handle potential list of tensors from FPN or other multi-output layers
    if isinstance(features, (list, tuple)):
        # For FPN, features might be a list of tensors from different levels
        # We'll just take the first one for simplicity or concatenate/process as needed
        print(f"Warning: Layer {name} returned a list/tuple of features. Visualizing the first element.")
        features = features[0]

    # Ensure features are 4D (N, C, H, W)
    if features.ndim == 5: # Handle cases like video or 3D data if applicable
        features = features.squeeze(0) # Remove batch dim if it's 1
    if features.ndim == 3: # Handle cases where batch dim was already squeezed
        features = features.unsqueeze(0) # Add batch dim back for consistency
    
    # Squeeze batch dimension if it's 1
    if features.shape[0] == 1:
        features = features.squeeze(0)

    # Move to CPU and convert to numpy
    features_np = features.cpu().numpy()

    # Select a subset of channels to visualize if there are too many
    num_channels_to_visualize = min(features_np.shape[0], 16) # Visualize up to 16 channels
    selected_channels = features_np[:num_channels_to_visualize]

    # Create a grid for visualization
    fig, axes = plt.subplots(1, num_channels_to_visualize, figsize=(2 * num_channels_to_visualize, 2))
    if num_channels_to_visualize == 1:
        axes = [axes] # Make it iterable if only one subplot

    for i, channel_data in enumerate(selected_channels):
        ax = axes[i]
        # Normalize channel data for visualization (min-max scaling)
        channel_data = (channel_data - channel_data.min()) / (channel_data.max() - channel_data.min() + 1e-8)
        ax.imshow(channel_data, cmap='viridis')
        ax.set_title(f'Channel {i}')
        ax.axis('off')
    
    plt.suptitle(f'Feature Maps for {name}', fontsize=16)
    plt.tight_layout(rect=[0, 0.03, 1, 0.95]) # Adjust layout to prevent title overlap
    plt.savefig(os.path.join(OUTPUT_DIR, f'{name}_feature_maps.png'))
    plt.close(fig)

print("Feature map visualization complete.")