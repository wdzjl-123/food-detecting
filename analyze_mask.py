
import numpy as np
from PIL import Image
import os

mask_path = '/home/ps/深度学习/ultralytics/datasets/FoodSeg103_prepared/train/masks/train_00000.png'

if not os.path.exists(mask_path):
    print(f"Mask file not found at: {mask_path}")
else:
    try:
        mask_pil = Image.open(mask_path)
        mask_np = np.array(mask_pil)
        
        unique_values = np.unique(mask_np)
        
        print(f"--- Mask Analysis for: {os.path.basename(mask_path)} ---")
        print(f"Mask shape: {mask_np.shape}")
        print(f"Data type: {mask_np.dtype}")
        print(f"Min pixel value: {mask_np.min()}")
        print(f"Max pixel value: {mask_np.max()}")
        print(f"Number of unique values: {len(unique_values)}")
        print(f"Unique values found: {unique_values}")

    except Exception as e:
        print(f"An error occurred: {e}")
