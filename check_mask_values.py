
import os
import numpy as np
from PIL import Image

TRAIN_MASK_DIR = "/home/ps/深度学习/ultralytics/datasets/FoodSeg103_prepared/train/masks/"
VAL_MASK_DIR = "/home/ps/深度学习/ultralytics/datasets/FoodSeg103_prepared/validation/masks/"

def check_mask_values(mask_dir):
    all_pixel_values = set()
    print(f"Checking masks in: {mask_dir}")
    for i, filename in enumerate(os.listdir(mask_dir)):
        if filename.endswith(".png"):
            mask_path = os.path.join(mask_dir, filename)
            try:
                mask = np.array(Image.open(mask_path).convert("L"))
                unique_values = np.unique(mask)
                for val in unique_values:
                    all_pixel_values.add(val)
                if i % 100 == 0: # Print progress
                    print(f"  Processed {i+1} masks. Unique values found so far: {sorted(list(all_pixel_values))}")
            except Exception as e:
                print(f"Error processing {mask_path}: {e}")
    return sorted(list(all_pixel_values))

if __name__ == "__main__":
    print("--- Checking Training Masks ---")
    train_mask_values = check_mask_values(TRAIN_MASK_DIR)
    print(f"Unique pixel values in training masks: {train_mask_values}")
    print(f"Max pixel value in training masks: {max(train_mask_values) if train_mask_values else 'N/A'}")

    print("\n--- Checking Validation Masks ---")
    val_mask_values = check_mask_values(VAL_MASK_DIR)
    print(f"Unique pixel values in validation masks: {val_mask_values}")
    print(f"Max pixel value in validation masks: {max(val_mask_values) if val_mask_values else 'N/A'}")
