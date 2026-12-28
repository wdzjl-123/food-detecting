# /home/wdzjl/ultralytics/check_mask_labels.py
import os
from PIL import Image
import numpy as np
from tqdm import tqdm
import collections

# --- 配置：请确保这个路径是正确的验证集掩码路径 ---
MASK_DIR = "/home/wdzjl/ultralytics/datasets/FoodSeg103_prepared/validation/masks/"

def analyze_masks(mask_directory):
    """
    Analyzes all mask files in a directory to find unique pixel values.
    """
    if not os.path.isdir(mask_directory):
        print(f"Error: Directory not found at '{mask_directory}'")
        return

    print(f"Analyzing masks in: {mask_directory}")
    
    unique_values = collections.Counter()
    mask_files = [f for f in os.listdir(mask_directory) if f.endswith(('.png', '.jpg', '.jpeg', '.bmp', '.gif'))]

    if not mask_files:
        print("No mask files found.")
        return

    for filename in tqdm(mask_files, desc="Processing masks"):
        try:
            mask_path = os.path.join(mask_directory, filename)
            with Image.open(mask_path) as mask_pil:
                # 确保以灰度模式读取
                mask_np = np.array(mask_pil.convert('L'))
                # 统计当前文件的唯一值
                unique_in_file = np.unique(mask_np)
                unique_values.update(unique_in_file)
        except Exception as e:
            print(f"Could not process file {filename}: {e}")

    print("\n--- Analysis Complete ---")
    if not unique_values:
        print("No unique pixel values found across all masks.")
    else:
        print("Found the following unique pixel values across all masks:")
        # 排序后打印
        sorted_values = sorted(unique_values.keys())
        print(sorted_values)
        print(f"\nThis suggests there are {len(sorted_values)} classes (including background).")
        print("Please use this number for 'num_classes' in your model and training script.")

if __name__ == "__main__":
    analyze_masks(MASK_DIR)
