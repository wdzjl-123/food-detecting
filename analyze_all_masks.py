import numpy as np
from PIL import Image
import os
from tqdm import tqdm

mask_dir = '/home/ps/深度学习/ultralytics/datasets/FoodSeg103_prepared/train/masks/'
all_unique_values = set()

mask_files = os.listdir(mask_dir)
print(f"Found {len(mask_files)} masks to analyze. This may take a while...")

for mask_file in tqdm(mask_files, desc="Analyzing masks"):
    try:
        mask_path = os.path.join(mask_dir, mask_file)
        mask_pil = Image.open(mask_path)
        mask_np = np.array(mask_pil)
        
        unique_values_in_mask = np.unique(mask_np)
        all_unique_values.update(unique_values_in_mask)
    except Exception as e:
        print(f"Could not process {mask_file}: {e}")

sorted_unique_values = sorted(list(all_unique_values))

print("\n--- Full Dataset Mask Analysis ---")
print(f"Total number of unique pixel values found: {len(sorted_unique_values)}")
print("All unique pixel values:")
print(sorted_unique_values)

# 建议的映射关系
value_to_id_mapping = {value: i for i, value in enumerate(sorted_unique_values)}
print("\nSuggested mapping to new IDs:")
print(value_to_id_mapping)
