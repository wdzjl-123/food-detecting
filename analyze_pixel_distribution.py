import numpy as np
from PIL import Image
import os
from tqdm import tqdm
from collections import Counter

mask_dir = '/home/ps/深度学习/ultralytics/datasets/FoodSeg103_prepared/train/masks/'
pixel_counts = Counter()

mask_files = os.listdir(mask_dir)
print(f"Found {len(mask_files)} masks to analyze for class distribution. This may take a while...")

for mask_file in tqdm(mask_files, desc="Analyzing pixel counts"):
    try:
        mask_path = os.path.join(mask_dir, mask_file)
        mask_pil = Image.open(mask_path)
        mask_np = np.array(mask_pil)
        
        # 获取当前掩码中每个值的计数
        unique, counts = np.unique(mask_np, return_counts=True)
        
        # 更新全局计数器
        pixel_counts.update(dict(zip(unique, counts)))
        
    except Exception as e:
        print(f"Could not process {mask_file}: {e}")

print("\n--- Full Dataset Pixel Distribution Analysis ---")
total_pixels = sum(pixel_counts.values())
print(f"Total pixels analyzed: {total_pixels}")

print("\nPixel counts per class (sorted by class ID):")
for class_id in sorted(pixel_counts.keys()):
    count = pixel_counts[class_id]
    percentage = (count / total_pixels) * 100
    print(f"  - Class {class_id}: {count} pixels ({percentage:.6f}%)")

print("\nTop 5 most frequent classes:")
for class_id, count in pixel_counts.most_common(5):
    percentage = (count / total_pixels) * 100
    print(f"  - Class {class_id}: {count} pixels ({percentage:.6f}%)")
