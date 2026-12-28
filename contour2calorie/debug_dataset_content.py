# contour2calorie/debug_dataset_content.py
import os
import cv2
import numpy as np
from PIL import Image
from tqdm import tqdm
import torch

# 将项目根目录添加到Python路径中
import sys
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

# 从训练脚本中导入 masks_to_contours 函数
from contour2calorie.train_efficient_unet import masks_to_contours

# --- 配置 ---
DATA_DIR = "/home/wdzjl/ultralytics/datasets/FoodSeg103_prepared/" 
SETS_TO_CHECK = {
    "Training Set": {
        "images": os.path.join(DATA_DIR, "train/images/"),
        "masks": os.path.join(DATA_DIR, "train/masks/")
    },
    "Validation Set": {
        "images": os.path.join(DATA_DIR, "validation/images/"),
        "masks": os.path.join(DATA_DIR, "validation/masks/")
    }
}
NUM_POINTS = 128 # 与训练脚本保持一致

def debug_content(mask_dir, set_name):
    """
    检查掩码文件的内容，寻找可能导致训练不稳定的问题。
    """
    print(f"\n--- Debugging Content of {set_name} ---")
    
    if not os.path.isdir(mask_dir):
        print(f"❌ Error: Mask directory not found: {mask_dir}")
        return []

    mask_files = [f for f in os.listdir(mask_dir) if f.endswith('.png')]
    problematic_files = []
    
    print(f"Checking {len(mask_files)} mask files...")
    for filename in tqdm(mask_files, desc=f"Analyzing {set_name} masks"):
        mask_path = os.path.join(mask_dir, filename)
        
        try:
            # 1. 检查是否为空掩码
            mask_np = np.array(Image.open(mask_path).convert("L"))
            if np.sum(mask_np) == 0:
                problematic_files.append({
                    "file": filename,
                    "reason": "Mask is completely black (empty)."
                })
                continue # 已发现问题，跳到下一个文件

            # 2. 模拟轮廓提取过程
            # 将numpy数组转换为torch张量，并模拟训练时的数据格式
            mask_tensor = torch.from_numpy(mask_np).float().unsqueeze(0).unsqueeze(0)
            mask_tensor[mask_tensor > 0] = 1.0
            
            # 运行轮廓提取函数
            contours = masks_to_contours(mask_tensor, NUM_POINTS)
            
            # 检查轮廓是否有效（例如，所有点都相同）
            if torch.all(contours == contours[0, 0, :]):
                 problematic_files.append({
                    "file": filename,
                    "reason": "Extracted contour is degenerate (all points are the same)."
                })

        except Exception as e:
            problematic_files.append({
                "file": filename,
                "reason": f"An unexpected error occurred: {e}"
            })
            
    return problematic_files

def main():
    print("=============================================")
    print("    Dataset Content Debug Tool")
    print("=============================================")
    
    all_problems = {}
    total_problems = 0

    for set_name, paths in SETS_TO_CHECK.items():
        problems = debug_content(paths["masks"], set_name)
        if problems:
            all_problems[set_name] = problems
            total_problems += len(problems)
            
    print("\n--- Final Summary ---")
    if total_problems == 0:
        print("✅ No content issues (empty masks, degenerate contours) were found.")
    else:
        print(f"‼️ Found {total_problems} potential problem(s) in your dataset:")
        for set_name, problems in all_problems.items():
            print(f"\nIn {set_name}:")
            for problem in problems[:10]: # 只显示前10个例子
                print(f"  - File: {problem['file']}, Reason: {problem['reason']}")
            if len(problems) > 10:
                print(f"  - ... and {len(problems) - 10} more.")
        print("\nRecommendation: Consider removing these files from your dataset or correcting them.")

if __name__ == '__main__':
    main()
