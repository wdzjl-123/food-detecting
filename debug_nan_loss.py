

import torch
import numpy as np
import cv2
import os

# 将项目根目录添加到Python路径中，以解决模块导入问题
import sys
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '.'))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from contour2calorie.train_efficient_unet import masks_to_contours, chamfer_distance

# Load the problematic batch
try:
    problem_data = torch.load('problem_batch_and_preds.pt')
    images = problem_data['images']
    gt_masks = problem_data['gt_masks']
    print(f"Loaded problematic batch. Images shape: {images.shape}, Masks shape: {gt_masks.shape}")
except FileNotFoundError:
    print("Error: problem_batch.pt not found. Please ensure it was saved during the last run.")
    exit()

NUM_POINTS = 128

# Analyze masks and contours
print("\n--- Analyzing Masks and Contours ---")
for i in range(gt_masks.shape[0]):
    mask = gt_masks[i]
    print(f"Mask {i} unique values: {torch.unique(mask)}")
    print(f"Mask {i} sum: {mask.sum()}")
    
    # Check if mask is empty
    if mask.sum() == 0:
        print(f"Warning: Mask {i} is completely empty (all zeros).")
    
    # Generate contours
    try:
        contour = masks_to_contours(mask.unsqueeze(0), NUM_POINTS)
        print(f"Mask {i} contour shape: {contour.shape}")
        # Check for NaN or Inf in contours
        if torch.isnan(contour).any() or torch.isinf(contour).any():
            print(f"‼️ Warning: NaN or Inf detected in contour {i}.")
        
        # Visualize mask and contour (optional, requires matplotlib/cv2)
        # For simplicity, we'll just print some stats.
        # If you want to visualize, you'd need to save images or use a display library.
        
    except Exception as e:
        print(f"Error generating contour for mask {i}: {e}")

# Test chamfer distance with some dummy data or problematic contours if found
print("\n--- Testing Chamfer Distance ---")
# Example: two identical points, distance should be 0
p1_test = torch.tensor([[[0., 0.], [1., 1.]]], dtype=torch.float32)
p2_test = torch.tensor([[[0., 0.], [1., 1.]]], dtype=torch.float32)
dist_test = chamfer_distance(p1_test, p2_test)
print(f"Chamfer distance for identical points: {dist_test.item()}")

# Example: one empty contour, one normal contour
# This scenario is handled by masks_to_contours returning zeros, let's test that
empty_contour = torch.zeros((1, NUM_POINTS, 2), dtype=torch.float32)
normal_contour = torch.rand((1, NUM_POINTS, 2), dtype=torch.float32) * 100
dist_empty_normal = chamfer_distance(empty_contour, normal_contour)
print(f"Chamfer distance for empty and normal contour: {dist_empty_normal.item()}")

# Example: two empty contours
dist_empty_empty = chamfer_distance(empty_contour, empty_contour)
print(f"Chamfer distance for two empty contours: {dist_empty_empty.item()}")

print("\n--- Debugging Complete ---")
print("Review the output above for any masks that are empty, or contours that contain NaN/Inf values.")
print("Also check the behavior of chamfer_distance with problematic inputs.")

