import os
import sys

import cv2
import numpy as np
import torch

# 创建一个目录来保存分析结果
output_dir = "problem_batch_analysis"
os.makedirs(output_dir, exist_ok=True)

print("--- Analyzing Problematic Batch ---")
print(f"Output will be saved to: {output_dir}/")

# 加载上次训练失败时保存的数据
try:
    data = torch.load("problem_batch_and_preds.pt")
    images = data["images"]
    gt_masks = data["gt_masks"]
    logits_pred = data["logits_pred"]
    final_contour_pred = data["final_contour_pred"]
    gt_contours = data["gt_contours"]

    # 将模型预测的logits转换为二进制掩码
    pred_masks = (torch.sigmoid(logits_pred) > 0.5).float()

except FileNotFoundError:
    print("Error: problem_batch_and_preds.pt not found.")
    print("Please run the training script first to generate the file.")
    sys.exit()
except KeyError as e:
    print(f"Error: The saved file is missing a key: {e}")
    print("Please ensure the file was saved correctly during the last run.")
    sys.exit()


# 反归一化图像以便查看
def denormalize(tensor, mean=None, std=None):
    if std is None:
        std = [0.229, 0.224, 0.225]
    if mean is None:
        mean = [0.485, 0.456, 0.406]
    mean = torch.tensor(mean).view(3, 1, 1)
    std = torch.tensor(std).view(3, 1, 1)
    tensor = tensor * std + mean
    tensor = torch.clamp(tensor, 0, 1)
    return tensor


# 绘制轮廓到图像上
def draw_contour_on_image(image_np, contour_np, color=(0, 255, 0)):  # Green for GT
    # 将轮廓点转换为整数坐标
    points = contour_np.astype(np.int32)
    # 在图像上绘制轮廓线
    cv2.polylines(image_np, [points], isClosed=True, color=color, thickness=2)
    return image_np


# 遍历批次中的每一项
for i in range(images.shape[0]):
    print(f"Processing item {i} in the batch...")

    # --- 1. 保存输入图像 ---
    img_tensor = denormalize(images[i])
    img_np = img_tensor.permute(1, 2, 0).cpu().numpy() * 255
    img_np = cv2.cvtColor(img_np, cv2.COLOR_RGB2BGR)
    img_path = os.path.join(output_dir, f"batch_{i}_input_image.png")
    cv2.imwrite(img_path, img_np)

    # --- 2. 保存真实的掩码 ---
    gt_mask_np = gt_masks[i].squeeze().cpu().numpy() * 255
    gt_mask_path = os.path.join(output_dir, f"batch_{i}_ground_truth_mask.png")
    cv2.imwrite(gt_mask_path, gt_mask_np)

    # --- 3. 保存模型预测的掩码 ---
    pred_mask_np = pred_masks[i].squeeze().cpu().numpy() * 255
    pred_mask_path = os.path.join(output_dir, f"batch_{i}_predicted_mask.png")
    cv2.imwrite(pred_mask_path, pred_mask_np)

    # --- 4. 将真实轮廓和预测轮廓绘制在输入图像上 ---
    img_with_contours = img_np.copy()

    # 绘制真实轮廓 (绿色)
    gt_contour_np = gt_contours[i].cpu().numpy()
    img_with_contours = draw_contour_on_image(img_with_contours, gt_contour_np, color=(0, 255, 0))

    # 绘制预测轮廓 (红色)
    pred_contour_np = final_contour_pred[i].detach().cpu().numpy()
    img_with_contours = draw_contour_on_image(img_with_contours, pred_contour_np, color=(0, 0, 255))

    contours_path = os.path.join(output_dir, f"batch_{i}_contours_on_image.png")
    cv2.imwrite(contours_path, img_with_contours)

print("\n--- Analysis Complete ---")
print(f"Check the '{output_dir}' directory for the saved images.")
print("Look for any anomalies in the images, masks, or contours.")
print("Pay attention to the red (predicted) contour - is it exploding to a huge size or a weird shape?")
