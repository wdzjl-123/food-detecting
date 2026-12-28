# predict.py
import os

# 确保可以从父目录导入
import sys
import time

import albumentations as A
import cv2
import numpy as np
import torch
from albumentations.pytorch import ToTensorV2
from PIL import Image
from torch.utils.data import DataLoader  # Add DataLoader
from tqdm import tqdm  # Add tqdm for progress bar

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from snake_food_segmentation.dataset import FoodDataset  # Import FoodDataset
from snake_food_segmentation.models.snake_model import UNetSnake

# --- 配置 ---
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
MODEL_PATH = "unet_snake_food_seg_best.pth"
TEST_IMG_DIR = "/home/wdzjl/ultralytics/datasets/FoodSeg103_prepared/test/images/"
TEST_MASK_DIR = "/home/wdzjl/ultralytics/datasets/FoodSeg103_prepared/test/masks/"
OUTPUT_DIR = "runs/snake_predict/"
NUM_POINTS = 128
BATCH_SIZE = 4  # Use batch size for evaluation

# --- 数据转换 ---
val_transform = A.Compose(
    [
        A.Resize(height=256, width=256),
        ToTensorV2(),
    ]
)


# --- 评估指标函数 ---
def iou_score(pred, target, smooth=1e-6):
    pred = (pred > 0.5).float().contiguous().view(-1)  # Ensure binary
    target = (target > 0.5).float().contiguous().view(-1)  # Ensure binary
    intersection = (pred * target).sum()
    total = (pred + target).sum()
    union = total - intersection
    iou = (intersection + smooth) / (union + smooth)
    return iou


def dice_score(pred, target, smooth=1e-6):
    pred = (pred > 0.5).float().contiguous().view(-1)  # Ensure binary
    target = (target > 0.5).float().contiguous().view(-1)  # Ensure binary
    intersection = (pred * target).sum()
    dice = (2.0 * intersection + smooth) / (pred.sum() + target.sum() + smooth)
    return dice


def evaluate_model_on_test_set():
    # --- 加载模型 ---
    print(f"Loading model from {MODEL_PATH}")
    model = UNetSnake(num_points=NUM_POINTS).to(DEVICE)
    try:
        model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
    except FileNotFoundError:
        print(f"Error: Model file not found at '{MODEL_PATH}'.")
        return
    model.eval()

    # --- 准备测试数据加载器 ---
    test_ds = FoodDataset(TEST_IMG_DIR, TEST_MASK_DIR, transform=val_transform)
    test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False)

    if not test_loader:
        print(f"Error: No images found in '{TEST_IMG_DIR}'.")
        return

    total_iou = 0.0
    total_dice = 0.0
    num_samples = 0

    print("Evaluating on test set...")
    loop = tqdm(test_loader, leave=True, desc="Evaluating")

    with torch.no_grad():
        for batch_idx, (images, gt_masks) in enumerate(loop):
            images = images.to(DEVICE)
            gt_masks = gt_masks.unsqueeze(1).to(DEVICE)

            coarse_mask_pred, _ = model(images)

            # 将预测的粗略掩码转换为二值掩码
            binary_mask_pred = (coarse_mask_pred > 0.5).float()

            # --- 可选：保存预测结果图片 ---
            # 每隔一定批次保存一张图片，或者随机保存几张
            if batch_idx % 50 == 0:  # 每50个批次保存一张图片
                # 获取原始图片和掩码（需要从数据集中重新加载或在DataLoader中保留）
                # 为了简化，这里直接使用当前批次的第一个图片进行可视化
                # 注意：如果batch_size > 1，这里只可视化第一个样本
                img_tensor = images[0].cpu()
                gt_mask_tensor = gt_masks[0].cpu()
                pred_mask_tensor = binary_mask_pred[0].cpu()

                # 将张量转换回numpy数组
                img_np = (img_tensor.permute(1, 2, 0).numpy() * 255).astype(
                    np.uint8
                )  # 假设Normalize是0-1，这里反归一化
                gt_mask_np = (gt_mask_tensor.squeeze().numpy() * 255).astype(np.uint8)
                pred_mask_np = (pred_mask_tensor.squeeze().numpy() * 255).astype(np.uint8)

                # 将单通道掩码转换为3通道，以便与RGB图像叠加
                cv2.cvtColor(gt_mask_np, cv2.COLOR_GRAY2BGR)
                cv2.cvtColor(pred_mask_np, cv2.COLOR_GRAY2BGR)

                # 创建一个带时间戳的唯一子目录用于保存本次预测结果
                timestamp = time.strftime("%Y%m%d_%H%M%S")
                session_output_dir = os.path.join(OUTPUT_DIR, timestamp)
                os.makedirs(session_output_dir, exist_ok=True)

                # 叠加掩码到原始图像上
                # 绿色为真实标签，红色为预测
                output_image = img_np.copy()
                output_image[gt_mask_np > 0] = output_image[gt_mask_np > 0] * 0.5 + np.array([0, 255, 0]) * 0.5  # 绿色
                output_image[pred_mask_np > 0] = (
                    output_image[pred_mask_np > 0] * 0.5 + np.array([255, 0, 0]) * 0.5
                )  # 红色

                # 保存结果
                output_filename = f"pred_sample_batch_{batch_idx}.jpg"
                output_path = os.path.join(session_output_dir, output_filename)
                Image.fromarray(output_image).save(output_path)
                print(f"Saved sample prediction to: {output_path}")

            # 计算每个样本的IoU和Dice
            for i in range(images.shape[0]):
                # Debugging prints
                print(f"\n--- Sample {batch_idx * BATCH_SIZE + i} ---")
                print(
                    f"Pred Mask Min: {binary_mask_pred[i].min().item()}, Max: {binary_mask_pred[i].max().item()}, Unique: {torch.unique(binary_mask_pred[i])}, Sum: {binary_mask_pred[i].sum().item()}"
                )
                print(
                    f"GT Mask Min: {gt_masks[i].min().item()}, Max: {gt_masks[i].max().item()}, Unique: {torch.unique(gt_masks[i])}, Sum: {gt_masks[i].sum().item()}"
                )

                iou = iou_score(binary_mask_pred[i], gt_masks[i])
                dice = dice_score(binary_mask_pred[i], gt_masks[i])
                total_iou += iou.item()
                total_dice += dice.item()
                num_samples += 1

            loop.set_postfix(avg_iou=total_iou / num_samples, avg_dice=total_dice / num_samples)

    avg_iou = total_iou / num_samples
    avg_dice = total_dice / num_samples

    print("\n--- Evaluation Finished ---")
    print(f"Average IoU on Test Set: {avg_iou:.4f}")
    print(f"Average Dice Score on Test Set: {avg_dice:.4f}")


if __name__ == "__main__":
    evaluate_model_on_test_set()
