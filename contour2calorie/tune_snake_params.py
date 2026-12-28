# contour2calorie/tune_snake_params.py
import os
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import albumentations as A
from albumentations.pytorch import ToTensorV2
from tqdm import tqdm
from PIL import Image
import numpy as np
import cv2
import time
import argparse
from scipy.spatial.distance import directed_hausdorff

# 将项目根目录添加到Python路径中
import sys
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

# 从本项目的模块中导入
from snake_food_segmentation.models.efficient_unet_snake import EfficientUNetSnake

# =================================================================================
# 1. 数据集和损失函数 (从其他文件复用)
# =================================================================================
class FoodSegDataset(Dataset):
    def __init__(self, images_dir, masks_dir, transform=None):
        self.images_dir = images_dir
        self.masks_dir = masks_dir
        self.transform = transform
        self.ids = [os.path.splitext(file)[0] for file in os.listdir(images_dir)]

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, i):
        idx = self.ids[i]
        img_file = os.path.join(self.images_dir, idx + '.jpg')
        mask_file = os.path.join(self.masks_dir, idx + '.png')

        img_pil = Image.open(img_file).convert("RGB")
        mask_pil = Image.open(mask_file).convert("L")

        if img_pil.size != mask_pil.size:
            mask_pil = mask_pil.resize(img_pil.size, Image.NEAREST)

        image = np.array(img_pil)
        mask = np.array(mask_pil)
        mask[mask > 0] = 1.0

        if self.transform:
            augmented = self.transform(image=image, mask=mask)
            image = augmented['image']
            mask = augmented['mask']

        return image, mask.float().unsqueeze(0)

class DiceLoss(nn.Module):
    def __init__(self, smooth=1.0, epsilon=1e-7):
        super().__init__()
        self.smooth = smooth
        self.epsilon = epsilon

    def forward(self, pred_logits, target):
        pred = torch.sigmoid(pred_logits)
        pred = pred.contiguous().view(-1)
        target = target.contiguous().view(-1)
        intersection = (pred * target).sum()
        return 1 - (2. * intersection + self.smooth) / (pred.sum() + target.sum() + self.smooth + self.epsilon)

class HybridLoss(nn.Module):
    def __init__(self, seg_weight=1.0):
        super().__init__()
        self.seg_weight = seg_weight
        self.bce_loss = nn.BCEWithLogitsLoss()
        self.dice_loss = DiceLoss()

    def forward(self, logits_pred, gt_mask):
        loss_bce = self.bce_loss(logits_pred, gt_mask)
        loss_dice = self.dice_loss(logits_pred, gt_mask)
        loss_seg = (0.8 * loss_bce) + (0.2 * loss_dice)
        return self.seg_weight * loss_seg
        
# =================================================================================
# 2. 工具与指标计算函数 (从其他文件复用)
# =================================================================================
from contour2calorie.train_efficient_unet import calculate_metrics, masks_to_contours, contours_to_masks, masks_to_bboxes_masks, calculate_hausdorff_distance

# =================================================================================
# 3. 训练和验证循环 (修改以接受scale_factor)
# =================================================================================
def train_one_epoch(loader, model, optimizer, loss_fn, device, scale_factor):
    model.train()
    loop = tqdm(loader, leave=True, desc="Training")
    total_loss = 0.0
    
    for images, gt_masks in loop:
        images, gt_masks = images.to(device), gt_masks.to(device)
        
        logits_pred, _ = model(images, scale_factor=scale_factor)
        loss = loss_fn(logits_pred, gt_masks)
        
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item()
        loop.set_postfix(loss=loss.item())
        
    return total_loss / len(loader)

def validate_one_epoch(loader, model, loss_fn, device, scale_factor, num_points):
    model.eval()
    loop = tqdm(loader, leave=False, desc="Validating")
    total_loss = 0.0
    
    all_metrics = {
        'bbox_baseline_iou': [], 'bbox_baseline_dice': [], 'bbox_baseline_precision': [], 'bbox_baseline_recall': [],
        'unet_iou': [], 'unet_dice': [], 'unet_precision': [], 'unet_recall': [],
        'refined_iou': [], 'refined_dice': [], 'refined_precision': [], 'refined_recall': [],
        'refined_hd': []
    }
    
    with torch.no_grad():
        for images, gt_masks in loop:
            images, gt_masks = images.to(device), gt_masks.to(device)
            
            logits_pred, final_contour_pred = model(images, scale_factor=scale_factor)
            loss = loss_fn(logits_pred, gt_masks)
            total_loss += loss.item()
            
            bbox_baseline_masks = masks_to_bboxes_masks(gt_masks, (gt_masks.shape[-2], gt_masks.shape[-1]))
            unet_masks = (torch.sigmoid(logits_pred) > 0.5).float()
            refined_masks = contours_to_masks(final_contour_pred, (gt_masks.shape[-2], gt_masks.shape[-1]))
            gt_contours = masks_to_contours(gt_masks, num_points)

            for i in range(images.size(0)):
                gt_mask_single = gt_masks[i]
                
                iou, dice, p, r = calculate_metrics(bbox_baseline_masks[i], gt_mask_single)
                all_metrics['bbox_baseline_iou'].append(iou)
                all_metrics['bbox_baseline_dice'].append(dice)
                all_metrics['bbox_baseline_precision'].append(p)
                all_metrics['bbox_baseline_recall'].append(r)

                iou, dice, p, r = calculate_metrics(unet_masks[i], gt_mask_single)
                all_metrics['unet_iou'].append(iou)
                all_metrics['unet_dice'].append(dice)
                all_metrics['unet_precision'].append(p)
                all_metrics['unet_recall'].append(r)
                
                iou, dice, p, r = calculate_metrics(refined_masks[i], gt_mask_single)
                all_metrics['refined_iou'].append(iou)
                all_metrics['refined_dice'].append(dice)
                all_metrics['refined_precision'].append(p)
                all_metrics['refined_recall'].append(r)

                hd = calculate_hausdorff_distance(final_contour_pred[i], gt_contours[i])
                if not np.isnan(hd):
                    all_metrics['refined_hd'].append(hd)

    avg_metrics = {key: np.mean(values) if values else 0 for key, values in all_metrics.items()}
    avg_loss = total_loss / len(loader)
    
    return avg_loss, avg_metrics

# =================================================================================
# 4. 主函数
# =================================================================================
def main(args):
    DATA_DIR = "/home/wdzjl/ultralytics/datasets/FoodSeg103_prepared/"
    TRAIN_IMG_DIR = os.path.join(DATA_DIR, "train/images/")
    TRAIN_MASK_DIR = os.path.join(DATA_DIR, "train/masks/")
    VAL_IMG_DIR = os.path.join(DATA_DIR, "validation/images/")
    VAL_MASK_DIR = os.path.join(DATA_DIR, "validation/masks/")
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    IMAGE_SIZE = 256
    NUM_POINTS = 128

    MODEL_SAVE_PATH = os.path.join(
        os.path.dirname(__file__), 
        f"snake_iters_{args.iterations}_scale_{args.scale_factor}.pth"
    )
    
    print("--- Starting Hyperparameter Tuning for EfficientUNetSnake ---")
    print(f"Parameters: Iterations={args.iterations}, Scale Factor={args.scale_factor}")
    print(f"Device: {DEVICE}, Encoder: efficientnet_b3")
    print(f"Model will be saved to: {MODEL_SAVE_PATH}")

    transform = A.Compose([
        A.Resize(IMAGE_SIZE, IMAGE_SIZE),
        A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ToTensorV2(),
    ])

    train_ds = FoodSegDataset(TRAIN_IMG_DIR, TRAIN_MASK_DIR, transform=transform)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=4, pin_memory=True)
    
    val_ds = FoodSegDataset(VAL_IMG_DIR, VAL_MASK_DIR, transform=transform)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=4, pin_memory=True)

    model = EfficientUNetSnake(
        encoder_name='efficientnet_b3', 
        num_points=NUM_POINTS,
        iterations=args.iterations
    ).to(DEVICE)
    
    loss_fn = HybridLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, 'max', patience=5, factor=0.2)

    best_metric_value = -1.0
    best_metrics_report = {}
    patience = 20
    epochs_no_improve = 0

    for epoch in range(args.epochs):
        start_time = time.time()
        print(f"\n--- Epoch {epoch+1}/{args.epochs} ---")
        
        avg_train_loss = train_one_epoch(train_loader, model, optimizer, loss_fn, DEVICE, args.scale_factor)
        avg_val_loss, avg_val_metrics = validate_one_epoch(val_loader, model, loss_fn, DEVICE, args.scale_factor, NUM_POINTS)
        
        current_metric_value = avg_val_metrics['refined_iou']
        scheduler.step(current_metric_value)
        
        end_time = time.time()
        
        print(f"Epoch {epoch+1} Summary (took {end_time - start_time:.2f}s):")
        print(f"  - Losses: Train={avg_train_loss:.4f}, Valid={avg_val_loss:.4f}")
        print(f"  - Bbox Baseline: IoU={avg_val_metrics['bbox_baseline_iou']:.4f}, P={avg_val_metrics['bbox_baseline_precision']:.4f}, R={avg_val_metrics['bbox_baseline_recall']:.4f}")
        print(f"  - UNet Output:   IoU={avg_val_metrics['unet_iou']:.4f}, P={avg_val_metrics['unet_precision']:.4f}, R={avg_val_metrics['unet_recall']:.4f}")
        print(f"  - Refined Output:  IoU={avg_val_metrics['refined_iou']:.4f}, P={avg_val_metrics['refined_precision']:.4f}, R={avg_val_metrics['refined_recall']:.4f}, HD={avg_val_metrics['refined_hd']:.4f}")

        if current_metric_value > best_metric_value:
            best_metric_value = current_metric_value
            best_metrics_report = { 'params': vars(args), **avg_val_metrics }
            torch.save(model.state_dict(), MODEL_SAVE_PATH)
            print(f"✨ New best model saved with Refined IoU: {best_metric_value:.4f}")
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1

        if epochs_no_improve >= patience:
            print(f"Early stopping triggered after {epoch+1} epochs.")
            break

    print("\n--- Tuning Finished ---")
    print(f"Best model saved to '{MODEL_SAVE_PATH}'")
    print("\n--- Best Performance for this Run ---")
    if best_metrics_report:
        print(f"  - Parameters: {best_metrics_report['params']}")
        print(f"  - UNet IoU: {best_metrics_report['unet_iou']:.4f}")
        print(f"  - Refined IoU: {best_metrics_report['refined_iou']:.4f}")
        print(f"  - Refined Recall: {best_metrics_report['refined_recall']:.4f}")
        print(f"  - Refined HD: {best_metrics_report['refined_hd']:.4f}")
    else:
        print("No best model was saved.")

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Tune Hyperparameters for EfficientUNetSnake")
    parser.add_argument('--iterations', type=int, default=3, help='Number of snake iterations.')
    parser.add_argument('--scale_factor', type=float, default=10.0, help='Offset scaling factor.')
    parser.add_argument('--learning_rate', type=float, default=5e-5)
    parser.add_argument('--batch_size', type=int, default=4)
    parser.add_argument('--epochs', type=int, default=100)
    
    main(parser.parse_args())