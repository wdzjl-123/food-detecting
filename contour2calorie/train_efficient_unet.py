# contour2calorie/train_efficient_unet.py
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
from scipy.spatial.distance import directed_hausdorff

# 将项目根目录添加到Python路径中，以解决模块导入问题
import sys
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

# 从本项目的模块中导入
from contour2calorie.models import EfficientContourRefiner # 我们使用这个适配器类
from snake_food_segmentation.models.efficient_unet_snake import EfficientUNetSnake

# =================================================================================
# 1. 配置
# =================================================================================
DATA_DIR = "/home/wdzjl/ultralytics/datasets/FoodSeg103_prepared/"
TRAIN_IMG_DIR = os.path.join(DATA_DIR, "train/images/")
TRAIN_MASK_DIR = os.path.join(DATA_DIR, "train/masks/")
VAL_IMG_DIR = os.path.join(DATA_DIR, "validation/images/")
VAL_MASK_DIR = os.path.join(DATA_DIR, "validation/masks/")

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
LEARNING_RATE = 5e-5
BATCH_SIZE = 4
NUM_EPOCHS = 100
NUM_POINTS = 128
ENCODER_NAME = 'efficientnet_b3'
MODEL_SAVE_PATH = f"{ENCODER_NAME}_unet_snake_best_with_metrics.pth"
IMAGE_SIZE = 256

# =================================================================================
# 2. 数据集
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

# =================================================================================
# 3. 损失函数
# =================================================================================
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
    def __init__(self, seg_weight=1.0, snake_weight=0.0):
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
# 4. 工具与指标计算函数
# =================================================================================
def masks_to_contours(masks: torch.Tensor, num_points: int = 128) -> torch.Tensor:
    batch_contours = []
    masks_np = masks.squeeze(1).cpu().numpy().astype(np.uint8)
    for mask_np in masks_np:
        contours, _ = cv2.findContours(mask_np, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        if not contours:
            contour = np.zeros((num_points, 2), dtype=np.float32)
        else:
            contour = max(contours, key=len).squeeze(1).astype(np.float32)
            if len(contour) < 2:
                contour = np.array([contour[0]] * num_points, dtype=np.float32)
            else:
                segment_lengths = np.sqrt(np.sum(np.diff(contour, axis=0, append=contour[0:1])**2, axis=1))
                arc_len = np.sum(segment_lengths)
                if arc_len < 1e-6:
                    contour = np.array([contour[0]] * num_points, dtype=np.float32)
                else:
                    sampled_dists = np.linspace(0, arc_len, num_points, endpoint=False)
                    cumulative_lengths = np.cumsum(segment_lengths)
                    cumulative_lengths = np.insert(cumulative_lengths, 0, 0)
                    new_points = np.zeros((num_points, 2), dtype=np.float32)
                    segment_indices = np.searchsorted(cumulative_lengths, sampled_dists, side='right') - 1
                    for i, dist in enumerate(sampled_dists):
                        idx = segment_indices[i]
                        start_point = contour[idx]
                        end_point = contour[(idx + 1) % len(contour)]
                        segment_len = segment_lengths[idx]
                        t = (dist - cumulative_lengths[idx]) / segment_len if segment_len > 1e-6 else 0.0
                        new_points[i] = start_point * (1.0 - t) + end_point * t
                    contour = new_points
        batch_contours.append(torch.from_numpy(contour))
    return torch.stack(batch_contours).to(masks.device)

def calculate_metrics(pred_mask, gt_mask):
    pred_mask_bin = (pred_mask > 0.5).float().view(-1)
    gt_mask_bin = (gt_mask > 0.5).float().view(-1)
    
    tp = (pred_mask_bin * gt_mask_bin).sum()
    fp = pred_mask_bin.sum() - tp
    fn = gt_mask_bin.sum() - tp
    
    iou = (tp + 1e-6) / (tp + fp + fn + 1e-6)
    dice = (2. * tp + 1e-6) / (2 * tp + fp + fn + 1e-6)
    precision = (tp + 1e-6) / (tp + fp + 1e-6)
    recall = (tp + 1e-6) / (tp + fn + 1e-6)
    
    return iou.item(), dice.item(), precision.item(), recall.item()

def calculate_hausdorff_distance(pred_contour, gt_contour):
    pred_np = pred_contour.cpu().numpy()
    gt_np = gt_contour.cpu().numpy()
    
    if pred_np.shape[0] < 1 or gt_np.shape[0] < 1:
        return np.nan
        
    dist1 = directed_hausdorff(pred_np, gt_np)[0]
    dist2 = directed_hausdorff(gt_np, pred_np)[0]
    
    return max(dist1, dist2)

def contours_to_masks(contours, shape):
    batch_masks_np = np.zeros((contours.size(0), 1, shape[0], shape[1]), dtype=np.uint8)
    for i, contour in enumerate(contours):
        contour_np = contour.cpu().numpy().astype(np.int32)
        cv2.drawContours(batch_masks_np[i, 0], [contour_np], -1, 1, cv2.FILLED)
    return torch.from_numpy(batch_masks_np).to(contours.device).float()

def masks_to_bboxes_masks(masks, shape):
    batch_bbox_masks_np = np.zeros(masks.shape, dtype=np.uint8)
    masks_np = masks.squeeze(1).cpu().numpy().astype(np.uint8)
    for i, mask_np in enumerate(masks_np):
        contours, _ = cv2.findContours(mask_np, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if contours:
            contour = max(contours, key=cv2.contourArea)
            x, y, w, h = cv2.boundingRect(contour)
            cv2.rectangle(batch_bbox_masks_np[i, 0], (x, y), (x+w, y+h), 1, cv2.FILLED)
    return torch.from_numpy(batch_bbox_masks_np).to(masks.device).float()

# =================================================================================
# 5. 训练和验证循环
# =================================================================================
def train_one_epoch(loader, model, optimizer, loss_fn, device):
    model.train()
    loop = tqdm(loader, leave=True, desc="Training")
    total_loss = 0.0
    
    for images, gt_masks in loop:
        images, gt_masks = images.to(device), gt_masks.to(device)
        
        logits_pred, _ = model(images)
        loss = loss_fn(logits_pred, gt_masks)
        
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item()
        loop.set_postfix(loss=loss.item())
        
    return total_loss / len(loader)

def validate_one_epoch(loader, model, loss_fn, device):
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
            
            logits_pred, final_contour_pred = model(images)
            loss = loss_fn(logits_pred, gt_masks)
            total_loss += loss.item()
            
            # 1. BBox Baseline
            bbox_baseline_masks = masks_to_bboxes_masks(gt_masks, (IMAGE_SIZE, IMAGE_SIZE))
            
            # 2. UNet Output
            unet_masks = (torch.sigmoid(logits_pred) > 0.5).float()

            # 3. Refined Output
            refined_masks = contours_to_masks(final_contour_pred, (IMAGE_SIZE, IMAGE_SIZE))
            gt_contours = masks_to_contours(gt_masks, NUM_POINTS)

            for i in range(images.size(0)):
                gt_mask_single = gt_masks[i]
                
                # Calc BBox Baseline metrics
                iou, dice, p, r = calculate_metrics(bbox_baseline_masks[i], gt_mask_single)
                all_metrics['bbox_baseline_iou'].append(iou)
                all_metrics['bbox_baseline_dice'].append(dice)
                all_metrics['bbox_baseline_precision'].append(p)
                all_metrics['bbox_baseline_recall'].append(r)

                # Calc UNet Output metrics
                iou, dice, p, r = calculate_metrics(unet_masks[i], gt_mask_single)
                all_metrics['unet_iou'].append(iou)
                all_metrics['unet_dice'].append(dice)
                all_metrics['unet_precision'].append(p)
                all_metrics['unet_recall'].append(r)
                
                # Calc Refined Output metrics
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
# 6. 主函数
# =================================================================================
def main():
    print("--- Starting Training for EfficientUNetSnake with Metrics ---")
    print(f"Device: {DEVICE}, Encoder: {ENCODER_NAME}")

    transform = A.Compose([
        A.Resize(IMAGE_SIZE, IMAGE_SIZE),
        A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ToTensorV2(),
    ])

    train_ds = FoodSegDataset(TRAIN_IMG_DIR, TRAIN_MASK_DIR, transform=transform)
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=4, pin_memory=True)
    
    val_ds = FoodSegDataset(VAL_IMG_DIR, VAL_MASK_DIR, transform=transform)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=4, pin_memory=True)

    model = EfficientUNetSnake(encoder_name=ENCODER_NAME, num_points=NUM_POINTS).to(DEVICE)
    loss_fn = HybridLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, 'max', patience=5, factor=0.2)

    best_metric_value = -1.0
    best_metrics_report = {}
    patience = 20
    epochs_no_improve = 0

    for epoch in range(NUM_EPOCHS):
        start_time = time.time()
        print(f"\n--- Epoch {epoch+1}/{NUM_EPOCHS} ---")
        
        avg_train_loss = train_one_epoch(train_loader, model, optimizer, loss_fn, DEVICE)
        avg_val_loss, avg_val_metrics = validate_one_epoch(val_loader, model, loss_fn, DEVICE)
        
        current_metric_value = avg_val_metrics['refined_iou']
        scheduler.step(current_metric_value)
        
        end_time = time.time()
        
        print(f"Epoch {epoch+1} Summary (took {end_time - start_time:.2f}s):")
        print(f"  - Losses: Train={avg_train_loss:.4f}, Valid={avg_val_loss:.4f}")
        print(f"  - Bbox Baseline: IoU={avg_val_metrics['bbox_baseline_iou']:.4f}, Dice={avg_val_metrics['bbox_baseline_dice']:.4f}, P={avg_val_metrics['bbox_baseline_precision']:.4f}, R={avg_val_metrics['bbox_baseline_recall']:.4f}")
        print(f"  - UNet Output:   IoU={avg_val_metrics['unet_iou']:.4f}, Dice={avg_val_metrics['unet_dice']:.4f}, P={avg_val_metrics['unet_precision']:.4f}, R={avg_val_metrics['unet_recall']:.4f}")
        print(f"  - Refined Output:  IoU={avg_val_metrics['refined_iou']:.4f}, Dice={avg_val_metrics['refined_dice']:.4f}, P={avg_val_metrics['refined_precision']:.4f}, R={avg_val_metrics['refined_recall']:.4f}, HD={avg_val_metrics['refined_hd']:.4f}")

        if current_metric_value > best_metric_value:
            best_metric_value = current_metric_value
            best_metrics_report = {
                'epoch': epoch + 1,
                'loss': avg_val_loss,
                **avg_val_metrics
            }
            torch.save(model.state_dict(), MODEL_SAVE_PATH)
            print(f"✨ New best model saved with Refined IoU: {best_metric_value:.4f}")
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1
            print(f"IoU did not improve for {epochs_no_improve} epoch(s).")

        if epochs_no_improve >= patience:
            print(f"Early stopping triggered after {epoch+1} epochs.")
            break

    print("\n--- Training Finished ---")
    print(f"Best model saved to '{MODEL_SAVE_PATH}'")
    print("\n--- Best Performance on Validation Set ---")
    if best_metrics_report:
        print(f"  - Achieved at Epoch: {best_metrics_report['epoch']}")
        print(f"  - Validation Loss: {best_metrics_report['loss']:.4f}")
        print(f"  - Bbox Baseline:")
        print(f"    - IoU: {best_metrics_report['bbox_baseline_iou']:.4f}, Dice: {best_metrics_report['bbox_baseline_dice']:.4f}, Precision: {best_metrics_report['bbox_baseline_precision']:.4f}, Recall: {best_metrics_report['bbox_baseline_recall']:.4f}")
        print(f"  - UNet Output:")
        print(f"    - IoU: {best_metrics_report['unet_iou']:.4f}, Dice: {best_metrics_report['unet_dice']:.4f}, Precision: {best_metrics_report['unet_precision']:.4f}, Recall: {best_metrics_report['unet_recall']:.4f}")
        print(f"  - Refined Output (Ours):")
        print(f"    - IoU: {best_metrics_report['refined_iou']:.4f} (Primary), Dice: {best_metrics_report['refined_dice']:.4f}, Precision: {best_metrics_report['refined_precision']:.4f}, Recall: {best_metrics_report['refined_recall']:.4f}, HD: {best_metrics_report['refined_hd']:.4f}")
    else:
        print("No best model was saved. Training might have been interrupted or no improvement was seen.")

if __name__ == '__main__':
    try:
        import scipy
    except ImportError:
        print("错误: 'scipy'库未安装。请运行 'pip install scipy' 来安装它。")
        sys.exit(1)

    if not os.path.isdir(TRAIN_IMG_DIR) or not os.path.isdir(VAL_IMG_DIR):
        print(f"错误: 数据集目录不完整。请检查以下路径是否存在:")
        print(f"  - {TRAIN_IMG_DIR}")
        print(f"  - {VAL_IMG_DIR}")
    else:
        main()