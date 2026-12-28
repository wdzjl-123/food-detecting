# contour2calorie/train_cgrm_unet.py
import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import albumentations as A
from albumentation.pytorch import ToTensorV2
from tqdm import tqdm
from PIL import Image
import numpy as np
import time

# 将项目根目录添加到Python路径中
import sys
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

# 从 models.py 导入我们新设计的 CGRM 模型和辅助函数
from contour2calorie.models import UnetWithCGRM
from contour2calorie.utils import masks_to_contours

# =================================================================================
# 1. 配置
# =================================================================================
DATA_DIR = "/home/wdzjl/ultralytics/datasets/FoodSeg103_prepared/"
TRAIN_IMG_DIR = os.path.join(DATA_DIR, "train/images/")
TRAIN_MASK_DIR = os.path.join(DATA_DIR, "train/masks/")
VAL_IMG_DIR = os.path.join(DATA_DIR, "validation/images/")
VAL_MASK_DIR = os.path.join(DATA_DIR, "validation/masks/")

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
LEARNING_RATE = 1e-4
BATCH_SIZE = 4
NUM_EPOCHS = 150
ENCODER_NAME = 'efficientnet_b3'
IMAGE_SIZE = 256
NUM_CLASSES = 1 # 我们首先在单类别（前景/背景）上验证模块的有效性
NUM_CONTOUR_POINTS = 128 # CGRM 使用的轮廓点数
K_NEIGHBORS = 8 # CGRM 图构建的邻居数

MODEL_SAVE_PATH = f"{ENCODER_NAME}_unet_cgrm_best.pth"

# =================================================================================
# 2. 数据集 (适配CGRM)
# =================================================================================
class FoodSegDatasetForCGRM(Dataset):
    def __init__(self, images_dir, masks_dir, num_contour_points, transform=None):
        self.images_dir = images_dir
        self.masks_dir = masks_dir
        self.transform = transform
        self.num_contour_points = num_contour_points
        self.ids = [os.path.splitext(file)[0] for file in os.listdir(images_dir)]

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, i):
        idx = self.ids[i]
        img_file = os.path.join(self.images_dir, idx + '.jpg')
        mask_file = os.path.join(self.masks_dir, idx + '.png')

        image = np.array(Image.open(img_file).convert("RGB"))
        mask = np.array(Image.open(mask_file).convert("L"))
        
        # 二值化掩码 (前景 vs 背景)
        mask[mask > 0] = 1

        if self.transform:
            augmented = self.transform(image=image, mask=mask)
            image = augmented['image']
            mask = augmented['mask']

        # 从真值掩码生成轮廓点
        # masks_to_contours 需要 (B, H, W) 的输入
        gt_contour = masks_to_contours(mask.unsqueeze(0), self.num_contour_points)
        gt_contour = gt_contour.squeeze(0) # 移除批次维度

        return image, mask.float(), gt_contour

# =================================================================================
# 3. 损失与指标函数 (适配CGRM)
# =================================================================================
class CombinedLoss(nn.Module):
    def __init__(self, seg_weight=1.0, contour_weight=0.5):
        super().__init__()
        self.seg_weight = seg_weight
        self.contour_weight = contour_weight
        self.bce_loss = nn.BCEWithLogitsLoss()
        self.dice_loss = smp.losses.DiceLoss(mode='binary')
        self.contour_loss = nn.SmoothL1Loss()

    def forward(self, coarse_mask_logits, refined_contour, gt_mask, gt_contour):
        # 分割损失
        loss_bce = self.bce_loss(coarse_mask_logits, gt_mask.unsqueeze(1))
        loss_dice = self.dice_loss(coarse_mask_logits, gt_mask.unsqueeze(1))
        seg_loss = (0.8 * loss_bce) + (0.2 * loss_dice)

        # 轮廓损失
        contour_loss = self.contour_loss(refined_contour, gt_contour)
        
        total_loss = (self.seg_weight * seg_loss) + (self.contour_weight * contour_loss)
        
        return total_loss, seg_loss, contour_loss

def calculate_metrics(coarse_mask_logits, refined_contour, gt_mask, gt_contour):
    # 计算 mIoU
    pred_mask = (torch.sigmoid(coarse_mask_logits) > 0.5).float()
    intersection = (pred_mask == gt_mask.unsqueeze(1)).sum()
    union = pred_mask.numel()
    iou = intersection / union

    # 计算轮廓 L1 误差
    contour_error = F.l1_loss(refined_contour, gt_contour)
    
    return iou.item(), contour_error.item()

# =================================================================================
# 4. 训练和验证循环
# =================================================================================
def train_one_epoch(loader, model, optimizer, loss_fn, device):
    model.train()
    loop = tqdm(loader, leave=True, desc="Training")
    avg_total_loss, avg_seg_loss, avg_contour_loss = 0.0, 0.0, 0.0
    
    for images, gt_masks, gt_contours in loop:
        images = images.to(device)
        gt_masks = gt_masks.to(device)
        gt_contours = gt_contours.to(device)
        
        coarse_logits, refined_contour, _ = model(images)
        
        total_loss, seg_loss, contour_loss = loss_fn(coarse_logits, refined_contour, gt_masks, gt_contours)
        
        optimizer.zero_grad()
        total_loss.backward()
        optimizer.step()

        avg_total_loss += total_loss.item()
        avg_seg_loss += seg_loss.item()
        avg_contour_loss += contour_loss.item()
        
        loop.set_postfix(
            total_loss=total_loss.item(), 
            seg_loss=seg_loss.item(), 
            contour_loss=contour_loss.item()
        )
        
    return (avg_total_loss / len(loader), 
            avg_seg_loss / len(loader), 
            avg_contour_loss / len(loader))

def validate_one_epoch(loader, model, loss_fn, device):
    model.eval()
    loop = tqdm(loader, leave=False, desc="Validating")
    avg_total_loss, avg_seg_loss, avg_contour_loss = 0.0, 0.0, 0.0
    all_iou, all_contour_err = [], []
    
    with torch.no_grad():
        for images, gt_masks, gt_contours in loop:
            images = images.to(device)
            gt_masks = gt_masks.to(device)
            gt_contours = gt_contours.to(device)
            
            coarse_logits, refined_contour, _ = model(images)
            
            total_loss, seg_loss, contour_loss = loss_fn(coarse_logits, refined_contour, gt_masks, gt_contours)
            
            avg_total_loss += total_loss.item()
            avg_seg_loss += seg_loss.item()
            avg_contour_loss += contour_loss.item()
            
            iou, contour_err = calculate_metrics(coarse_logits, refined_contour, gt_masks, gt_contours)
            all_iou.append(iou)
            all_contour_err.append(contour_err)

    return (avg_total_loss / len(loader), 
            avg_seg_loss / len(loader), 
            avg_contour_loss / len(loader),
            np.mean(all_iou),
            np.mean(all_contour_err))

# =================================================================================
# 5. 主函数
# =================================================================================
def main():
    print(f"--- Starting Training for UnetWithCGRM ---")
    print(f"Device: {DEVICE}, Encoder: {ENCOCODER_NAME}, Image Size: {IMAGE_SIZE}")

    transform = A.Compose([
        A.Resize(IMAGE_SIZE, IMAGE_SIZE),
        A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ToTensorV2(),
    ])

    train_ds = FoodSegDatasetForCGRM(TRAIN_IMG_DIR, TRAIN_MASK_DIR, NUM_CONTOUR_POINTS, transform=transform)
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=4, pin_memory=True)
    
    val_ds = FoodSegDatasetForCGRM(VAL_IMG_DIR, VAL_MASK_DIR, NUM_CONTOUR_POINTS, transform=transform)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=4, pin_memory=True)

    model = UnetWithCGRM(
        encoder_name=ENCODER_NAME,
        num_nodes=NUM_CONTOUR_POINTS,
        k_neighbors=K_NEIGHBORS,
        device=DEVICE
    ).to(DEVICE)
    
    loss_fn = CombinedLoss(seg_weight=1.0, contour_weight=0.5)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, 'min', patience=5, factor=0.2)

    best_val_loss = float('inf')
    patience = 20
    epochs_no_improve = 0

    for epoch in range(NUM_EPOCHS):
        start_time = time.time()
        print(f"\n--- Epoch {epoch+1}/{NUM_EPOCHS} ---")
        
        train_loss, train_seg_loss, train_contour_loss = train_one_epoch(train_loader, model, optimizer, loss_fn, DEVICE)
        val_loss, val_seg_loss, val_contour_loss, val_iou, val_contour_err = validate_one_epoch(val_loader, model, loss_fn, DEVICE)
        
        scheduler.step(val_loss)
        
        end_time = time.time()
        
        print(f"Epoch {epoch+1} Summary (took {end_time - start_time:.2f}s):")
        print(f"  - Train Loss: Total={train_loss:.4f} (Seg={train_seg_loss:.4f}, Contour={train_contour_loss:.4f})")
        print(f"  - Valid Loss: Total={val_loss:.4f} (Seg={val_seg_loss:.4f}, Contour={val_contour_loss:.4f})")
        print(f"  - Valid Metrics: mIoU={val_iou:.4f}, Contour L1 Error={val_contour_err:.4f}")
        print(f"  - Current LR: {optimizer.param_groups[0]['lr']:.6f}")

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), MODEL_SAVE_PATH)
            print(f"✨ New best model saved with validation loss: {best_val_loss:.4f}")
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1
            print(f"Validation loss did not improve for {epochs_no_improve} epoch(s). Best so far: {best_val_loss:.4f}")

        if epochs_no_improve >= patience:
            print(f"Early stopping triggered after {epoch+1} epochs.")
            break

    print("\n--- Training Finished ---")
    print(f"Best model saved to '{MODEL_SAVE_PATH}' with validation loss: {best_val_loss:.4f}")

if __name__ == '__main__':
    if not os.path.isdir(TRAIN_IMG_DIR) or not os.path.isdir(VAL_IMG_DIR):
        print(f"Error: Dataset directories are not correctly set up.")
        print(f"  - Checked: {TRAIN_IMG_DIR}")
        print(f"  - Checked: {VAL_IMG_DIR}")
    else:
        main()
