# contour2calorie/train_swin_erm_unet.py
import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import albumentations as A
from albumentations.pytorch import ToTensorV2
from tqdm import tqdm
from PIL import Image
import numpy as np
import time
import csv

# 将项目根目录添加到Python路径中
import sys
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

# --- 1. 导入模型 ---
# from snake_food_segmentation.models.unet_swin_erm import EfficientUNetSwinERM
# 导入集成了RASE模块的新模型
from snake_food_segmentation.models.unet_swin_erm import EfficientUNetSwinERM_RASE as EfficientUNetSwinERM


# =================================================================================
# 2. 配置
# =================================================================================
# --- 核心参数更新 ---
NUM_CLASSES = 104 # 根据掩码分析结果更新

DATA_DIR = "/home/ps/深度学习/ultralytics/datasets/FoodSeg103_prepared/"
TRAIN_IMG_DIR = os.path.join(DATA_DIR, "train/images/")
TRAIN_MASK_DIR = os.path.join(DATA_DIR, "train/masks/")
VAL_IMG_DIR = os.path.join(DATA_DIR, "validation/images/")
VAL_MASK_DIR = os.path.join(DATA_DIR, "validation/masks/")
CSV_FILE = '/home/ps/深度学习/ultralytics/consolidated_model_performance.csv' 

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
LEARNING_RATE = 5e-5
BATCH_SIZE = 128
NUM_EPOCHS = 500
ENCODER_NAME = 'efficientnet_b3'
IMAGE_SIZE = 256
MODEL_SAVE_PATH = f"{ENCODER_NAME}_unet_swin_erm_multiclass_best.pth" # 更新保存名

# =================================================================================
# 3. 数据集 (适配多类别)
# =================================================================================
class FoodSegDatasetMultiClass(Dataset):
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
        mask_pil = Image.open(mask_file).convert("L") # 以灰度模式读取
        
        if img_pil.size != mask_pil.size:
            mask_pil = mask_pil.resize(img_pil.size, Image.NEAREST)
            
        image = np.array(img_pil)
        mask = np.array(mask_pil)
        
        # --- 关键修改：不再将mask二值化 ---
        # mask现在是 (H, W) 的形状，值为 0, 1, ..., 103
        
        if self.transform:
            augmented = self.transform(image=image, mask=mask)
            image = augmented['image']
            mask = augmented['mask']
            
        # --- 关键修改：返回LongTensor类型的mask ---
        return image, mask.long()

# =================================================================================
# 4. 损失与指标函数 (适配多类别)
# =================================================================================
class MultiClassDiceLoss(nn.Module):
    def __init__(self, num_classes, smooth=1e-6):
        super().__init__()
        self.num_classes = num_classes
        self.smooth = smooth

    def forward(self, logits, targets):
        probs = F.softmax(logits, dim=1)
        targets_one_hot = F.one_hot(targets, num_classes=self.num_classes).permute(0, 3, 1, 2).float()
        
        intersection = (probs * targets_one_hot).sum(dim=(2, 3))
        cardinality = (probs + targets_one_hot).sum(dim=(2, 3))
        
        dice_score = (2. * intersection + self.smooth) / (cardinality + self.smooth)
        return 1. - dice_score.mean()

class SegmentationLossMultiClass(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        # --- 关键修改：使用CrossEntropyLoss ---
        self.ce_loss = nn.CrossEntropyLoss()
        self.dice_loss = MultiClassDiceLoss(num_classes)

    def forward(self, logits, targets):
        loss_ce = self.ce_loss(logits, targets)
        loss_dice = self.dice_loss(logits, targets)
        return (0.8 * loss_ce) + (0.2 * loss_dice)

def calculate_miou(pred_logits, gt_masks, num_classes):
    """
    Calculates MIoU for multi-class segmentation.
    """
    pred_masks = torch.argmax(pred_logits, dim=1)
    pred_masks_flat = pred_masks.view(-1)
    gt_masks_flat = gt_masks.view(-1)
    
    iou_per_class = []
    for cls in range(num_classes):
        true_positive = ((pred_masks_flat == cls) & (gt_masks_flat == cls)).sum()
        false_positive = ((pred_masks_flat == cls) & (gt_masks_flat != cls)).sum()
        false_negative = ((pred_masks_flat != cls) & (gt_masks_flat == cls)).sum()
        
        denominator = true_positive + false_positive + false_negative
        if denominator == 0:
            # 如果一个类别在真值和预测中都未出现，则其IoU为1
            # 如果只在其中一个出现，则为0。这里我们跳过不计入平均值的类别
            # 这是一个常见的处理方式，只对出现在GT中的类别计算MIoU
            if (gt_masks_flat == cls).sum() == 0:
                continue
            iou = 0.0
        else:
            iou = (true_positive.float() / denominator).item()
        
        iou_per_class.append(iou)
        
    if not iou_per_class:
        return 0.0 # 如果没有有效的类别

    return np.mean(iou_per_class)

# =================================================================================
# 5. 训练和验证循环
# =================================================================================
def train_one_epoch(loader, model, optimizer, loss_fn, device):
    model.train()
    loop = tqdm(loader, leave=True, desc="Training")
    total_loss = 0.0
    for images, gt_masks in loop:
        images, gt_masks = images.to(device), gt_masks.to(device)
        logits_pred = model(images)
        loss = loss_fn(logits_pred, gt_masks)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
        loop.set_postfix(loss=loss.item())
    return total_loss / len(loader)

def validate_one_epoch(loader, model, loss_fn, device, num_classes):
    model.eval()
    loop = tqdm(loader, leave=False, desc="Validating")
    total_loss = 0.0
    all_miou = []
    with torch.no_grad():
        for images, gt_masks in loop:
            images, gt_masks = images.to(device), gt_masks.to(device)
            logits_pred = model(images)
            loss = loss_fn(logits_pred, gt_masks)
            total_loss += loss.item()
            
            miou = calculate_miou(logits_pred, gt_masks, num_classes)
            all_miou.append(miou)
            
    avg_miou = np.mean(all_miou)
    avg_loss = total_loss / len(loader)
    return avg_loss, avg_miou

# =================================================================================
# 6. 主函数
# =================================================================================
def main():
    torch.backends.cudnn.benchmark = True # 启用cuDNN自动寻找最佳算法
    print(f"--- Starting Training for Multi-Class EfficientUNetSwinERM ({NUM_CLASSES} classes) ---")
    print(f"Device: {DEVICE}, Encoder: {ENCODER_NAME}, Batch Size: {BATCH_SIZE}")

    transform = A.Compose([
        A.Resize(IMAGE_SIZE, IMAGE_SIZE),
        A.HorizontalFlip(p=0.5),      # 以50%的概率进行水平翻转
        A.Rotate(limit=20, p=0.5),       # 在(-20, 20)度范围内随机旋转
        A.ColorJitter(p=0.3),          # 以30%的概率进行色彩抖动
        A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ToTensorV2(),
    ])

    train_ds = FoodSegDatasetMultiClass(TRAIN_IMG_DIR, TRAIN_MASK_DIR, transform=transform)
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=32, pin_memory=True)
    
    val_ds = FoodSegDatasetMultiClass(VAL_IMG_DIR, VAL_MASK_DIR, transform=transform)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=32, pin_memory=True)

    model = EfficientUNetSwinERM(
        encoder_name=ENCODER_NAME,
        image_size=IMAGE_SIZE,
        num_classes=NUM_CLASSES
    )

    # 检查是否有多个GPU，并使用DataParallel进行包装
    if torch.cuda.device_count() > 1:
      print(f"Let's use {torch.cuda.device_count()} GPUs!")
      model = nn.DataParallel(model)

    model.to(DEVICE)
    
    loss_fn = SegmentationLossMultiClass(num_classes=NUM_CLASSES)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', factor=0.2, patience=5, verbose=True)

    best_miou = -1.0
    
    for epoch in range(NUM_EPOCHS):
        start_time = time.time()
        print(f"\n--- Epoch {epoch+1}/{NUM_EPOCHS} ---")
        
        avg_train_loss = train_one_epoch(train_loader, model, optimizer, loss_fn, DEVICE)
        avg_val_loss, avg_val_miou = validate_one_epoch(val_loader, model, loss_fn, DEVICE, NUM_CLASSES)
        
        scheduler.step(avg_val_miou)
        
        end_time = time.time()
        
        print(f"Epoch {epoch+1} Summary (took {end_time - start_time:.2f}s):")
        print(f"  - Losses: Train={avg_train_loss:.4f}, Valid={avg_val_loss:.4f}")
        print(f"  - Validation MIoU: {avg_val_miou:.4f}")
        print(f"  - Current LR: {optimizer.param_groups[0]['lr']:.6f}")

        if avg_val_miou > best_miou:
            best_miou = avg_val_miou
            torch.save(model.state_dict(), MODEL_SAVE_PATH)
            print(f"✨ New best model saved with MIoU: {best_miou:.4f}")
        else:
            print(f"MIoU did not improve. Best MIoU so far: {best_miou:.4f}")

    print("\n--- Training Finished ---")
    print(f"Best model saved to '{MODEL_SAVE_PATH}' with MIoU: {best_miou:.4f}")

if __name__ == '__main__':
    if not os.path.isdir(TRAIN_IMG_DIR) or not os.path.isdir(VAL_IMG_DIR):
        print(f"Error: Dataset directories are not correctly set up.")
    else:
        main()
