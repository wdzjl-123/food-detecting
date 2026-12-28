# contour2calorie/train_final_model.py
import os
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import albumentations as A
from albumentations.pytorch import ToTensorV2
from tqdm import tqdm
from PIL import Image
import numpy as np
import time
from segmentation_models_pytorch.losses import DiceLoss, FocalLoss

# 将项目根目录添加到Python路径中
import sys
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

# --- 1. 导入您最初的自定义模型 ---
from snake_food_segmentation.models.unet_swin_erm import EfficientUNetSwinERM_RASE as EfficientUNetSwinERM

# =================================================================================
# 2. 配置 (采用我们最终优化的策略)
# =================================================================================
NUM_CLASSES = 104
DATA_DIR = "/home/ps/深度学习/ultralytics/datasets/FoodSeg103_prepared/"
TRAIN_IMG_DIR = os.path.join(DATA_DIR, "train/images/")
TRAIN_MASK_DIR = os.path.join(DATA_DIR, "train/masks/")
VAL_IMG_DIR = os.path.join(DATA_DIR, "validation/images/")
VAL_MASK_DIR = os.path.join(DATA_DIR, "validation/masks/")

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
LEARNING_RATE = 1e-3
BATCH_SIZE = 64
NUM_EPOCHS = 500
ENCODER_NAME = 'efficientnet_b3' # 您的模型默认使用的编码器
IMAGE_SIZE = 256
MODEL_SAVE_PATH = f"EFFICIENT_UNET_SWIN_ERM_RASE_final_best.pth"

# 学习率预热配置
WARMUP_EPOCHS = 5
WARMUP_START_LR = 1e-6

# =================================================================================
# 3. 数据集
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
        mask_pil = Image.open(mask_file).convert("L")
        
        if img_pil.size != mask_pil.size:
            mask_pil = mask_pil.resize(img_pil.size, Image.NEAREST)
            
        image = np.array(img_pil)
        mask = np.array(mask_pil)
        
        if self.transform:
            augmented = self.transform(image=image, mask=mask)
            image = augmented['image']
            mask = augmented['mask']
            
        return image, mask.long()

# =================================================================================
# 4. 指标函数
# =================================================================================
def calculate_miou(pred_logits, gt_masks, num_classes):
    pred_masks = torch.argmax(pred_logits, dim=1)
    pred_masks_flat = pred_masks.view(-1)
    gt_masks_flat = gt_masks.view(-1)
    
    iou_per_class = []
    present_classes = torch.unique(gt_masks_flat)
    
    for cls in present_classes:
        if cls >= num_classes: continue
        
        true_positive = ((pred_masks_flat == cls) & (gt_masks_flat == cls)).sum()
        false_positive = ((pred_masks_flat == cls) & (gt_masks_flat != cls)).sum()
        false_negative = ((pred_masks_flat != cls) & (gt_masks_flat == cls)).sum()
        
        denominator = true_positive + false_positive + false_negative
        if denominator > 0:
            iou = (true_positive.float() / denominator).item()
            iou_per_class.append(iou)
        
    if not iou_per_class:
        return 0.0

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
    torch.backends.cudnn.benchmark = True
    print(f"--- Starting Final Training for EfficientUNetSwinERM_RASE ---")
    print(f"Device: {DEVICE}, Encoder: {ENCODER_NAME}, Batch Size: {BATCH_SIZE}, LR: {LEARNING_RATE}")

    transform = A.Compose([
        A.Resize(IMAGE_SIZE, IMAGE_SIZE),
        A.HorizontalFlip(p=0.5),
        A.Rotate(limit=20, p=0.5),
        A.ColorJitter(p=0.3),
        A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ToTensorV2(),
    ])

    train_ds = FoodSegDatasetMultiClass(TRAIN_IMG_DIR, TRAIN_MASK_DIR, transform=transform)
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=32, pin_memory=True)
    
    val_ds = FoodSegDatasetMultiClass(VAL_IMG_DIR, VAL_MASK_DIR, transform=transform)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=32, pin_memory=True)

    # 实例化您的自定义模型
    model = EfficientUNetSwinERM(
        encoder_name=ENCODER_NAME,
        image_size=IMAGE_SIZE,
        num_classes=NUM_CLASSES
    )

    if torch.cuda.device_count() > 1:
      print(f"Let's use {torch.cuda.device_count()} GPUs!")
      model = nn.DataParallel(model)

    model.to(DEVICE)
    
    # --- 关键改动: 使用DiceLoss和FocalLoss的组合损失 ---
    dice_loss = DiceLoss(mode='multiclass')
    focal_loss = FocalLoss(mode='multiclass')
    
    # 将两个损失函数组合起来
    def combined_loss(logits, targets):
        return dice_loss(logits, targets) + focal_loss(logits, targets)

    loss_fn = combined_loss
    
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', factor=0.2, patience=10, verbose=True)

    best_miou = -1.0
    
    for epoch in range(NUM_EPOCHS):
        start_time = time.time()
        
        if epoch < WARMUP_EPOCHS:
            lr = WARMUP_START_LR + (LEARNING_RATE - WARMUP_START_LR) * (epoch + 1) / WARMUP_EPOCHS
            for param_group in optimizer.param_groups:
                param_group['lr'] = lr
        
        print(f"\n--- Epoch {epoch+1}/{NUM_EPOCHS} ---")
        
        avg_train_loss = train_one_epoch(train_loader, model, optimizer, loss_fn, DEVICE)
        avg_val_loss, avg_val_miou = validate_one_epoch(val_loader, model, loss_fn, DEVICE, NUM_CLASSES)
        
        if epoch >= WARMUP_EPOCHS:
            scheduler.step(avg_val_miou)
        
        end_time = time.time()
        
        print(f"Epoch {epoch+1} Summary (took {end_time - start_time:.2f}s):")
        print(f"  - Losses: Train={avg_train_loss:.4f}, Valid={avg_val_loss:.4f}")
        print(f"  - Validation MIoU: {avg_val_miou:.4f}")
        print(f"  - Current LR: {optimizer.param_groups[0]['lr']:.6f}")

        if avg_val_miou > best_miou:
            best_miou = avg_val_miou
            state_dict_to_save = model.module.state_dict() if isinstance(model, nn.DataParallel) else model.state_dict()
            torch.save(state_dict_to_save, MODEL_SAVE_PATH)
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
