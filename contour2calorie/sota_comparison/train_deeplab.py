# contour2calorie/sota_comparison/train_deeplab.py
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
import segmentation_models_pytorch as smp

# 将项目根目录添加到Python路径中，以解决模块导入问题
import sys
# 正确地将根目录（'ultralytics/'）添加到路径
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

# =================================================================================
# 1. 配置
# =================================================================================
DATA_DIR = os.path.join(project_root, "datasets/FoodSeg103_prepared/")
TRAIN_IMG_DIR = os.path.join(DATA_DIR, "train/images/")
TRAIN_MASK_DIR = os.path.join(DATA_DIR, "train/masks/")
VAL_IMG_DIR = os.path.join(DATA_DIR, "validation/images/")
VAL_MASK_DIR = os.path.join(DATA_DIR, "validation/masks/")

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
LEARNING_RATE = 5e-5
BATCH_SIZE = 4
NUM_EPOCHS = 100
ENCODER_NAME = 'resnet50' # DeepLabV3+常用的骨干网络
# 将模型保存在新目录中
MODEL_SAVE_PATH = os.path.join(os.path.dirname(__file__), f"deeplabv3plus_{ENCODER_NAME}_best.pth")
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
# 4. 工具与指标计算函数
# =================================================================================
def calculate_metrics(pred_mask, gt_mask):
    pred_mask_bin = (torch.sigmoid(pred_mask) > 0.5).float().view(-1)
    gt_mask_bin = (gt_mask > 0.5).float().view(-1)
    
    tp = (pred_mask_bin * gt_mask_bin).sum()
    fp = pred_mask_bin.sum() - tp
    fn = gt_mask_bin.sum() - tp
    
    iou = (tp + 1e-6) / (tp + fp + fn + 1e-6)
    dice = (2. * tp + 1e-6) / (2 * tp + fp + fn + 1e-6)
    precision = (tp + 1e-6) / (tp + fp + 1e-6)
    recall = (tp + 1e-6) / (tp + fn + 1e-6)
    
    return iou.item(), dice.item(), precision.item(), recall.item()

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

def validate_one_epoch(loader, model, loss_fn, device):
    model.eval()
    loop = tqdm(loader, leave=False, desc="Validating")
    total_loss = 0.0
    
    all_metrics = {'iou': [], 'dice': [], 'precision': [], 'recall': []}
    
    with torch.no_grad():
        for images, gt_masks in loop:
            images, gt_masks = images.to(device), gt_masks.to(device)
            
            logits_pred = model(images)
            loss = loss_fn(logits_pred, gt_masks)
            total_loss += loss.item()
            
            for i in range(images.size(0)):
                iou, dice, precision, recall = calculate_metrics(logits_pred[i], gt_masks[i])
                all_metrics['iou'].append(iou)
                all_metrics['dice'].append(dice)
                all_metrics['precision'].append(precision)
                all_metrics['recall'].append(recall)

    avg_metrics = {key: np.mean(values) for key, values in all_metrics.items()}
    avg_loss = total_loss / len(loader)
    
    return avg_loss, avg_metrics

# =================================================================================
# 6. 主函数
# =================================================================================
def main():
    print(f"--- Starting Training for DeepLabV3+ with {ENCODER_NAME} ---")
    print(f"Device: {DEVICE}")

    transform = A.Compose([
        A.Resize(IMAGE_SIZE, IMAGE_SIZE),
        A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ToTensorV2(),
    ])

    train_ds = FoodSegDataset(TRAIN_IMG_DIR, TRAIN_MASK_DIR, transform=transform)
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=4, pin_memory=True)
    
    val_ds = FoodSegDataset(VAL_IMG_DIR, VAL_MASK_DIR, transform=transform)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=4, pin_memory=True)

    model = smp.DeepLabV3Plus(
        encoder_name=ENCODER_NAME,
        encoder_weights="imagenet",
        in_channels=3,
        classes=1,
    ).to(DEVICE)
    
    loss_fn = HybridLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, 'max', patience=5, factor=0.2)

    best_iou = -1.0
    best_metrics_report = {}
    patience = 20
    epochs_no_improve = 0

    for epoch in range(NUM_EPOCHS):
        start_time = time.time()
        print(f"\n--- Epoch {epoch+1}/{NUM_EPOCHS} ---")
        
        avg_train_loss = train_one_epoch(train_loader, model, optimizer, loss_fn, DEVICE)
        avg_val_loss, avg_val_metrics = validate_one_epoch(val_loader, model, loss_fn, DEVICE)
        
        current_iou = avg_val_metrics['iou']
        scheduler.step(current_iou)
        
        end_time = time.time()
        
        print(f"Epoch {epoch+1} Summary (took {end_time - start_time:.2f}s):")
        print(f"  - Losses: Train={avg_train_loss:.4f}, Valid={avg_val_loss:.4f}")
        print(f"  - Metrics: IoU={avg_val_metrics['iou']:.4f}, Dice={avg_val_metrics['dice']:.4f}, Precision={avg_val_metrics['precision']:.4f}, Recall={avg_val_metrics['recall']:.4f}")

        if current_iou > best_iou:
            best_iou = current_iou
            best_metrics_report = {
                'epoch': epoch + 1,
                'loss': avg_val_loss,
                **avg_val_metrics
            }
            torch.save(model.state_dict(), MODEL_SAVE_PATH)
            print(f"✨ New best model saved with IoU: {best_iou:.4f}")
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
        print(f"  - IoU:       {best_metrics_report['iou']:.4f} (Primary Metric)")
        print(f"  - Dice:      {best_metrics_report['dice']:.4f}")
        print(f"  - Precision: {best_metrics_report['precision']:.4f}")
        print(f"  - Recall:    {best_metrics_report['recall']:.4f}")
    else:
        print("No best model was saved. Training might have been interrupted or no improvement was seen.")

if __name__ == '__main__':
    # 检查smp库是否已安装
    try:
        import segmentation_models_pytorch
    except ImportError:
        print("错误: 'segmentation_models_pytorch'库未安装。")
        print("请运行 'pip install segmentation-models-pytorch' 来安装它。")
        sys.exit(1)

    if not os.path.isdir(TRAIN_IMG_DIR) or not os.path.isdir(VAL_IMG_DIR):
        print(f"错误: 数据集目录不完整。请检查以下路径是否存在:")
        print(f"  - {TRAIN_IMG_DIR}")
        print(f"  - {VAL_IMG_DIR}")
    else:
        main()
