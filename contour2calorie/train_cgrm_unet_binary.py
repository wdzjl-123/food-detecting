# contour2calorie/train_cgrm_unet_binary.py
import csv
import os

# 将项目根目录添加到Python路径中
import sys
import time

import albumentations as A
import numpy as np
import segmentation_models_pytorch as smp
import torch
import torch.nn.functional as F
from albumentations.pytorch import ToTensorV2
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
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
CSV_FILE = "/home/wdzjl/ultralytics/consolidated_model_performance.csv"

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
LEARNING_RATE = 1e-4
BATCH_SIZE = 4  # 适用于二分类
NUM_EPOCHS = 50  # 减少周期以进行快速验证
ENCODER_NAME = "efficientnet-b3"
IMAGE_SIZE = 256
NUM_CONTOUR_POINTS = 128
K_NEIGHBORS = 8
MODEL_NAME = f"UnetWithCGRM-{ENCODER_NAME}"

MODEL_SAVE_PATH = f"{ENCODER_NAME}_unet_cgrm_binary_best.pth"


# =================================================================================
# 2. 数据集 (二分类)
# =================================================================================
class FoodSegDatasetBinary(Dataset):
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
        img_file = os.path.join(self.images_dir, idx + ".jpg")
        mask_file = os.path.join(self.masks_dir, idx + ".png")

        image_pil = Image.open(img_file).convert("RGB")
        mask_pil = Image.open(mask_file).convert("L")

        # 关键修复：确保掩码和图像的尺寸一致
        if image_pil.size != mask_pil.size:
            mask_pil = mask_pil.resize(image_pil.size, Image.NEAREST)

        image = np.array(image_pil)
        mask = np.array(mask_pil)

        # 二值化掩码 (前景 > 0, 背景 = 0)
        mask[mask > 0] = 1

        if self.transform:
            augmented = self.transform(image=image, mask=mask)
            image = augmented["image"]
            mask = augmented["mask"]

        # 从真值掩码生成轮廓点
        gt_contour = masks_to_contours(mask.unsqueeze(0), self.num_contour_points)
        gt_contour = gt_contour.squeeze(0)

        return image, mask.float(), gt_contour


# =================================================================================
# 3. 损失与指标
# =================================================================================
class CombinedLossBinary(nn.Module):
    def __init__(self, seg_weight=1.0, contour_weight=0.5):
        super().__init__()
        self.seg_weight = seg_weight
        self.contour_weight = contour_weight
        self.bce_loss = nn.BCEWithLogitsLoss()
        self.dice_loss = smp.losses.DiceLoss(mode="binary")
        self.contour_loss = nn.SmoothL1Loss()

    def forward(self, coarse_mask_logits, refined_contour, gt_mask, gt_contour):
        loss_bce = self.bce_loss(coarse_mask_logits, gt_mask.unsqueeze(1))
        loss_dice = self.dice_loss(coarse_mask_logits, gt_mask.unsqueeze(1))
        seg_loss = (0.8 * loss_bce) + (0.2 * loss_dice)
        contour_loss = self.contour_loss(refined_contour, gt_contour)
        total_loss = (self.seg_weight * seg_loss) + (self.contour_weight * contour_loss)
        return total_loss, seg_loss, contour_loss


def calculate_iou(pred_logits, gt_masks):
    pred_masks = torch.sigmoid(pred_logits) > 0.5
    gt_masks = gt_masks.bool()
    intersection = (pred_masks & gt_masks).sum().float()
    union = (pred_masks | gt_masks).sum().float()
    return (intersection + 1e-6) / (union + 1e-6)


# =================================================================================
# 4. 训练/验证循环
# =================================================================================
def train_one_epoch(loader, model, optimizer, loss_fn, device):
    model.train()
    loop = tqdm(loader, leave=True, desc="Training")
    total_loss, total_seg_loss, total_contour_loss = 0.0, 0.0, 0.0

    for images, gt_masks, gt_contours in loop:
        images, gt_masks, gt_contours = images.to(device), gt_masks.to(device), gt_contours.to(device)
        coarse_logits, refined_contour, _ = model(images)
        loss, seg_loss, contour_loss = loss_fn(coarse_logits, refined_contour, gt_masks, gt_contours)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item()
        total_seg_loss += seg_loss.item()
        total_contour_loss += contour_loss.item()
        loop.set_postfix(loss=loss.item())

    return total_loss / len(loader), total_seg_loss / len(loader), total_contour_loss / len(loader)


def validate_one_epoch(loader, model, loss_fn, device):
    model.eval()
    loop = tqdm(loader, leave=False, desc="Validating")
    total_loss, total_iou, total_contour_err = 0.0, 0.0, 0.0

    with torch.no_grad():
        for images, gt_masks, gt_contours in loop:
            images, gt_masks, gt_contours = images.to(device), gt_masks.to(device), gt_contours.to(device)
            coarse_logits, refined_contour, _ = model(images)
            loss, _, _ = loss_fn(coarse_logits, refined_contour, gt_masks, gt_contours)

            total_loss += loss.item()
            total_iou += calculate_iou(coarse_logits.squeeze(1), gt_masks).item()
            total_contour_err += F.l1_loss(refined_contour, gt_contours).item()

    return total_loss / len(loader), total_iou / len(loader), total_contour_err / len(loader)


# =================================================================================
# 5. CSV日志记录
# =================================================================================
def log_to_csv(filename, data):
    file_exists = os.path.isfile(filename)
    with open(filename, "a", newline="") as csvfile:
        writer = csv.writer(csvfile)
        if not file_exists:
            writer.writerow(
                ["Model", "Encoder", "ImageSize", "Val_Loss", "Val_mIoU", "Val_Contour_L1_Error", "Timestamp"]
            )
        writer.writerow(data)


# =================================================================================
# 6. 主函数
# =================================================================================
def main():
    print(f"--- Starting Binary Training for {MODEL_NAME} ---")
    print(f"Device: {DEVICE}, Encoder: {ENCODER_NAME}, Image Size: {IMAGE_SIZE}")

    transform = A.Compose(
        [
            A.Resize(IMAGE_SIZE, IMAGE_SIZE),
            A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ToTensorV2(),
        ]
    )

    train_ds = FoodSegDatasetBinary(TRAIN_IMG_DIR, TRAIN_MASK_DIR, NUM_CONTOUR_POINTS, transform)
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=4, pin_memory=True)

    val_ds = FoodSegDatasetBinary(VAL_IMG_DIR, VAL_MASK_DIR, NUM_CONTOUR_POINTS, transform)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=4, pin_memory=True)

    model = UnetWithCGRM(
        encoder_name=ENCODER_NAME,
        encoder_weights="imagenet",
        num_nodes=NUM_CONTOUR_POINTS,
        k_neighbors=K_NEIGHBORS,
        device=DEVICE,
        num_classes=1,  # 明确指定为二分类
    ).to(DEVICE)

    loss_fn = CombinedLossBinary(seg_weight=1.0, contour_weight=0.5)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, "min", patience=5, factor=0.2)

    best_val_loss = float("inf")

    for epoch in range(NUM_EPOCHS):
        print(f"\n--- Epoch {epoch + 1}/{NUM_EPOCHS} ---")
        train_loss, _, _ = train_one_epoch(train_loader, model, optimizer, loss_fn, DEVICE)
        val_loss, val_iou, val_contour_err = validate_one_epoch(val_loader, model, loss_fn, DEVICE)
        scheduler.step(val_loss)

        print(
            f"Epoch {epoch + 1}: Train Loss={train_loss:.4f}, Val Loss={val_loss:.4f}, Val mIoU={val_iou:.4f}, Val Contour L1={val_contour_err:.4f}"
        )

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), MODEL_SAVE_PATH)
            print(f"✨ New best model saved with validation loss: {best_val_loss:.4f}")

    print("\n--- Training Finished ---")
    print(f"Best model saved to '{MODEL_SAVE_PATH}' with validation loss: {best_val_loss:.4f}")

    # 重新加载最佳模型以获取最终指标
    model.load_state_dict(torch.load(MODEL_SAVE_PATH))
    final_val_loss, final_val_iou, final_val_contour_err = validate_one_epoch(val_loader, model, loss_fn, DEVICE)

    print("\n--- Final Validation Metrics ---")
    print(f"Val Loss: {final_val_loss:.4f}")
    print(f"Val mIoU: {final_val_iou:.4f}")
    print(f"Val Contour L1 Error: {final_val_contour_err:.4f}")

    # 记录到CSV
    log_data = [
        MODEL_NAME,
        ENCODER_NAME,
        IMAGE_SIZE,
        f"{final_val_loss:.4f}",
        f"{final_val_iou:.4f}",
        f"{final_val_contour_err:.4f}",
        time.strftime("%Y-%m-%d %H:%M:%S"),
    ]
    log_to_csv(CSV_FILE, log_data)
    print(f"Results logged to {CSV_FILE}")


if __name__ == "__main__":
    if not os.path.isdir(TRAIN_IMG_DIR) or not os.path.isdir(VAL_IMG_DIR):
        print("Error: Dataset directories not correctly set up.")
    else:
        main()
