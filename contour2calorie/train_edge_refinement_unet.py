# contour2calorie/train_edge_refinement_unet.py
import os

# 将项目根目录添加到Python路径中
import sys
import time

import albumentations as A
import numpy as np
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

# 从我们包含创新模块的新文件中导入模型
from snake_food_segmentation.models.unet_edge_refinement import EfficientUNetEdgeRefinement

# =================================================================================
# 1. 配置
# =================================================================================
# --- 核心参数更新 ---
NUM_CLASSES = 104  # 根据掩码分析结果更新

DATA_DIR = "/home/wdzjl/ultralytics/datasets/FoodSeg103_prepared/"
TRAIN_IMG_DIR = os.path.join(DATA_DIR, "train/images/")
TRAIN_MASK_DIR = os.path.join(DATA_DIR, "train/masks/")
VAL_IMG_DIR = os.path.join(DATA_DIR, "validation/images/")
VAL_MASK_DIR = os.path.join(DATA_DIR, "validation/masks/")

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
LEARNING_RATE = 5e-5
BATCH_SIZE = 4
NUM_EPOCHS = 100
ENCODER_NAME = "efficientnet_b3"
IMAGE_SIZE = 256
# 更新模型保存路径以反映新模型
MODEL_SAVE_PATH = f"{ENCODER_NAME}_unet_erm_multiclass_best.pth"


# =================================================================================
# 2. 数据集 (适配多类别)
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
        img_file = os.path.join(self.images_dir, idx + ".jpg")
        mask_file = os.path.join(self.masks_dir, idx + ".png")

        img_pil = Image.open(img_file).convert("RGB")
        mask_pil = Image.open(mask_file).convert("L")  # 以灰度模式读取

        if img_pil.size != mask_pil.size:
            mask_pil = mask_pil.resize(img_pil.size, Image.NEAREST)

        image = np.array(img_pil)
        mask = np.array(mask_pil)

        # --- 关键修改：不再将mask二值化 ---
        # mask现在是 (H, W) 的形状，值为 0, 1, ..., 103

        if self.transform:
            augmented = self.transform(image=image, mask=mask)
            image = augmented["image"]
            mask = augmented["mask"]

        # --- 关键修改：返回LongTensor类型的mask ---
        return image, mask.long()


# =================================================================================
# 3. 损失与指标函数 (适配多类别)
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

        dice_score = (2.0 * intersection + self.smooth) / (cardinality + self.smooth)
        return 1.0 - dice_score.mean()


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
    """Calculates MIoU for multi-class segmentation."""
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
            if (gt_masks_flat == cls).sum() == 0:
                continue
            iou = 0.0
        else:
            iou = (true_positive.float() / denominator).item()

        iou_per_class.append(iou)

    if not iou_per_class:
        return 0.0

    return np.mean(iou_per_class)


# =================================================================================
# 4. 训练和验证循环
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
# 5. 主函数
# =================================================================================
def main():
    print("--- Starting Training for Multi-Class EfficientUNet with Edge Refinement Module (ERM) ---")
    print(f"Device: {DEVICE}, Encoder: {ENCODER_NAME}, Classes: {NUM_CLASSES}")

    transform = A.Compose(
        [
            A.Resize(IMAGE_SIZE, IMAGE_SIZE),
            A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ToTensorV2(),
        ]
    )

    train_ds = FoodSegDatasetMultiClass(TRAIN_IMG_DIR, TRAIN_MASK_DIR, transform=transform)
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=4, pin_memory=True)

    val_ds = FoodSegDatasetMultiClass(VAL_IMG_DIR, VAL_MASK_DIR, transform=transform)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=4, pin_memory=True)

    # 实例化我们带有创新模块的新模型，并传入类别数
    model = EfficientUNetEdgeRefinement(encoder_name=ENCODER_NAME, num_classes=NUM_CLASSES).to(DEVICE)

    loss_fn = SegmentationLossMultiClass(num_classes=NUM_CLASSES)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=10, eta_min=1e-6)

    best_miou = -1.0
    patience = 20
    epochs_no_improve = 0

    for epoch in range(NUM_EPOCHS):
        start_time = time.time()
        print(f"\n--- Epoch {epoch + 1}/{NUM_EPOCHS} ---")

        avg_train_loss = train_one_epoch(train_loader, model, optimizer, loss_fn, DEVICE)
        avg_val_loss, avg_val_miou = validate_one_epoch(val_loader, model, loss_fn, DEVICE, NUM_CLASSES)

        scheduler.step()

        end_time = time.time()

        print(f"Epoch {epoch + 1} Summary (took {end_time - start_time:.2f}s):")
        print(f"  - Losses: Train={avg_train_loss:.4f}, Valid={avg_val_loss:.4f}")
        print(f"  - Validation MIoU: {avg_val_miou:.4f}")
        print(f"  - Current LR: {optimizer.param_groups[0]['lr']:.6f}")

        if avg_val_miou > best_miou:
            best_miou = avg_val_miou
            torch.save(model.state_dict(), MODEL_SAVE_PATH)
            print(f"✨ New best model saved with MIoU: {best_miou:.4f}")
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1
            print(f"MIoU did not improve for {epochs_no_improve} epoch(s). Best MIoU so far: {best_miou:.4f}")

        if epochs_no_improve >= patience:
            print(f"Early stopping triggered after {epoch + 1} epochs.")
            break

    print("\n--- Training Finished ---")
    print(f"Best model saved to '{MODEL_SAVE_PATH}' with MIoU: {best_miou:.4f}")


if __name__ == "__main__":
    if not os.path.isdir(TRAIN_IMG_DIR) or not os.path.isdir(VAL_IMG_DIR):
        print("Error: Dataset directories are not correctly set up.")
        print(f"  - Checked: {TRAIN_IMG_DIR}")
        print(f"  - Checked: {VAL_IMG_DIR}")
    else:
        main()

# 食物类别列表
FOOD_CATEGORIES = {
    0: "background",
    1: "candy",
    2: "egg tart",
    3: "french fries",
    4: "chocolate",
    5: "biscuit",
    6: "popcorn",
    7: "pudding",
    8: "ice cream",
    9: "cheese butter",
    10: "cake",
    11: "wine",
    12: "milkshake",
    13: "coffee",
    14: "juice",
    15: "milk",
    16: "tea",
    17: "yogurt",
    18: "corn",
    19: "shiitake",
    20: "enoki mushroom",
    21: "oyster mushroom",
    22: "white button mushroom",
    23: "asparagus",
    24: "broccoli",
    25: "cabbage",
    26: "string bean",
    27: "bean sprout",
    28: "lotus root",
    29: "celery",
    30: "lettuce",
    31: "pumpkin",
    32: "cucumber",
    33: "bitter melon",
    34: "green pepper",
    35: "onion",
    36: "potato",
    37: "tomato",
    38: "carrot",
    39: "garlic",
    40: "cauliflower",
    41: "chili",
    42: "eggplant",
    43: "sweet potato",
    44: "pea",
    45: "edamame",
    46: "okra",
    47: "bamboo shoot",
    48: "leek",
    49: "kelp",
    50: "seaweed",
    51: "winter melon",
    52: "tofu",
    53: "pickled vegetables",
    54: "preserved egg",
    55: "egg",
    56: "apple",
    57: "banana",
    58: "orange",
    59: "grape",
    60: "mango",
    61: "cherry",
    62: "strawberry",
    63: "peach",
    64: "watermelon",
    65: "pineapple",
    66: "pear",
    67: "pitaya",
    68: "lemon",
    69: "kiwi",
    70: "hami melon",
    71: "grapefruit",
    72: "avocado",
    73: "sausage",
    74: "meatball",
    75: "braised pork",
    76: "ribs",
    77: "pig feet",
    78: "duck",
    79: "chicken wing",
    80: "chicken feet",
    81: "fish",
    82: "shrimp",
    83: "crab",
    84: "scallop",
    85: "clam",
    86: "beef",
    87: "lamb",
    88: "hot pot",
    89: "sushi",
    90: "pizza",
    91: "hamburger",
    92: "kebab",
    93: "bread",
    94: "bun",
    95: "dumpling",
    96: "wonton",
    97: "pasta",
    98: "noodles",
    99: "rice",
    100: "porridge",
    101: "soup",
    102: "sashimi",
    103: "other",
}
