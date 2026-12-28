# contour2calorie/evaluate_attention_unet.py
import os
import torch
from torch.utils.data import DataLoader
import albumentations as A
from albumentations.pytorch import ToTensorV2
from tqdm import tqdm
from PIL import Image
import numpy as np
import csv

# 将项目根目录添加到Python路径中
import sys
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

# 从新模型文件中导入
from snake_food_segmentation.models.efficient_unet_attention import EfficientUNetAttention

# =================================================================================
# 1. 配置
# =================================================================================
DATA_DIR = "/home/wdzjl/ultralytics/datasets/FoodSeg103_prepared/"
VAL_IMG_DIR = os.path.join(DATA_DIR, "validation/images/")
VAL_MASK_DIR = os.path.join(DATA_DIR, "validation/masks/")

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
BATCH_SIZE = 4
ENCODER_NAME = 'efficientnet_b3'
MODEL_PATH = "/home/wdzjl/ultralytics/efficientnet_b3_unet_attention_best.pth"
IMAGE_SIZE = 256
CSV_FILE = '/home/wdzjl/ultralytics/consolidated_model_performance.csv'

# =================================================================================
# 2. 数据集 (与训练脚本相同)
# =================================================================================
class FoodSegDataset(torch.utils.data.Dataset):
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
# 3. 指标计算函数 (与训练脚本相同)
# =================================================================================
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

# =================================================================================
# 4. 评估函数
# =================================================================================
def evaluate_model(model, loader, device):
    model.eval()
    loop = tqdm(loader, leave=False, desc="Evaluating")
    all_metrics = {'iou': [], 'dice': [], 'precision': [], 'recall': []}
    
    with torch.no_grad():
        for images, gt_masks in loop:
            images, gt_masks = images.to(device), gt_masks.to(device)
            
            logits_pred = model(images)
            pred_masks = torch.sigmoid(logits_pred)

            for i in range(images.size(0)):
                iou, dice, p, r = calculate_metrics(pred_masks[i], gt_masks[i])
                all_metrics['iou'].append(iou)
                all_metrics['dice'].append(dice)
                all_metrics['precision'].append(p)
                all_metrics['recall'].append(r)

    avg_metrics = {key: np.mean(values) for key, values in all_metrics.items()}
    return avg_metrics

# =================================================================================
# 5. 主函数
# =================================================================================
def main():
    print("--- Starting Evaluation for EfficientUNetAttention ---")
    print(f"Model: {MODEL_PATH}")
    print(f"Device: {DEVICE}")

    transform = A.Compose([
        A.Resize(IMAGE_SIZE, IMAGE_SIZE),
        A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ToTensorV2(),
    ])

    val_ds = FoodSegDataset(VAL_IMG_DIR, VAL_MASK_DIR, transform=transform)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=4, pin_memory=True)

    model = EfficientUNetAttention(encoder_name=ENCODER_NAME).to(DEVICE)
    
    try:
        model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
        print("Model weights loaded successfully.")
    except Exception as e:
        print(f"Error loading model weights: {e}")
        return

    avg_metrics = evaluate_model(model, val_loader, DEVICE)

    print("\n--- Evaluation Finished ---")
    print("\n--- Performance on Validation Set ---")
    print(f"  - IoU: {avg_metrics['iou']:.4f}")
    print(f"  - Dice: {avg_metrics['dice']:.4f}")
    print(f"  - Precision: {avg_metrics['precision']:.4f}")
    print(f"  - Recall: {avg_metrics['recall']:.4f}")

    # --- Appending results to CSV ---
    model_name = f"EfficientUNet-Attention ({ENCODER_NAME})"
    
    performance_data = {
        'Model': model_name,
        'IoU': f"{avg_metrics['iou']:.4f}",
        'Dice': f"{avg_metrics['dice']:.4f}",
        'Precision': f"{avg_metrics['precision']:.4f}",
        'Recall': f"{avg_metrics['recall']:.4f}"
    }
    
    file_exists = os.path.isfile(CSV_FILE)
    
    try:
        with open(CSV_FILE, 'a', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=performance_data.keys())
            if not file_exists or os.path.getsize(CSV_FILE) == 0:
                writer.writeheader()
            writer.writerow(performance_data)
        print(f"\n✅ Successfully appended performance to '{CSV_FILE}'")
    except IOError as e:
        print(f"\n❌ Error writing to CSV file: {e}")

if __name__ == '__main__':
    if not os.path.isdir(VAL_IMG_DIR):
        print(f"Error: Validation data directory not found at '{VAL_IMG_DIR}'")
    elif not os.path.isfile(MODEL_PATH):
        print(f"Error: Model file not found at '{MODEL_PATH}'")
    else:
        main()
