# train.py
import torch
from torch.utils.data import DataLoader
import albumentations as A
from albumentations.pytorch import ToTensorV2
from tqdm import tqdm

from .dataset import FoodDataset
from .models.snake_model import UNetSnake
from .loss import HybridLoss
from .utils import masks_to_contours

# --- 配置 ---
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
TRAIN_IMG_DIR = "/home/wdzjl/ultralytics/datasets/FoodSeg103_prepared/train/images/"
TRAIN_MASK_DIR = "/home/wdzjl/ultralytics/datasets/FoodSeg103_prepared/train/masks/"
VAL_IMG_DIR = "/home/wdzjl/ultralytics/datasets/FoodSeg103_prepared/validation/images/"
VAL_MASK_DIR = "/home/wdzjl/ultralytics/datasets/FoodSeg103_prepared/validation/masks/"
TEST_IMG_DIR = "/home/wdzjl/ultralytics/datasets/FoodSeg103_prepared/test/images/"
TEST_MASK_DIR = "/home/wdzjl/ultralytics/datasets/FoodSeg103_prepared/test/masks/"
LEARNING_RATE = 1e-5  # 使用一个较小的学习率进行微调
BATCH_SIZE = 4
NUM_EPOCHS = 100
NUM_POINTS = 128

# --- 数据增强 ---
train_transform = A.Compose([
    A.Resize(height=256, width=256),
    A.Rotate(limit=35, p=1.0),
    A.HorizontalFlip(p=0.5),
    A.VerticalFlip(p=0.1), # 增加垂直翻转
    A.RandomCrop(height=224, width=224, p=0.1), # 随机裁剪，裁剪到224x224
    A.Resize(height=256, width=256), # 裁剪后重新缩放回256x256
    A.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1, p=0.1), # 颜色抖动
    A.ElasticTransform(alpha=1, sigma=50, p=0.1), # 弹性变换
    ToTensorV2(),
])
val_transform = A.Compose([
    A.Resize(height=256, width=256),
    ToTensorV2(),
])

def validate_one_epoch(loader, model, loss_fn, device):
    model.eval()
    loop = tqdm(loader, leave=False, desc="Validating")
    total_loss = 0.0
    
    with torch.no_grad():
        for batch_idx, (images, gt_masks) in enumerate(loop):
            images = images.to(device)
            gt_masks = gt_masks.unsqueeze(1).to(device)

            gt_contours = masks_to_contours(gt_masks, NUM_POINTS)
            coarse_mask_pred, final_contour_pred = model(images)

            loss, _, _ = loss_fn(
                coarse_mask_pred, final_contour_pred, gt_masks, gt_contours
            )
            total_loss += loss.item()
            loop.set_postfix(val_loss=loss.item())
            
    return total_loss / len(loader)

def main():
    model = UNetSnake(num_points=NUM_POINTS).to(DEVICE)
    loss_fn = HybridLoss(seg_weight=1.0, snake_weight=0.0001)
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, 'min', patience=10, factor=0.5)

    train_ds = FoodDataset(TRAIN_IMG_DIR, TRAIN_MASK_DIR, transform=train_transform)
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
    
    val_ds = FoodDataset(VAL_IMG_DIR, VAL_MASK_DIR, transform=val_transform)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False)

    test_ds = FoodDataset(TEST_IMG_DIR, TEST_MASK_DIR, transform=val_transform) # 使用与验证集相同的transform
    test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False)

    best_val_loss = float('inf')
    patience = 30 # 早停的耐心值
    epochs_no_improve = 0 # 记录没有改善的epoch数量

    for epoch in range(NUM_EPOCHS):
        print(f"--- Epoch {epoch+1}/{NUM_EPOCHS} ---")
        
        model.train()
        train_loop = tqdm(train_loader, leave=True, desc="Training")
        for batch_idx, (images, gt_masks) in enumerate(train_loop):
            images = images.to(DEVICE)
            gt_masks = gt_masks.unsqueeze(1).to(DEVICE)

            with torch.no_grad():
                gt_contours = masks_to_contours(gt_masks, NUM_POINTS)

            coarse_mask_pred, final_contour_pred = model(images)
            total_loss, loss_seg, loss_snake = loss_fn(
                coarse_mask_pred, final_contour_pred, gt_masks, gt_contours
            )

            optimizer.zero_grad()
            total_loss.backward()
            optimizer.step()

            train_loop.set_postfix(
                total_loss=total_loss.item(),
                seg_loss=loss_seg.item(),
                snake_loss=loss_snake.item()
            )
            
        avg_val_loss = validate_one_epoch(val_loader, model, loss_fn, DEVICE)
        print(f"Epoch {epoch+1} - Avg Validation Loss: {avg_val_loss:.4f}")

        scheduler.step(avg_val_loss) # 学习率调度器更新

        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            torch.save(model.state_dict(), "unet_snake_food_seg_best.pth")
            print(f"✨ New best model saved with validation loss: {best_val_loss:.4f}")
            epochs_no_improve = 0 # 重置计数器
        else:
            epochs_no_improve += 1
            print(f"Validation loss did not improve for {epochs_no_improve} epoch(s).")

        if epochs_no_improve == patience:
            print(f"Early stopping triggered after {epoch+1} epochs. No improvement for {patience} consecutive epochs.")
            break # 提前停止训练

    print("\n--- Training Finished ---")
    print(f"Best validation loss achieved: {best_val_loss:.4f}")
    print("Best model saved to 'unet_snake_food_seg_best.pth'")

    # --- 在测试集上评估 ---
    print("\n--- Evaluating on Test Set ---")
    avg_test_loss = validate_one_epoch(test_loader, model, loss_fn, DEVICE) # 复用 validate_one_epoch
    print(f"Final Average Test Loss: {avg_test_loss:.4f}")

if __name__ == "__main__":
    main()