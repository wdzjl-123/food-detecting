import torch.nn as nn
import os
import torch
import torch.optim as optim
from tqdm import tqdm
import numpy as np
import yaml
import logging

# Local imports
import config as cfg  # Import the configuration file
from model import DBCD
from dataset import FoodSeg103Dataset, RandomAugment, get_train_val_loaders
from loss import DBCDLoss
from utils import SegmentationMetrics

# ====================================================================
# 1. Validation Loop
# ====================================================================

def validate(model, val_loader, criterion, metrics_calculator, device):
    model.eval()
    metrics_calculator.reset()
    total_loss = 0

    with torch.no_grad():
        for images, masks, edges in tqdm(val_loader, desc="Validating"):
            images, masks, edges = images.to(device), masks.to(device), edges.to(device)

            seg_logits, boundary_logits, aux_logits = model(images)
            
            loss, loss_components = criterion(seg_logits, boundary_logits, aux_logits, masks, edges)
            total_loss += loss.item()

            preds = torch.argmax(seg_logits, dim=1)
            metrics_calculator.update(masks, preds)

    avg_loss = total_loss / len(val_loader)
    scores = metrics_calculator.get_scores()
    return avg_loss, scores

# ====================================================================
# 2. Main Training Function
# ====================================================================

def train_model():
    # Setup device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logging.info(f"Using device: {device}")

    # Load data.yaml
    with open('/home/ps/深度学习/ultralytics/data.yaml', 'r') as f:
        data_config = yaml.safe_load(f)

    # Dataset and Dataloaders from config
    # Use paths from data_config
    train_img_dir = os.path.join(data_config['path'], data_config['train'])
    train_mask_dir = train_img_dir.replace('images', 'masks') # Assuming masks are in 'masks' subfolder
    val_img_dir = os.path.join(data_config['path'], data_config['val'])
    val_mask_dir = val_img_dir.replace('images', 'masks') # Assuming masks are in 'masks' subfolder

    transform = RandomAugment(size=(cfg.IMG_SIZE, cfg.IMG_SIZE))
    dataset = FoodSeg103Dataset(train_img_dir, train_mask_dir, transform=transform)
    
    train_loader, val_loader = get_train_val_loaders(
        dataset, 
        batch_size=cfg.BATCH_SIZE, 
        num_workers=cfg.NUM_WORKERS,
        k_folds=cfg.K_FOLDS,
        fold_idx=cfg.FOLD_IDX
    )

    # Model from config
    model = DBCD(num_classes=cfg.NUM_CLASSES)

    # Enable DataParallel for multi-GPU training
    if torch.cuda.device_count() > 1:
        logging.info(f"Activating DataParallel for {torch.cuda.device_count()} GPUs.")
        model = nn.DataParallel(model)
    
    model.to(device)

    # Loss, Optimizer, Scheduler from config
    criterion = DBCDLoss(num_classes=cfg.NUM_CLASSES, boundary_weight=cfg.BOUNDARY_WEIGHT)
    optimizer = optim.AdamW(model.parameters(), lr=cfg.LR, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg.EPOCHS, eta_min=1e-6)

    # Metrics from config
    metrics_calculator = SegmentationMetrics(num_classes=cfg.NUM_CLASSES)

    # Training loop
    best_miou = 0.0
    output_dir = os.path.join(cfg.OUTPUT_DIR, f'fold_{cfg.FOLD_IDX}')
    os.makedirs(output_dir, exist_ok=True)
    logging.info(f"Checkpoints will be saved to: {output_dir}")

    for epoch in range(cfg.EPOCHS):
        model.train()
        epoch_loss = 0
        
        progress_bar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{cfg.EPOCHS}")
        for images, masks, edges in progress_bar:
            images, masks, edges = images.to(device), masks.to(device), edges.to(device)

            optimizer.zero_grad() 
            
            seg_logits, boundary_logits, aux_logits = model(images)
            loss, loss_components = criterion(seg_logits, boundary_logits, aux_logits, masks, edges)
            
            # In DataParallel, loss is a tensor with one value per GPU.
            # We need to average them before backpropagation.
            if isinstance(loss, torch.Tensor) and len(loss.shape) > 0:
                loss = loss.mean()

            loss.backward()
            optimizer.step()

            epoch_loss += loss.item()
            progress_bar.set_postfix(loss=loss.item(), lr=scheduler.get_last_lr()[0])

        # Validation
        val_loss, val_scores = validate(model, val_loader, criterion, metrics_calculator, device)
        logging.info(f"\nEpoch {epoch+1} Summary:")
        logging.info(f"  Train Loss: {epoch_loss / len(train_loader):.4f}")
        logging.info(f"  Val Loss: {val_loss:.4f}")
        logging.info(f"  Val mIoU: {val_scores['Mean_IoU']:.4f}")
        logging.info(f"  Val Pixel Acc: {val_scores['Pixel_Accuracy']:.4f}")
        logging.info(f"  Val Mean Acc: {val_scores['Mean_Accuracy']:.4f}") # Added mAcc

        # Save best model
        if val_scores['Mean_IoU'] > best_miou:
            best_miou = val_scores['Mean_IoU']
            # Save the underlying model state_dict when using DataParallel
            state_dict_to_save = model.module.state_dict() if isinstance(model, nn.DataParallel) else model.state_dict()
            torch.save(state_dict_to_save, os.path.join(output_dir, cfg.SAVE_PATH))
            logging.info(f"---> New best model saved with mIoU: {best_miou:.4f}\n")

        scheduler.step()

    logging.info("Training finished.")
    logging.info(f"Best mIoU for fold {cfg.FOLD_IDX}: {best_miou:.4f}")

# ====================================================================
# 3. Main Execution
# ====================================================================

if __name__ == '__main__':
    # Setup logging for main process
    logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s',
                        handlers=[logging.FileHandler(cfg.LOG_FILE), logging.StreamHandler()])
    
    train_model()
