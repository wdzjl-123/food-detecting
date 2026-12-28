import os
import torch
import torch.optim as optim
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, random_split
from torch.utils.data.distributed import DistributedSampler
from tqdm import tqdm
import logging
from torch.amp import autocast, GradScaler

# --- Local Imports ---
from .model import SwinFusionNet
from .dataset import SemanticFoodSegDataset, get_train_transforms, get_val_transforms, collate_fn
from .loss import SegmentationLoss
from .utils import set_seed, get_optimizer, get_scheduler
from . import config as cfg

# --- DDP Setup ---
def setup(rank, world_size):
    os.environ['MASTER_ADDR'] = 'localhost'
    os.environ['MASTER_PORT'] = '12355' # A free port
    dist.init_process_group("nccl", rank=rank, world_size=world_size)
    torch.cuda.set_device(rank)

def cleanup():
    dist.destroy_process_group()

def is_main_process():
    return not dist.is_initialized() or dist.get_rank() == 0

# --- Evaluation ---
def evaluate(model, dataloader, device, num_classes):
    model.eval()
    total_iou = 0.0
    num_samples = 0
    
    if is_main_process():
        dataloader = tqdm(dataloader, desc="Evaluating", leave=False)

    with torch.no_grad():
        for images, masks, _ in dataloader:
            images, masks = images.to(device), masks.to(device)
            
            with autocast(device_type='cuda', dtype=torch.float16):
                outputs = model(images)
            
            preds = torch.argmax(outputs, dim=1)
            
            # Simple IoU calculation
            for i in range(num_classes):
                pred_inds = (preds == i)
                target_inds = (masks == i)
                intersection = (pred_inds[target_inds]).long().sum().item()
                union = pred_inds.long().sum().item() + target_inds.long().sum().item() - intersection
                if union > 0:
                    total_iou += intersection / union
            num_samples += masks.size(0)

    # Note: In DDP, this is the average mIoU on this rank's subset of data.
    # For a precise global mIoU, results would need to be gathered.
    # This provides a good estimate.
    mean_iou = total_iou / (num_samples * num_classes) if num_samples > 0 else 0
    return mean_iou

# --- Training Loop ---
def train_one_epoch(model, dataloader, loss_fn, optimizer, scaler, device, epoch):
    model.train()
    dataloader.sampler.set_epoch(epoch) # Important for shuffling in DDP
    total_loss = 0.0
    
    progress_bar = tqdm(dataloader, desc=f"Training Epoch {epoch}", disable=not is_main_process())

    for images, masks, _ in progress_bar:
        images, masks = images.to(device), masks.to(device)
        
        optimizer.zero_grad()
        
        with autocast(device_type='cuda', dtype=torch.float16):
            outputs = model(images)
            loss, _ = loss_fn(outputs, masks)
        
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        
        total_loss += loss.item()
        if is_main_process():
            progress_bar.set_postfix(loss=f"{loss.item():.4f}")
        
    avg_loss = total_loss / len(dataloader)
    if is_main_process():
        logging.info(f"Epoch {epoch} Average Train Loss: {avg_loss:.4f}")

# --- Main DDP Runner ---
def run_training(rank, world_size):
    setup(rank, world_size)
    set_seed(cfg.SEED)
    device = torch.device(f"cuda:{rank}")

    if is_main_process():
        logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
        logging.info(f"Starting DDP with {world_size} GPUs.")

    # --- Datasets and Dataloaders ---
    full_dataset = SemanticFoodSegDataset(
        image_dir=os.path.join(cfg.DATASET_PATH, 'train', 'images'),
        mask_dir=os.path.join(cfg.DATASET_PATH, 'train', 'masks'),
        transform=get_train_transforms(img_size=cfg.IMG_SIZE),
        num_classes=cfg.NUM_CLASSES
    )
    
    val_size = int(len(full_dataset) * 0.2)
    train_size = len(full_dataset) - val_size
    train_dataset, val_dataset = random_split(full_dataset, [train_size, val_size])
    
    val_dataset.dataset.transform = get_val_transforms(img_size=cfg.IMG_SIZE)

    train_sampler = DistributedSampler(train_dataset, num_replicas=world_size, rank=rank, shuffle=True)
    val_sampler = DistributedSampler(val_dataset, num_replicas=world_size, rank=rank, shuffle=False)

    train_loader = DataLoader(train_dataset, batch_size=cfg.BATCH_SIZE, sampler=train_sampler, num_workers=cfg.NUM_WORKERS, collate_fn=collate_fn, pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=cfg.BATCH_SIZE, sampler=val_sampler, num_workers=cfg.NUM_WORKERS, collate_fn=collate_fn, pin_memory=True)
    
    if is_main_process():
        logging.info(f"Train samples: {len(train_dataset)}, Validation samples: {len(val_dataset)}")

    # --- Model, Loss, Optimizer, Scheduler ---
    model = SwinFusionNet(cfg.MODEL_CONFIG).to(device)
    model = DDP(model, device_ids=[rank])
    
    loss_fn = SegmentationLoss(num_classes=cfg.NUM_CLASSES, ce_weight=0.6, dice_weight=0.4).to(device)
    optimizer = get_optimizer(model, cfg.OPTIMIZER, cfg.LEARNING_RATE, cfg.WEIGHT_DECAY)
    scheduler = get_scheduler(optimizer, cfg.LR_SCHEDULER, cfg.EPOCHS)
    scaler = GradScaler()

    # --- Training Loop ---
    best_miou = 0.0
    for epoch in range(1, cfg.EPOCHS + 1):
        if is_main_process():
            logging.info(f"--- Epoch {epoch}/{cfg.EPOCHS} ---")
        
        train_one_epoch(model, train_loader, loss_fn, optimizer, scaler, device, epoch)
        
        # Evaluation is done on each process, but only logged by the main process
        miou = evaluate(model, val_loader, device, cfg.NUM_CLASSES)
        
        if is_main_process():
            logging.info(f"Validation mIoU: {miou:.4f}")
            scheduler.step()
            
            if miou > best_miou:
                best_miou = miou
                logging.info(f"✨ New best mIoU: {best_miou:.4f}. Saving model...")
                # Save only the underlying model state, not the DDP wrapper
                torch.save(model.module.state_dict(), 'swin_fusion_net_best.pth')
    
    cleanup()

if __name__ == '__main__':
    world_size = torch.cuda.device_count()
    if world_size > 1:
        mp.spawn(run_training, args=(world_size,), nprocs=world_size, join=True)
    else:
        print("DDP requires at least 2 GPUs. Running in single GPU mode is not supported by this script.")
