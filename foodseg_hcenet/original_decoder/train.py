import os
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader
from tqdm import tqdm
import yaml
import logging

import torch.distributed as dist
import torch.multiprocessing as mp
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data.distributed import DistributedSampler

import torchmetrics # Added for evaluation metrics

# Import model and dataset components from the local model.py
from .model import FoodSeg_HCENet, seg_loss_fn, boundary_bce_loss, context_consistency_loss

# --- Minimal Dataset and Transforms (for demonstration if not imported) ---
import numpy as np
from PIL import Image
import albumentations as A
from albumentations.pytorch import ToTensorV2
from torch.utils.data import Dataset
import cv2 # Added for image resizing

class SemanticFoodSegDataset(Dataset):
    def __init__(self, image_dir, mask_dir, transform=None, num_classes=104):
        self.image_dir = image_dir
        self.mask_dir = mask_dir
        self.transform = transform
        self.ids = sorted([os.path.splitext(file)[0] for file in os.listdir(image_dir)])
        self.num_classes = num_classes

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, i):
        idx = self.ids[i]
        img_path = os.path.join(self.image_dir, idx + '.jpg')
        mask_path = os.path.join(self.mask_dir, idx + '.png')

        image = np.array(Image.open(img_path).convert("RGB"))
        mask = np.array(Image.open(mask_path).convert("L"))

        if image.shape[:2] != mask.shape[:2]:
            mask = cv2.resize(mask, (image.shape[1], image.shape[0]), interpolation=cv2.INTER_NEAREST)

        if self.transform:
            augmented = self.transform(image=image, mask=mask)
            image = augmented['image']
            mask = augmented['mask']

        mask[mask >= self.num_classes] = 0 # Handle out-of-bound class IDs
        return image, mask.long()

def get_train_transforms(img_size=512):
    return A.Compose([
        A.Resize(img_size, img_size, interpolation=Image.NEAREST),
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.5),
        A.RandomRotate90(p=0.5),
        A.ColorJitter(p=0.5),
        A.Blur(p=0.5),
        A.RandomBrightnessContrast(p=0.5),
        A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ToTensorV2(),
    ])

def get_val_transforms(img_size=512):
    return A.Compose([
        A.Resize(img_size, img_size, interpolation=Image.NEAREST),
        A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ToTensorV2(),
    ])

# --- End Minimal Dataset and Transforms ---

# Setup DDP functions
def setup(rank, world_size):
    os.environ['MASTER_ADDR'] = 'localhost'
    os.environ['MASTER_PORT'] = '12355' # Use a unique port
    dist.init_process_group(backend="nccl", rank=rank, world_size=world_size)
    torch.cuda.set_device(rank)

def cleanup():
    dist.destroy_process_group()

def is_main_process():
    return not dist.is_initialized() or dist.get_rank() == 0

# Setup logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

def train_one_epoch(model, dataloader, optimizer, device, epoch, config):
    model.train()
    total_loss = 0.0
    # Set epoch for DistributedSampler
    if isinstance(dataloader.sampler, DistributedSampler):
        dataloader.sampler.set_epoch(epoch)

    progress_bar = tqdm(dataloader, desc=f"Epoch {epoch} Training", disable=not is_main_process())
    for images, masks in progress_bar:
        images = images.to(device)
        masks = masks.to(device)

        optimizer.zero_grad()
        outputs = model(images)

        seg_logits = outputs["seg_logits"]
        bdry_logits = outputs["bdry_logits"]
        aux_logits = outputs["aux_logits"]
        edge_map = outputs["edge"]
        gates = outputs["gates"]

        # Calculate losses
        loss_seg = seg_loss_fn(seg_logits, masks, ignore_index=255) # Assuming 255 is ignore_index
        gt_bdry = (masks > 0).float() # Simple binary boundary for demonstration
        loss_bdry = boundary_bce_loss(bdry_logits, gt_bdry)

        loss_ctx_consistency = context_consistency_loss(seg_logits, aux_logits) # Example

        # Total loss (weights are example values, should be tuned)
        total_loss_batch = loss_seg + 0.5 * loss_bdry + 0.2 * loss_ctx_consistency

        total_loss_batch.backward()
        optimizer.step()

        total_loss += total_loss_batch.item()
        progress_bar.set_postfix(loss=f"{total_loss_batch.item():.4f}")

    avg_loss = total_loss / len(dataloader)
    if is_main_process():
        logging.info(f"Epoch {epoch} Training Loss: {avg_loss:.4f}")
    return avg_loss

@torch.no_grad()
def evaluate_metrics(model, dataloader, device, num_classes):
    model.eval()
    jaccard = torchmetrics.JaccardIndex(
        task="multiclass", 
        num_classes=num_classes, 
        ignore_index=0 # Usually background is ignored in mIoU calculation
    ).to(device)
    accuracy_macro = torchmetrics.Accuracy(
        task="multiclass", 
        num_classes=num_classes, 
        ignore_index=0, 
        average='macro'
    ).to(device)
    accuracy_micro = torchmetrics.Accuracy(
        task="multiclass", 
        num_classes=num_classes, 
        ignore_index=0, 
        average='micro'
    ).to(device)
    
    progress_bar = tqdm(dataloader, desc="Evaluating Metrics", disable=not is_main_process()) 
    for images, masks in progress_bar:
        images = images.to(device)
        masks = masks.to(device)
        
        outputs = model(images)
        seg_logits = outputs["seg_logits"]
        
        jaccard.update(seg_logits, masks)
        accuracy_macro.update(seg_logits, masks)
        accuracy_micro.update(seg_logits, masks)

    miou = jaccard.compute()
    macc = accuracy_macro.compute()
    aacc = accuracy_micro.compute()
    
    jaccard.reset()
    accuracy_macro.reset()
    accuracy_micro.reset()
    
    return miou, macc, aacc

def run_training(rank, world_size, config):
    setup(rank, world_size)
    device = f"cuda:{rank}"

    # Initialize model
    model = FoodSeg_HCENet(num_classes=config['num_classes'], 
                           backbone_name=config['backbone_name'], 
                           use_timm=config['use_timm']).to(device)
    model = DDP(model, device_ids=[rank], find_unused_parameters=True)

    # Setup DataLoaders
    train_img_dir = os.path.join(config['data_config']['path'], config['data_config']['train'])
    train_mask_dir = train_img_dir.replace('images', 'masks') # Assuming masks are in 'masks' subdir
    val_img_dir = os.path.join(config['data_config']['path'], config['data_config']['val'])
    val_mask_dir = val_img_dir.replace('images', 'masks')

    train_dataset = SemanticFoodSegDataset(train_img_dir, train_mask_dir, 
                                           transform=get_train_transforms(config['img_size']),
                                           num_classes=config['num_classes'])
    val_dataset = SemanticFoodSegDataset(val_img_dir, val_mask_dir, 
                                         transform=get_val_transforms(config['img_size']),
                                         num_classes=config['num_classes'])

    train_sampler = DistributedSampler(train_dataset, num_replicas=world_size, rank=rank, shuffle=True)
    val_sampler = DistributedSampler(val_dataset, num_replicas=world_size, rank=rank, shuffle=False)

    train_loader = DataLoader(train_dataset, batch_size=config['batch_size_per_gpu'], sampler=train_sampler, num_workers=config['num_workers'], pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=config['batch_size_per_gpu'], sampler=val_sampler, num_workers=config['num_workers'], pin_memory=True)

    # Optimizer and Scheduler
    optimizer = optim.AdamW(model.parameters(), lr=config['learning_rate'] * world_size)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=config['epochs'], eta_min=1e-6)

    best_val_miou = -1.0 # Initialize with a low value for mIoU
    epochs_no_improve = 0
    stop_signal = torch.tensor(0, device=device) # Signal for early stopping across processes

    for epoch in range(1, config['epochs'] + 1):
        config['current_epoch'] = epoch # Pass current epoch for logging in validation
        train_loss = train_one_epoch(model, train_loader, optimizer, device, epoch, config)
        miou, macc, aacc = evaluate_metrics(model, val_loader, device, config['num_classes'])

        if is_main_process():
            logging.info(f"Epoch: {epoch} | Val mIoU: {miou.item():.4f} | Val mAcc: {macc.item():.4f} | Val aAcc: {aacc.item():.4f}")
            if miou > best_val_miou:
                best_val_miou = miou.item()
                epochs_no_improve = 0
                torch.save(model.module.state_dict(), os.path.join(config['save_dir'], 'best_model.pth'))
                logging.info(f"✨ New best model saved with Val mIoU: {best_val_miou:.4f}")
            else:
                epochs_no_improve += 1
                logging.info(f"Epochs without improvement: {epochs_no_improve}/{config['early_stop_patience']}")

            if epochs_no_improve >= config['early_stop_patience']:
                logging.info(f"Early stopping triggered after {epoch} epochs.")
                stop_signal.fill_(1) # Signal other processes to stop
        
        dist.broadcast(stop_signal, src=0) # Broadcast stop signal from main process
        if stop_signal.item() == 1:
            break # Break the loop if stop signal is received

        scheduler.step()

    cleanup()

def main():
    # Load configuration from data.yaml
    with open('data.yaml', 'r') as f:
        data_config = yaml.safe_load(f)

    # --- Training Configuration ---
    config = {
        'epochs': 150,
        'batch_size_per_gpu': 12, # Increased batch size for 96GB VRAM
        'img_size': 512,
        'learning_rate': 1e-4,
        'num_classes': data_config['names'].__len__(), # Get num_classes from data.yaml
        'backbone_name': "swin_large_patch4_window7_224", 
        'use_timm': True, 
        'save_dir': './runs', 
        'num_workers': os.cpu_count() // 2, # Adjust based on CPU cores
        'early_stop_patience': 20, # Early stopping patience
        'data_config': data_config, # Add data_config to the main config
    }

    # Create save directory
    os.makedirs(config['save_dir'], exist_ok=True)

    world_size = torch.cuda.device_count()
    if world_size == 0:
        logging.error("No GPUs found. DDP requires at least one GPU.")
        return

    mp.spawn(run_training, args=(world_size, config), nprocs=world_size, join=True)

if __name__ == '__main__':
    main()
