import os
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, Subset, ConcatDataset
from torch.utils.data.distributed import DistributedSampler
from tqdm import tqdm
from torch.amp import autocast, GradScaler
from torch.optim.lr_scheduler import CosineAnnealingWarmRestarts
import logging
import torch.nn.functional as F
import yaml
import numpy as np
from sklearn.model_selection import KFold

# --- Use the new semantic fusion model ---
from .model import SwinFPNASPPPPM_SemanticFusion
from .dataset import SemanticFoodSegDataset, get_train_transforms, get_val_transforms, collate_fn
from .loss import SegmentationLoss
from .evaluate import evaluate

def setup(rank, world_size, port='12363'):
    os.environ['MASTER_ADDR'] = 'localhost'
    os.environ['MASTER_PORT'] = str(port)
    dist.init_process_group(backend="nccl", rank=rank, world_size=world_size)
    torch.cuda.set_device(rank)

def cleanup():
    dist.destroy_process_group()

def is_main_process():
    return not dist.is_initialized() or dist.get_rank() == 0

def train_one_epoch(model, loss_fn, aux_loss_fn, boundary_loss_fn, train_loader, optimizer, scaler, device, epoch, config):
    model.train()
    total_loss_tracker = 0.0
    sampler = train_loader.sampler
    if isinstance(sampler, DistributedSampler):
        sampler.set_epoch(epoch)

    progress_bar = tqdm(train_loader, desc=f"Training Epoch {epoch}", disable=not is_main_process())
    for images, masks, boundaries, _ in progress_bar: # Unpack 4 values, ignore img_paths
        images = images.to(device)
        masks = masks.to(device)
        boundaries = boundaries.to(device)

        optimizer.zero_grad()
        with autocast(device_type='cuda', dtype=torch.bfloat16):
            seg_logits, boundary_logits, aux_logits = model(images)
            
            main_loss, _ = loss_fn(seg_logits, masks) # SegmentationLoss returns (total_loss, loss_dict)
            
            # Auxiliary Loss (CrossEntropyLoss)
            aux_loss = aux_loss_fn(aux_logits, masks) # Assuming num_classes is ignore_index
            
            # Boundary Loss (BCEWithLogitsLoss)
            # Ensure boundaries are float and match logits shape
            boundary_loss = boundary_loss_fn(boundary_logits, boundaries.float())
            
            total_loss = main_loss + config['aux_loss_weight'] * aux_loss + config['boundary_loss_weight'] * boundary_loss

        scaler.scale(total_loss).backward()
        scaler.step(optimizer)
        scaler.update()

        total_loss_tracker += total_loss.item()
        if is_main_process():
            progress_bar.set_postfix(loss=f"{total_loss.item():.4f}")
    
    avg_loss = total_loss_tracker / len(train_loader)
    if is_main_process():
        logging.info(f"Epoch {epoch} Average Train Loss: {avg_loss:.6f}")
    
    return avg_loss

def run_training(rank, world_size, config, train_dataset, val_dataset):
    port = config['base_port'] # Use a single port for non-kfold
    if rank == 0:
        log_file = config['log_file']
        # Clear previous handlers
        for handler in logging.root.handlers[:]:
            logging.root.removeHandler(handler)
        logging.basicConfig(level=logging.INFO, format=f'%(asctime)s - RANK:{rank} - %(levelname)s - %(message)s',
                            handlers=[logging.FileHandler(log_file), logging.StreamHandler()])

    setup(rank, world_size, port)
    device = f"cuda:{rank}"

    train_loader = DataLoader(train_dataset, batch_size=config['batch_size_per_gpu'], sampler=DistributedSampler(train_dataset, num_replicas=world_size, rank=rank, shuffle=True), num_workers=config['num_workers'], pin_memory=True, collate_fn=collate_fn, drop_last=True)
    val_loader = DataLoader(val_dataset, batch_size=config['batch_size_per_gpu'], sampler=DistributedSampler(val_dataset, num_replicas=world_size, rank=rank, shuffle=False), num_workers=config['num_workers'], pin_memory=True, collate_fn=collate_fn)

    model = SwinFPNASPPPPM_SemanticFusion(config).to(device) # Updated model name
    
    # --- Freeze Backbone --- 
    if config.get('freeze_backbone', False):
        if is_main_process():
            logging.info("Freezing backbone parameters...")
        for param in model.backbone.parameters():
            param.requires_grad = False
        if is_main_process():
            trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
            logging.info(f"Trainable parameters after freezing backbone: {trainable_params} ({trainable_params / 1e6:.2f}M)")

    model = DDP(model, device_ids=[rank], find_unused_parameters=True)
    
    loss_fn = SegmentationLoss(num_classes=config['num_classes'], **config['loss_weights']).to(device)
    aux_loss_fn = nn.CrossEntropyLoss(ignore_index=config['num_classes']).to(device)
    boundary_loss_fn = nn.BCEWithLogitsLoss().to(device)
    
    best_miou = 0.0
    epochs_no_improve = 0
    stop_signal = torch.tensor(0, device=device)

    # --- Prepare Optimizer with Differential Learning Rates ---
    # Group parameters: backbone vs. others
    backbone_params = []
    other_params = []
    for name, param in model.named_parameters():
        if param.requires_grad:
            if "backbone" in name:
                backbone_params.append(param)
            else:
                other_params.append(param)

    optimizer_params = [
        {'params': backbone_params, 'lr': config['finetune_lr'] * world_size * 0.1}, # Backbone with 0.1x LR
        {'params': other_params, 'lr': config['finetune_lr'] * world_size} # Other modules with full LR
    ]

    # Warmup Stage
    if config['warmup_epochs'] > 0:
        if is_main_process(): logging.info(f"--- Starting Warmup Stage for {config['warmup_epochs']} epochs ---")
        # For warmup, use the base learning_rate from config
        warmup_optimizer_params = [
            {'params': backbone_params, 'lr': config['learning_rate'] * world_size * 0.1}, 
            {'params': other_params, 'lr': config['learning_rate'] * world_size} 
        ]
        optimizer = torch.optim.AdamW(warmup_optimizer_params, weight_decay=config['weight_decay'])
        scaler = GradScaler()
        for epoch in range(1, config['warmup_epochs'] + 1):
            train_one_epoch(model, loss_fn, aux_loss_fn, boundary_loss_fn, train_loader, optimizer, scaler, device, epoch, config)
            if is_main_process(): logging.info(f"Warmup Epoch {epoch} completed.")

    # Finetune Stage
    if is_main_process(): logging.info(f"--- Starting Finetune Stage for {config['epochs']} epochs ---")
    optimizer = torch.optim.AdamW(optimizer_params, weight_decay=config['weight_decay'])
    scheduler = CosineAnnealingWarmRestarts(optimizer, T_0=config['scheduler']['T_0'], T_mult=config['scheduler']['T_mult'], eta_min=config['scheduler']['eta_min'])
    scaler = GradScaler()

    start_epoch = config['warmup_epochs'] + 1
    end_epoch = start_epoch + config['epochs']

    for epoch in range(start_epoch, end_epoch):
        train_one_epoch(model, loss_fn, aux_loss_fn, boundary_loss_fn, train_loader, optimizer, scaler, device, epoch, config)
        miou, macc, aacc = evaluate(model, val_loader, device, config['num_classes'])
        
        if is_main_process():
            logging.info(f"Finetune Epoch: {epoch} | Val mIoU: {miou:.4f} | Val mAcc: {macc:.4f} | Val aAcc: {aacc:.4f}")
            scheduler.step()

            if miou > best_miou:
                best_miou = miou.item()
                epochs_no_improve = 0
                torch.save(model.module.state_dict(), config['save_path'])
                logging.info(f"✨ New best model saved with mIoU: {best_miou:.4f}")
            else:
                epochs_no_improve += 1
                logging.info(f"Epochs without improvement: {epochs_no_improve}/{config['early_stop_patience']}")

            if epochs_no_improve >= config['early_stop_patience']:
                logging.info(f"Early stopping triggered after {epoch} epochs.")
                stop_signal.fill_(1)
        
        dist.broadcast(stop_signal, src=0)
        if stop_signal.item() == 1:
            break

    cleanup()

def main():
    world_size = torch.cuda.device_count()
    if world_size == 0:
        print("No GPUs found.")
        return

    with open('data.yaml', 'r') as f:
        data_config = yaml.safe_load(f)

    config = {
        'log_file': 'gourmetnet_v2_sota_training.log',
        'save_path': 'gourmetnet_v2_sota_best.pth',
        'data_config': data_config,
        'num_classes': 104,
        'batch_size_per_gpu': 12,
        'img_size': 512,
        'warmup_epochs': 2,
        'epochs': 100,
        'early_stop_patience': 20,
        'learning_rate': 1e-4,
        'finetune_lr': 1e-5,
        'weight_decay': 0.05,
        'aux_loss_weight': 0.4,
        'boundary_loss_weight': 1.0,
        'loss_weights': {'ce_weight': 0.5, 'dice_weight': 0.2, 'lovasz_weight': 0.3},
        'scheduler': {'T_0': 15, 'T_mult': 2, 'eta_min': 1e-6},
        'num_workers': 4, # Changed from 0 to 4
        'base_port': 12363,
        'backbone': {
            'backbone_name': 'swin_large_patch4_window7_224',
            'pretrained': True,
            'out_indices': (0, 1, 2, 3),
        },
        'sota': {
            'aspp_out_channels': 256,
            'ppm_out_channels': 512,
            'fusion_out_channels': 512,
        },
        'fpn_out_channels': 256,
        'freeze_backbone': True, # Added option to freeze backbone
    }

    # --- Create the full dataset for K-Fold ---
    train_img_dir = os.path.join(config['data_config']['path'], config['data_config']['train'])
    train_mask_dir = train_img_dir.replace('images', 'masks')
    val_img_dir = os.path.join(config['data_config']['path'], config['data_config']['val'])
    val_mask_dir = val_img_dir.replace('images', 'masks')

    # Use same transforms for both parts of the concatenated dataset
    transforms = get_train_transforms(img_size=config['img_size'])
    train_dataset = SemanticFoodSegDataset(train_img_dir, train_mask_dir, transform=transforms, num_classes=config['num_classes'])
    val_dataset = SemanticFoodSegDataset(val_img_dir, val_mask_dir, transform=transforms, num_classes=config['num_classes'])
    
    # Removed KFold cross-validation part
    mp.spawn(run_training, args=(world_size, config, train_dataset, val_dataset), nprocs=world_size, join=True)

if __name__ == '__main__':
    main())