import os
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler
from tqdm import tqdm
from torch.amp import autocast, GradScaler
from torch.optim.lr_scheduler import ReduceLROnPlateau
import logging
import yaml

# --- Use the new ASPP model ---
from .model import SwinFPNASPP
from .dataset import SemanticFoodSegDataset, get_train_transforms, get_val_transforms, collate_fn
from .loss import SegmentationLoss
from .evaluate import evaluate

def setup(rank, world_size):
    os.environ['MASTER_ADDR'] = 'localhost'
    os.environ['MASTER_PORT'] = '12360' # Use a new port
    dist.init_process_group(backend="nccl", rank=rank, world_size=world_size)
    torch.cuda.set_device(rank)

def cleanup():
    dist.destroy_process_group()

def is_main_process():
    return not dist.is_initialized() or dist.get_rank() == 0

def train_one_epoch(model, loss_fn, train_loader, optimizer, scaler, device, epoch):
    model.train()
    total_loss = 0.0
    sampler = train_loader.sampler
    if isinstance(sampler, DistributedSampler):
        sampler.set_epoch(epoch)

    progress_bar = tqdm(train_loader, desc=f"Training Epoch {epoch}", disable=not is_main_process())
    for images, masks in progress_bar:
        images = images.to(device)
        masks = masks.to(device)

        optimizer.zero_grad()
        with autocast(device_type='cuda', dtype=torch.bfloat16):
            predictions = model(images)
            loss, loss_dict = loss_fn(predictions, masks)

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        total_loss += loss.item()
        if is_main_process():
            progress_bar.set_postfix(loss=f"{loss.item():.4f}")
    
    # Aggregate and calculate average loss
    total_loss_tensor = torch.tensor(total_loss).to(device)
    dist.all_reduce(total_loss_tensor, op=dist.ReduceOp.SUM)
    # Divide by the total number of samples in the dataset
    avg_loss = total_loss_tensor.item() / len(train_loader.sampler)
    
    if is_main_process():
        logging.info(f"Epoch {epoch} Average Train Loss: {avg_loss:.6f}")
    
    return avg_loss

def run_training(rank, world_size, config):
    # --- Setup Logging ---
    if rank == 0:
        log_file = config.get('log_file', 'training.log')
        logging.basicConfig(
            level=logging.INFO,
            format='%(asctime)s - RANK:%(levelname)s - %(message)s',
            handlers=[
                logging.FileHandler(log_file),
                logging.StreamHandler()
            ]
        )

    setup(rank, world_size)
    device = f"cuda:{rank}"
    num_classes = config.get('num_classes', 104)

    # Use paths from data_config
    train_img_dir = os.path.join(config['data_config']['path'], config['data_config']['train'])
    train_mask_dir = train_img_dir.replace('images', 'masks') # Assuming masks are in 'masks' subfolder
    val_img_dir = os.path.join(config['data_config']['path'], config['data_config']['val'])
    val_mask_dir = val_img_dir.replace('images', 'masks') # Assuming masks are in 'masks' subfolder

    train_transform = get_train_transforms(img_size=config['img_size'])
    val_transform = get_val_transforms(img_size=config['img_size'])
    
    train_dataset = SemanticFoodSegDataset(
        train_img_dir, train_mask_dir, 
        transform=train_transform,
        num_classes=num_classes
    )
    val_dataset = SemanticFoodSegDataset(
        val_img_dir, val_mask_dir, 
        transform=val_transform,
        num_classes=num_classes
    )

    train_sampler = DistributedSampler(train_dataset, num_replicas=world_size, rank=rank)
    val_sampler = DistributedSampler(val_dataset, num_replicas=world_size, rank=rank, shuffle=False)

    train_loader = DataLoader(train_dataset, batch_size=config['batch_size_per_gpu'], sampler=train_sampler, num_workers=config['num_workers'], pin_memory=True, collate_fn=collate_fn)
    val_loader = DataLoader(val_dataset, batch_size=config['batch_size_per_gpu'], sampler=val_sampler, num_workers=config['num_workers'], pin_memory=True, collate_fn=collate_fn)

    model = SwinFPNASPP(config).to(device) # Corrected model instantiation
    model = DDP(model, device_ids=[rank])
    
    loss_fn = SegmentationLoss(num_classes=num_classes).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config['learning_rate'] * world_size, weight_decay=config['weight_decay'])
    scaler = GradScaler()
    scheduler = ReduceLROnPlateau(optimizer, mode='max', factor=0.1, patience=10)

    if is_main_process():
        logging.info("--- GourmetNetV2_ASPP Training ---")
        logging.info(f"Total Batch Size: {config['batch_size_per_gpu'] * world_size}")

    best_miou = 0.0
    epochs_no_improve = 0
    early_stop_patience = config['early_stop_patience']
    stop_signal = torch.tensor(0, device=device)

    for epoch in range(1, config['epochs'] + 1):
        train_one_epoch(model, loss_fn, train_loader, optimizer, scaler, device, epoch)
        
        miou = evaluate(model, val_loader, device, num_classes)
        
        if is_main_process():
            logging.info(f"Validation mIoU: {miou:.4f}")
            scheduler.step(miou)

            if miou > best_miou:
                best_miou = miou
                torch.save(model.module.state_dict(), config['save_path'])
                logging.info(f"✨ New best model saved with mIoU: {best_miou:.4f}")
                epochs_no_improve = 0
            else:
                epochs_no_improve += 1
                logging.info(f"Epochs without improvement: {epochs_no_improve}/{early_stop_patience}")

            if epochs_no_improve >= early_stop_patience:
                logging.info(f"Early stopping triggered after {epoch} epochs.")
                stop_signal.fill_(1)
        
        dist.broadcast(stop_signal, src=0)

        if stop_signal.item() == 1:
            break

    cleanup()

def main():
    world_size = torch.cuda.device_count()
    if world_size == 0:
        print("No GPUs found. This script requires at least one GPU.")
        return

    # Load data.yaml
    with open('data.yaml', 'r') as f:
        data_config = yaml.safe_load(f)

    config = {
        'log_file': 'gourmetnet_v2_aspp_training.log',
        'save_path': 'gourmetnet_v2_aspp_best.pth',
        'data_config': data_config, # Pass the loaded data_config
        'batch_size_per_gpu': 32,
        'img_size': 448,
        'learning_rate': 5e-5,
        'weight_decay': 0.05,
        'epochs': 200,
        'early_stop_patience': 20,
        'num_workers': 4,
        'num_classes': 104,
        'backbone': {
            'backbone_name': 'swin_base_patch4_window7_224',
            'pretrained': True,
            'out_indices': (0, 1, 2, 3),
        },
        'aspp': {
            'out_channels': 512,
        },
        'fpn_out_channels': 256,
    }

    mp.spawn(run_training, args=(world_size, config), nprocs=world_size, join=True)

if __name__ == '__main__':
    main()