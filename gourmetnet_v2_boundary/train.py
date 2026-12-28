import os
import sys

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn.functional as F
from torch.amp import GradScaler, autocast
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler
from tqdm import tqdm

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from training_logger import setup_logger

from .dataset import SemanticFoodSegDataset, collate_fn, get_train_transforms, get_val_transforms
from .evaluate import evaluate
from .loss import SegmentationLoss
from .model import GourmetNetV2_Boundary


def setup(rank, world_size):
    os.environ["MASTER_ADDR"] = "localhost"
    os.environ["MASTER_PORT"] = "12359"  # Use a new port to avoid conflicts
    dist.init_process_group(backend="nccl", rank=rank, world_size=world_size)
    torch.cuda.set_device(rank)


def cleanup():
    dist.destroy_process_group()


def is_main_process():
    return not dist.is_initialized() or dist.get_rank() == 0


def train_one_epoch(model, loss_fn, train_loader, optimizer, scaler, device, epoch, config, logger):
    model.train()
    total_loss_tracker = 0.0
    sampler = train_loader.sampler
    if isinstance(sampler, DistributedSampler):
        sampler.set_epoch(epoch)

    progress_bar = tqdm(train_loader, desc=f"Training Epoch {epoch}", disable=not is_main_process())
    for images, masks, boundaries in progress_bar:
        images = images.to(device)
        masks = masks.to(device)
        boundaries = boundaries.to(device)

        optimizer.zero_grad()
        with autocast(device_type="cuda", dtype=torch.bfloat16):
            seg_logits, boundary_logits = model(images)

            seg_loss, _loss_dict = loss_fn(seg_logits, masks)
            boundary_loss = F.binary_cross_entropy_with_logits(boundary_logits, boundaries)

            total_loss = seg_loss + config["boundary_loss_weight"] * boundary_loss

        scaler.scale(total_loss).backward()
        scaler.step(optimizer)
        scaler.update()

        total_loss_tracker += total_loss.item()
        if is_main_process():
            progress_bar.set_postfix(
                total_loss=f"{total_loss.item():.4f}",
                seg_loss=f"{seg_loss.item():.4f}",
                b_loss=f"{boundary_loss.item():.4f}",
            )

    # Aggregate average loss across all processes
    total_loss_tensor = torch.tensor(total_loss_tracker / len(train_loader)).to(device)
    dist.all_reduce(total_loss_tensor, op=dist.ReduceOp.AVG)

    if is_main_process():
        logger.info(f"Epoch {epoch} Average Train Loss: {total_loss_tensor.item():.6f}")

    return total_loss_tensor.item()


def run_training(rank, world_size, config):
    logger = setup_logger(f"gourmetnet_v2_boundary_rank_{rank}")
    setup(rank, world_size)
    device = f"cuda:{rank}"
    num_classes = config.get("num_classes", 104)

    train_transform = get_train_transforms(img_size=config["img_size"])
    val_transform = get_val_transforms(img_size=config["img_size"])

    train_dataset = SemanticFoodSegDataset(
        os.path.join(config["dataset_path"], "train", "images"),
        os.path.join(config["dataset_path"], "train", "masks"),
        transform=train_transform,
        num_classes=num_classes,
    )
    val_dataset = SemanticFoodSegDataset(
        os.path.join(config["dataset_path"], "validation", "images"),
        os.path.join(config["dataset_path"], "validation", "masks"),
        transform=val_transform,
        num_classes=num_classes,
    )

    train_sampler = DistributedSampler(train_dataset, num_replicas=world_size, rank=rank)
    val_sampler = DistributedSampler(val_dataset, num_replicas=world_size, rank=rank, shuffle=False)

    train_loader = DataLoader(
        train_dataset,
        batch_size=config["batch_size_per_gpu"],
        sampler=train_sampler,
        num_workers=config["num_workers"],
        pin_memory=True,
        collate_fn=collate_fn,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=config["batch_size_per_gpu"],
        sampler=val_sampler,
        num_workers=config["num_workers"],
        pin_memory=True,
        collate_fn=collate_fn,
    )

    model = GourmetNetV2_Boundary(config).to(device)
    model = DDP(model, device_ids=[rank], find_unused_parameters=True)

    loss_fn = SegmentationLoss(num_classes=num_classes).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=config["learning_rate"] * world_size, weight_decay=config["weight_decay"]
    )
    scaler = GradScaler()
    scheduler = ReduceLROnPlateau(optimizer, mode="max", factor=0.1, patience=10)

    if is_main_process():
        logger.info("--- GourmetNetV2_Boundary Training ---")
        logger.info(f"Total Batch Size: {config['batch_size_per_gpu'] * world_size}")

    best_miou = 0.0
    epochs_no_improve = 0
    early_stop_patience = config["early_stop_patience"]
    stop_signal = torch.tensor(0, device=device)

    for epoch in range(1, config["epochs"] + 1):
        train_one_epoch(model, loss_fn, train_loader, optimizer, scaler, device, epoch, config, logger)

        miou = evaluate(model, val_loader, device, num_classes)

        if is_main_process():
            logger.info(f"Validation mIoU: {miou:.4f}")
            scheduler.step(miou)

            if miou > best_miou:
                best_miou = miou
                torch.save(model.module.state_dict(), config["save_path"])
                logger.info(f"✨ New best model saved with mIoU: {best_miou:.4f}")
                epochs_no_improve = 0
            else:
                epochs_no_improve += 1
                logger.info(f"Epochs without improvement: {epochs_no_improve}/{early_stop_patience}")

            if epochs_no_improve >= early_stop_patience:
                logger.info(f"Early stopping triggered after {epoch} epochs.")
                stop_signal.fill_(1)

        dist.broadcast(stop_signal, src=0)

        if stop_signal.item() == 1:
            break

    cleanup()


def main():
    world_size = torch.cuda.device_count()
    logger = setup_logger("gourmetnet_v2_boundary_main")
    if world_size == 0:
        logger.error("No GPUs found. This script requires at least one GPU.")
        return

    config = {
        "dataset_path": "/home/ps/深度学习/ultralytics/datasets/FoodSeg103_prepared",
        "save_path": "gourmetnet_v2_boundary_best.pth",
        "batch_size_per_gpu": 32,  # Set for 2x96GB GPUs for a total of 64
        "img_size": 448,
        "learning_rate": 5e-5,
        "weight_decay": 0.05,
        "epochs": 200,
        "early_stop_patience": 25,  # Slightly more patience
        "num_workers": 4,
        "num_classes": 104,
        "boundary_loss_weight": 1.0,  # As requested
        "backbone": {
            "backbone_name": "swin_base_patch4_window7_224",
            "pretrained": True,
            "out_indices": (0, 1, 2, 3),
        },
        "ppm": {
            "out_channels": 512,
        },
        "fpn_out_channels": 256,
    }

    mp.spawn(run_training, args=(world_size, config), nprocs=world_size, join=True)


if __name__ == "__main__":
    main()
