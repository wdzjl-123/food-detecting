import logging
import os

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import yaml
from torch.cuda.amp import GradScaler, autocast
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler
from tqdm import tqdm

from .dataset import SemanticFoodSegDataset, collate_fn, get_train_transforms, get_val_transforms
from .evaluate import evaluate
from .loss import SegmentationLoss
from .model import FPNBaselineModel


def setup(rank, world_size):
    os.environ["MASTER_ADDR"] = "localhost"
    os.environ["MASTER_PORT"] = "12356"  # Use a different port from gourmet_net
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
        with autocast():  # Automatic Mixed Precision
            predictions = model(images)
            loss, _loss_dict = loss_fn(predictions, masks)

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        total_loss += loss.item()
        if is_main_process():
            progress_bar.set_postfix(loss=f"{loss.item():.4f}")

    # Aggregate loss across all processes
    total_loss_tensor = torch.tensor(total_loss).to(device)
    dist.all_reduce(total_loss_tensor, op=dist.ReduceOp.SUM)
    avg_loss = total_loss_tensor.item() / len(train_loader.dataset)

    if is_main_process():
        logging.info(f"Epoch {epoch} Average Train Loss: {avg_loss:.6f}")

    return avg_loss


def run_training(rank, world_size, config):
    if rank == 0:
        logging.basicConfig(
            level=logging.INFO,
            format="%(asctime)s - %(levelname)s - %(message)s",
            handlers=[logging.FileHandler(config["log_file"]), logging.StreamHandler()],
        )

    setup(rank, world_size)
    device = f"cuda:{rank}"
    num_classes = config["model"]["num_classes"]

    # Use paths from data_config
    train_img_dir = os.path.join(config["data_config"]["path"], config["data_config"]["train"])
    train_mask_dir = train_img_dir.replace("images", "masks")  # Assuming masks are in 'masks' subfolder
    val_img_dir = os.path.join(config["data_config"]["path"], config["data_config"]["val"])
    val_mask_dir = val_img_dir.replace("images", "masks")  # Assuming masks are in 'masks' subfolder

    train_transform = get_train_transforms(img_size=config["img_size"])
    val_transform = get_val_transforms(img_size=config["img_size"])

    train_dataset = SemanticFoodSegDataset(
        train_img_dir, train_mask_dir, transform=train_transform, num_classes=num_classes
    )
    val_dataset = SemanticFoodSegDataset(val_img_dir, val_mask_dir, transform=val_transform, num_classes=num_classes)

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

    model = FPNBaselineModel(config["model"]).to(device)
    model = DDP(model, device_ids=[rank])

    loss_fn = SegmentationLoss(num_classes=num_classes).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config["learning_rate"] * world_size)
    scaler = GradScaler()
    scheduler = ReduceLROnPlateau(optimizer, mode="max", factor=0.1, patience=5, verbose=True)

    if is_main_process():
        logging.info("--- FPN Baseline Training ---")
        logging.info(f"Total Batch Size: {config['batch_size_per_gpu'] * world_size}")

    best_miou = 0.0
    epochs_no_improve = 0  # Initialize for early stopping
    stop_signal = torch.tensor(0, device=device)

    for epoch in range(1, config["epochs"] + 1):
        train_one_epoch(model, loss_fn, train_loader, optimizer, scaler, device, epoch)

        miou = evaluate(model, val_loader, device, num_classes)

        if is_main_process():
            logging.info(f"Validation mIoU: {miou:.4f}")
            scheduler.step(miou)

            if miou > best_miou:
                best_miou = miou
                epochs_no_improve = 0
                torch.save(model.module.state_dict(), config["save_path"])
                logging.info(f"✨ New best model saved with mIoU: {best_miou:.4f}")
            else:
                epochs_no_improve += 1
                logging.info(f"Epochs without improvement: {epochs_no_improve}/{config['early_stop_patience']}")

            if epochs_no_improve >= config["early_stop_patience"]:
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

    # Load data.yaml
    with open("data.yaml") as f:
        data_config = yaml.safe_load(f)

    config = {
        "log_file": "fpn_baseline_training.log",
        "save_path": "fpn_baseline_best.pth",
        "data_config": data_config,  # Pass the loaded data_config
        "batch_size_per_gpu": 48,
        "img_size": 448,
        "learning_rate": 1e-4,
        "epochs": 100,
        "early_stop_patience": 20,
        "num_workers": 4,
        "model": {
            "backbone": {
                "backbone_name": "resnet50",
                "pretrained": True,
                "out_indices": (1, 2, 3, 4),
            },
            "fpn_out_channels": 256,
            "num_classes": 104,  # 103 food classes + 1 background
        },
    }

    mp.spawn(run_training, args=(world_size, config), nprocs=world_size, join=True)


if __name__ == "__main__":
    main()
