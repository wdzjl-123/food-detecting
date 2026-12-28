import logging
import os

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn.functional as F
from torch.amp import GradScaler, autocast
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.optim.lr_scheduler import CosineAnnealingWarmRestarts
from torch.utils.data import DataLoader, random_split
from torch.utils.data.distributed import DistributedSampler
from tqdm import tqdm

from .dataset import SemanticFoodSegDataset, collate_fn, get_train_transforms
from .evaluate import evaluate
from .loss import SegmentationLoss
from .model import SwinBiFPNASPP


def setup(rank, world_size):
    os.environ["MASTER_ADDR"] = "localhost"
    os.environ["MASTER_PORT"] = "12368"
    dist.init_process_group(backend="nccl", rank=rank, world_size=world_size)
    torch.cuda.set_device(rank)


def cleanup():
    dist.destroy_process_group()


def is_main_process():
    return not dist.is_initialized() or dist.get_rank() == 0


def train_one_epoch(model, loss_fn, train_loader, optimizer, scaler, device, epoch, config):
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
            seg_logits, boundary_logits, aux_logits = model(images)

            main_loss, _ = loss_fn(seg_logits, masks)
            aux_loss, _ = loss_fn(aux_logits, masks)
            boundary_loss = F.binary_cross_entropy_with_logits(boundary_logits, boundaries)

            total_loss = (
                main_loss + config["aux_loss_weight"] * aux_loss + config["boundary_loss_weight"] * boundary_loss
            )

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


def run_training(rank, world_size, config):
    if rank == 0:
        logging.basicConfig(
            level=logging.INFO,
            format="%(asctime)s - %(levelname)s - %(message)s",
            handlers=[logging.FileHandler(config["log_file"]), logging.StreamHandler()],
        )

    setup(rank, world_size)
    device = f"cuda:{rank}"

    dataset_root = config["dataset_path"]
    train_img_dir = os.path.join(dataset_root, "train", "img")
    train_mask_dir = os.path.join(dataset_root, "train", "mask")

    # Create a single dataset from the 'train' directory
    full_train_dataset = SemanticFoodSegDataset(
        train_img_dir,
        train_mask_dir,
        transform=get_train_transforms(img_size=config["img_size"]),
        num_classes=config["num_classes"],
    )

    # Split it into train and validation sets
    total_size = len(full_train_dataset)
    val_size = int(total_size * 0.2)  # 20% for validation
    train_size = total_size - val_size
    if is_main_process():
        print(f"Splitting dataset: {train_size} for training, {val_size} for validation.")
    train_dataset, val_dataset = random_split(
        full_train_dataset, [train_size, val_size], generator=torch.Generator().manual_seed(42)
    )  # for reproducibility

    train_sampler = DistributedSampler(train_dataset, num_replicas=world_size, rank=rank, shuffle=True)
    val_sampler = DistributedSampler(val_dataset, num_replicas=world_size, rank=rank, shuffle=False)

    train_loader = DataLoader(
        train_dataset,
        batch_size=config["batch_size_per_gpu"],
        sampler=train_sampler,
        num_workers=config["num_workers"],
        pin_memory=True,
        collate_fn=collate_fn,
        drop_last=True,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=config["batch_size_per_gpu"],
        sampler=val_sampler,
        num_workers=config["num_workers"],
        pin_memory=True,
        collate_fn=collate_fn,
    )

    model = SwinBiFPNASPP(config).to(device)
    model = DDP(model, device_ids=[rank], find_unused_parameters=True)

    loss_fn = SegmentationLoss(num_classes=config["num_classes"], **config["loss_weights"]).to(device)

    best_miou = 0.0
    epochs_no_improve = 0
    stop_signal = torch.tensor(0, device=device)

    # Warmup Stage
    if config["warmup_epochs"] > 0:
        if is_main_process():
            logging.info(f"--- Starting Warmup Stage for {config['warmup_epochs']} epochs ---")
        optimizer = torch.optim.AdamW(
            filter(lambda p: p.requires_grad, model.parameters()),
            lr=config["learning_rate"] * world_size,
            weight_decay=config["weight_decay"],
        )
        scaler = GradScaler()
        for epoch in range(1, config["warmup_epochs"] + 1):
            train_one_epoch(model, loss_fn, train_loader, optimizer, scaler, device, epoch, config)
            if is_main_process():
                logging.info(f"Warmup Epoch {epoch} completed.")

    # Finetune Stage
    if is_main_process():
        logging.info(f"--- Starting Finetune Stage for {config['epochs']} epochs ---")
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=config["finetune_lr"] * world_size, weight_decay=config["weight_decay"]
    )
    scheduler = CosineAnnealingWarmRestarts(
        optimizer,
        T_0=config["scheduler"]["T_0"],
        T_mult=config["scheduler"]["T_mult"],
        eta_min=config["scheduler"]["eta_min"],
    )
    scaler = GradScaler()

    start_epoch = config["warmup_epochs"] + 1
    end_epoch = start_epoch + config["epochs"]

    for epoch in range(start_epoch, end_epoch):
        train_one_epoch(model, loss_fn, train_loader, optimizer, scaler, device, epoch, config)
        miou, macc, aacc = evaluate(model, val_loader, device, config["num_classes"])

        if is_main_process():
            logging.info(
                f"Finetune Epoch: {epoch} | Val mIoU: {miou:.4f} | Val mAcc: {macc:.4f} | Val aAcc: {aacc:.4f}"
            )
            scheduler.step()

            if miou > best_miou:
                best_miou = miou.item()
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

    config = {
        "log_file": "UECFoodPIXCOMPLETE_training.log",
        "save_path": "UECFoodPIXCOMPLETE_best.pth",
        "dataset_path": "/home/ps/深度学习/ultralytics/datasets/UECFOODPIXCOMPLETE/data/UECFoodPIXCOMPLETE",
        "num_classes": 103,  # UECFoodPIX has 103 classes
        "batch_size_per_gpu": 12,
        "img_size": 512,
        "warmup_epochs": 5,
        "epochs": 150,
        "early_stop_patience": 25,
        "learning_rate": 1e-4,
        "finetune_lr": 1e-5,
        "weight_decay": 0.05,
        "aux_loss_weight": 0.4,
        "boundary_loss_weight": 1.0,
        "loss_weights": {"ce_weight": 0.6, "dice_weight": 0.4},
        "scheduler": {"T_0": 15, "T_mult": 2, "eta_min": 1e-6},
        "num_workers": 4,
        "backbone": {
            "backbone_name": "swin_large_patch4_window7_224",
            "pretrained": True,
            "out_indices": (0, 1, 2, 3),
        },
        "sota": {
            "aspp_out_channels": 256,
            "ppm_out_channels": 512,
            "fusion_out_channels": 512,
        },
        "fpn_out_channels": 256,
    }

    mp.spawn(run_training, args=(world_size, config), nprocs=world_size, join=True)


if __name__ == "__main__":
    main()
