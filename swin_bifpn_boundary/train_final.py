import logging
import os

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn.functional as F
import yaml
from torch.amp import GradScaler, autocast
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.optim.lr_scheduler import CosineAnnealingWarmRestarts
from torch.utils.data import ConcatDataset, DataLoader
from torch.utils.data.distributed import DistributedSampler
from tqdm import tqdm

from .dataset import SemanticFoodSegDataset, collate_fn, get_train_transforms
from .loss import SegmentationLoss
from .model import GourmetNetV2_SOTA


def setup(rank, world_size):
    os.environ["MASTER_ADDR"] = "localhost"
    os.environ["MASTER_PORT"] = "12364"  # Use a new port for the final training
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


def run_final_training(rank, world_size, config, full_dataset):
    if rank == 0:
        logging.basicConfig(
            level=logging.INFO,
            format="%(asctime)s - %(levelname)s - %(message)s",
            handlers=[logging.FileHandler(config["log_file"]), logging.StreamHandler()],
        )

    setup(rank, world_size)
    device = f"cuda:{rank}"

    train_sampler = DistributedSampler(full_dataset, num_replicas=world_size, rank=rank, shuffle=True)
    train_loader = DataLoader(
        full_dataset,
        batch_size=config["batch_size_per_gpu"],
        sampler=train_sampler,
        num_workers=config["num_workers"],
        pin_memory=True,
        collate_fn=collate_fn,
        drop_last=True,
    )

    model = GourmetNetV2_SOTA(config).to(device)
    model = DDP(model, device_ids=[rank], find_unused_parameters=True)

    loss_fn = SegmentationLoss(num_classes=config["num_classes"], **config["loss_weights"]).to(device)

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
        logging.info(f"--- Starting Final Finetune Stage for {config['epochs']} epochs ---")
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
        if is_main_process():
            scheduler.step()
            current_lr = optimizer.param_groups[0]["lr"]
            logging.info(f"Finetune Epoch: {epoch} | Learning Rate: {current_lr:.6e}")

    if is_main_process():
        torch.save(model.module.state_dict(), config["save_path"])
        logging.info(f"✨ Final model saved to {config['save_path']}")

    cleanup()


def main():
    world_size = torch.cuda.device_count()
    if world_size == 0:
        print("No GPUs found.")
        return

    with open("data.yaml") as f:
        data_config = yaml.safe_load(f)

    FINAL_EPOCHS = 85

    config = {
        "log_file": "gourmetnet_v2_sota_final_training.log",
        "save_path": "gourmetnet_v2_sota_final.pth",
        "data_config": data_config,
        "num_classes": 104,
        "batch_size_per_gpu": 12,
        "img_size": 512,
        "warmup_epochs": 2,
        "epochs": FINAL_EPOCHS,
        "learning_rate": 1e-4,
        "finetune_lr": 1e-5,
        "weight_decay": 0.05,
        "aux_loss_weight": 0.4,
        "boundary_loss_weight": 1.0,
        "loss_weights": {"ce_weight": 0.5, "dice_weight": 0.2, "lovasz_weight": 0.3},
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

    train_img_dir = os.path.join(config["data_config"]["path"], config["data_config"]["train"])
    train_mask_dir = train_img_dir.replace("images", "masks")
    val_img_dir = os.path.join(config["data_config"]["path"], config["data_config"]["val"])
    val_mask_dir = val_img_dir.replace("images", "masks")

    transforms = get_train_transforms(img_size=config["img_size"])
    train_dataset_part = SemanticFoodSegDataset(
        train_img_dir, train_mask_dir, transform=transforms, num_classes=config["num_classes"]
    )
    val_dataset_part = SemanticFoodSegDataset(
        val_img_dir, val_mask_dir, transform=transforms, num_classes=config["num_classes"]
    )

    full_dataset = ConcatDataset([train_dataset_part, val_dataset_part])
    if is_main_process():
        print(f"Created a full dataset with {len(full_dataset)} images for the final training run.")

    mp.spawn(run_final_training, args=(world_size, config, full_dataset), nprocs=world_size, join=True)


if __name__ == "__main__":
    main()
