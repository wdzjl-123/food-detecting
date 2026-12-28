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
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler
from tqdm import tqdm

from .dataset import SemanticFoodSegDataset, collate_fn, get_train_transforms, get_val_transforms
from .evaluate import evaluate
from .loss import LovaszSoftmax
from .model import SwinBiFPNASPP


def setup(rank, world_size):
    os.environ["MASTER_ADDR"] = "localhost"
    os.environ["MASTER_PORT"] = "12366"  # Port for the Lovasz experiment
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
    for images, masks, _ in progress_bar:
        images = images.to(device)
        masks = masks.to(device)

        optimizer.zero_grad()
        with autocast(device_type="cuda", dtype=torch.bfloat16):
            seg_logits, boundary_logits, aux_logits = model(images)
            probas = F.softmax(seg_logits, dim=1)
            total_loss = loss_fn(probas, masks)
            # Add other outputs to the graph with a factor of 0 to ensure DDP sees them
            if boundary_logits is not None:
                total_loss += boundary_logits.sum() * 0
            if aux_logits is not None:
                total_loss += aux_logits.sum() * 0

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

    train_img_dir = os.path.join(config["data_config"]["path"], config["data_config"]["train"])
    train_mask_dir = train_img_dir.replace("images", "masks")
    val_img_dir = os.path.join(config["data_config"]["path"], config["data_config"]["val"])
    val_mask_dir = val_img_dir.replace("images", "masks")

    train_dataset = SemanticFoodSegDataset(
        train_img_dir,
        train_mask_dir,
        transform=get_train_transforms(img_size=config["img_size"]),
        num_classes=config["num_classes"],
    )
    val_dataset = SemanticFoodSegDataset(
        val_img_dir,
        val_mask_dir,
        transform=get_val_transforms(img_size=config["img_size"]),
        num_classes=config["num_classes"],
    )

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

    if config.get("stage1_weights_path"):
        weights_path = config["stage1_weights_path"]
        if os.path.exists(weights_path):
            if is_main_process():
                logging.info(f"Loading stage 1 weights from {weights_path} for Lovasz fine-tuning...")
            map_location = {"cuda:%d" % 0: "cuda:%d" % rank}
            model.load_state_dict(torch.load(weights_path, map_location=map_location), strict=False)
        else:
            if is_main_process():
                logging.error(f"Stage 1 weights not found at {weights_path}. Starting from scratch.")

    model = DDP(
        model, device_ids=[rank], find_unused_parameters=False
    )  # Set find_unused_parameters to False as we handle it in the loss

    loss_fn = LovaszSoftmax(ignore=0).to(device)

    best_miou = 0.0
    epochs_no_improve = 0
    stop_signal = torch.tensor(0, device=device)

    # Finetune Stage with Lovasz Loss
    if is_main_process():
        logging.info(f"--- Starting Lovasz Finetune Stage for {config['epochs']} epochs ---")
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

    for epoch in range(1, config["epochs"] + 1):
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

    with open("data.yaml") as f:
        data_config = yaml.safe_load(f)

    config = {
        "log_file": "swin_bifpn_aspp_lovasz_training.log",
        "save_path": "swin_bifpn_aspp_lovasz_best.pth",
        "stage1_weights_path": "swin_bifpn_aspp_best.pth",
        "data_config": data_config,
        "num_classes": 104,
        "batch_size_per_gpu": 12,
        "img_size": 512,
        "warmup_epochs": 0,  # No warmup when fine-tuning from a good checkpoint
        "epochs": 50,
        "early_stop_patience": 15,
        "finetune_lr": 1e-6,  # Use a very small learning rate for fine-tuning
        "weight_decay": 0.05,
        "scheduler": {"T_0": 10, "T_mult": 2, "eta_min": 1e-7},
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
