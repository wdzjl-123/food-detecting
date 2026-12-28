import logging
import os

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import yaml
from torch import nn
from torch.amp import GradScaler, autocast
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler
from tqdm import tqdm

from .dataset import SemanticFoodSegDataset, get_train_transforms, get_val_transforms

# Assuming model.py and dataset.py are in the same directory
from .model import SwinBiFPNBoundary


def setup(rank, world_size, port="12370"):
    os.environ["MASTER_ADDR"] = "localhost"
    os.environ["MASTER_PORT"] = str(port)
    dist.init_process_group(backend="nccl", rank=rank, world_size=world_size)
    torch.cuda.set_device(rank)


def cleanup():
    dist.destroy_process_group()


def is_main_process():
    return not dist.is_initialized() or dist.get_rank() == 0


def train_one_epoch(model, criterion, train_loader, optimizer, scaler, device, epoch, config):
    model.train()
    total_loss_tracker = 0.0
    sampler = train_loader.sampler
    if isinstance(sampler, DistributedSampler):
        sampler.set_epoch(epoch)

    progress_bar = tqdm(train_loader, desc=f"Training Epoch {epoch}", disable=not is_main_process())
    for images, masks in progress_bar:
        images = images.to(device)
        masks = masks.to(device)
        boundaries = (masks > 0).float()  # Simple way to create boundary target

        optimizer.zero_grad(set_to_none=True)
        with autocast(device_type="cuda", dtype=torch.float16):
            seg_logits, boundary_logits, aux_logits = model(images)

            loss_seg = criterion["seg"](seg_logits, masks)
            loss_aux = criterion["seg"](aux_logits, masks)
            loss_boundary = criterion["boundary"](boundary_logits, boundaries)

            total_loss = (
                loss_seg + config["aux_loss_weight"] * loss_aux + config["boundary_loss_weight"] * loss_boundary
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


@torch.no_grad()
def evaluate(model, dataloader, device, num_classes):
    from torchmetrics import Accuracy, JaccardIndex

    model.eval()
    jaccard = JaccardIndex(task="multiclass", num_classes=num_classes, ignore_index=0).to(device)
    accuracy_macro = Accuracy(task="multiclass", num_classes=num_classes, ignore_index=0, average="macro").to(device)
    accuracy_micro = Accuracy(task="multiclass", num_classes=num_classes, ignore_index=0, average="micro").to(device)

    progress_bar = tqdm(dataloader, desc="Evaluating", disable=not is_main_process())
    for images, masks in progress_bar:
        images = images.to(device)
        masks = masks.to(device)

        seg_logits, _, _ = model(images)
        jaccard.update(seg_logits, masks)
        accuracy_macro.update(seg_logits, masks)
        accuracy_micro.update(seg_logits, masks)

    miou = jaccard.compute().item()
    macc = accuracy_macro.compute().item()
    aacc = accuracy_micro.compute().item()

    jaccard.reset()
    accuracy_macro.reset()
    accuracy_micro.reset()

    return miou, macc, aacc


def run_training(rank, world_size, config, train_dataset, val_dataset):
    setup(rank, world_size, config["port"])
    device = f"cuda:{rank}"

    train_sampler = DistributedSampler(train_dataset, num_replicas=world_size, rank=rank, shuffle=True)
    val_sampler = DistributedSampler(val_dataset, num_replicas=world_size, rank=rank, shuffle=False)

    train_loader = DataLoader(
        train_dataset,
        batch_size=config["batch_size_per_gpu"],
        sampler=train_sampler,
        num_workers=config["num_workers"],
        pin_memory=True,
        drop_last=True,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=config["batch_size_per_gpu"],
        sampler=val_sampler,
        num_workers=config["num_workers"],
        pin_memory=True,
    )

    model = SwinBiFPNBoundary(config).to(device)
    model = DDP(model, device_ids=[rank], find_unused_parameters=True)

    criterion = {
        "seg": nn.CrossEntropyLoss(ignore_index=config.get("ignore_index", 255)),
        "boundary": nn.BCEWithLogitsLoss(),
    }

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=config["learning_rate"] * world_size, weight_decay=config["weight_decay"]
    )
    scheduler = CosineAnnealingLR(optimizer, T_max=config["epochs"], eta_min=config.get("eta_min", 1e-6))
    scaler = GradScaler()

    best_miou = 0.0
    epochs_no_improve = 0

    for epoch in range(1, config["epochs"] + 1):
        train_one_epoch(model, criterion, train_loader, optimizer, scaler, device, epoch, config)
        miou, macc, aacc = evaluate(model, val_loader, device, config["num_classes"])

        if is_main_process():
            logging.info(f"Epoch: {epoch} | Val mIoU: {miou:.4f} | Val mAcc: {macc:.4f} | Val aAcc: {aacc:.4f}")
            scheduler.step()

            if miou > best_miou:
                best_miou = miou
                epochs_no_improve = 0
                torch.save(model.module.state_dict(), config["save_path"])
                logging.info(f"✨ New best model saved with mIoU: {best_miou:.4f} to {config['save_path']}")
            else:
                epochs_no_improve += 1
                logging.info(f"Epochs without improvement: {epochs_no_improve}/{config['early_stop_patience']}")

            if epochs_no_improve >= config["early_stop_patience"]:
                logging.info(f"Early stopping triggered after {epoch} epochs.")
                # Signal other processes to stop
                stop_tensor = torch.tensor(1, device=device)
            else:
                stop_tensor = torch.tensor(0, device=device)
        else:
            stop_tensor = torch.tensor(0, device=device)

        # Broadcast stop signal from main process and check if we should break
        dist.broadcast(stop_tensor, src=0)
        if stop_tensor.item() == 1:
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
        "log_file": "swin_bifpn_boundary.log",
        "save_path": "swin_bifpn_boundary_best.pth",
        "data_config": data_config,
        "num_classes": 104,
        "ignore_index": 255,
        "batch_size_per_gpu": 10,
        "img_size": 512,
        "epochs": 150,
        "early_stop_patience": 25,
        "learning_rate": 1e-4,
        "eta_min": 1e-6,
        "weight_decay": 0.05,
        "aux_loss_weight": 0.4,
        "boundary_loss_weight": 1.0,
        "num_workers": 8,
        "port": 12370,
        # Model specific configs
        "backbone": {
            "backbone_name": "swin_large_patch4_window7_224",
            "pretrained": True,
            "out_indices": (0, 1, 2, 3),
        },
        "bifpn_channels": 256,
        "bifpn_repeats": 4,
        "head_channels": 256,
    }

    # Setup logging
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(levelname)s - %(message)s",
        handlers=[logging.FileHandler(config["log_file"]), logging.StreamHandler()],
    )

    # Create datasets
    try:
        train_img_dir = os.path.join(config["data_config"]["path"], config["data_config"]["train"])
        train_mask_dir = train_img_dir.replace("images", "masks")
        val_img_dir = os.path.join(config["data_config"]["path"], config["data_config"]["val"])
        val_mask_dir = val_img_dir.replace("images", "masks")

        train_dataset = SemanticFoodSegDataset(
            train_img_dir,
            train_mask_dir,
            transform=get_train_transforms(config["img_size"]),
            num_classes=config["num_classes"],
        )
        val_dataset = SemanticFoodSegDataset(
            val_img_dir,
            val_mask_dir,
            transform=get_val_transforms(config["img_size"]),
            num_classes=config["num_classes"],
        )

        logging.info(f"Train dataset size: {len(train_dataset)}, Validation dataset size: {len(val_dataset)}")
    except Exception as e:
        logging.error(
            f"Could not create dataset. Make sure dataset.py exists and data.yaml is configured correctly. Error: {e}"
        )
        return

    mp.spawn(run_training, args=(world_size, config, train_dataset, val_dataset), nprocs=world_size, join=True)


if __name__ == "__main__":
    main()
