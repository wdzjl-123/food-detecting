import warnings

warnings.filterwarnings("ignore", category=UserWarning)
import logging
import os

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import yaml
from torch.amp import GradScaler, autocast
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler
from torchmetrics import Accuracy, JaccardIndex
from tqdm import tqdm

from .dataset import SemanticFoodSegDataset, collate_fn, collate_fn_cutmix, get_train_transforms, get_val_transforms
from .loss import BinaryDiceLoss, SegmentationLoss
from .model import SwinFPNASPPPPM


def setup(rank, world_size, port="12363"):
    os.environ["MASTER_ADDR"] = "localhost"
    os.environ["MASTER_PORT"] = str(port)
    dist.init_process_group(backend="nccl", rank=rank, world_size=world_size)
    torch.cuda.set_device(rank)


def cleanup():
    dist.destroy_process_group()


def is_main_process():
    return not dist.is_initialized() or dist.get_rank() == 0


def train_one_epoch(model, loss_fn, boundary_loss_fn, train_loader, optimizer, scaler, device, epoch, config):
    model.train()
    total_loss_tracker = 0.0
    sampler = train_loader.sampler
    if isinstance(sampler, DistributedSampler):
        sampler.set_epoch(epoch)

    accum_steps = config.get("accumulate_steps", 1)
    optimizer.zero_grad()

    progress_bar = tqdm(train_loader, desc=f"Training Epoch {epoch}", disable=not is_main_process())
    for i, (images, masks, boundaries, weight_maps, _) in enumerate(progress_bar):
        images = images.to(device)
        masks = masks.to(device, dtype=torch.long)
        boundaries = boundaries.to(device)
        weight_maps = weight_maps.to(device)

        with autocast(device_type="cuda", dtype=torch.float16):
            seg_logits, boundary_logits, aux_logits = model(images)
            main_loss, _ = loss_fn(seg_logits, masks, weight_maps)
            aux_loss, _ = (
                loss_fn(aux_logits, masks) if aux_logits is not None else (torch.tensor(0.0, device=device), None)
            )
            boundary_loss = (
                boundary_loss_fn(boundary_logits, boundaries)
                if boundary_logits is not None
                else torch.tensor(0.0, device=device)
            )
            total_loss = (
                main_loss + config["aux_loss_weight"] * aux_loss + config["boundary_loss_weight"] * boundary_loss
            )
            total_loss = total_loss / accum_steps

        scaler.scale(total_loss).backward()
        total_loss_tracker += total_loss.item() * accum_steps

        if ((i + 1) % accum_steps == 0) or ((i + 1) == len(train_loader)):
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad()

        if is_main_process():
            progress_bar.set_postfix(loss=f"{total_loss.item() * accum_steps:.4f}")

    avg_loss = total_loss_tracker / len(train_loader)
    if is_main_process():
        logging.info(f"Epoch {epoch} Average Train Loss: {avg_loss:.6f}")

    return avg_loss


def evaluate(model, dataloader, device, num_classes):
    model.eval()
    jaccard = JaccardIndex(task="multiclass", num_classes=num_classes, ignore_index=0).to(device)
    accuracy_mean = Accuracy(task="multiclass", num_classes=num_classes, average="macro", ignore_index=0).to(device)
    accuracy_all = Accuracy(task="multiclass", num_classes=num_classes, average="micro", ignore_index=0).to(device)

    with torch.no_grad():
        for images, masks, _, _, _ in tqdm(dataloader, desc="Evaluating", disable=not is_main_process()):
            images = images.to(device)
            masks = masks.to(device, dtype=torch.long)

            with autocast(device_type="cuda", dtype=torch.float16):
                seg_logits, _, _ = model(images)

            jaccard.update(seg_logits, masks)
            accuracy_mean.update(seg_logits, masks)
            accuracy_all.update(seg_logits, masks)

    miou = jaccard.compute().item()
    macc = accuracy_mean.compute().item()
    aacc = accuracy_all.compute().item()

    jaccard.reset()
    accuracy_mean.reset()
    accuracy_all.reset()

    return miou, macc, aacc


def run_training(rank, world_size, config, train_dataset, val_dataset):
    port = config["base_port"]
    if rank == 0:
        log_file = config["log_file"]
        os.makedirs(os.path.dirname(log_file), exist_ok=True)
        for handler in logging.root.handlers[:]:
            logging.root.removeHandler(handler)
        logging.basicConfig(
            level=logging.INFO,
            format=f"%(asctime)s - RANK:{rank} - %(levelname)s - %(message)s",
            handlers=[logging.FileHandler(log_file), logging.StreamHandler()],
        )

    setup(rank, world_size, port)
    device = f"cuda:{rank}"

    train_sampler = DistributedSampler(train_dataset, num_replicas=world_size, rank=rank, shuffle=True)
    val_sampler = DistributedSampler(val_dataset, num_replicas=world_size, rank=rank, shuffle=False)

    train_loader = DataLoader(
        train_dataset,
        batch_size=config["batch_size_per_gpu"],
        sampler=train_sampler,
        num_workers=config["num_workers"],
        pin_memory=True,
        collate_fn=collate_fn_cutmix,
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

    model = SwinFPNASPPPPM(config).to(device)
    model = DDP(model, device_ids=[rank], find_unused_parameters=True)

    loss_fn = SegmentationLoss(num_classes=config["num_classes"], **config["loss_weights"]).to(device)
    boundary_loss_fn = BinaryDiceLoss().to(device)

    best_miou = 0.0
    epochs_no_improve = 0
    stop_signal = torch.tensor(0, device=device)

    if is_main_process():
        logging.info(f"--- Starting Training for {config['epochs']} epochs with Best HPO Params ---")

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=config["learning_rate"] * world_size, weight_decay=config["weight_decay"]
    )
    scaler = GradScaler()
    scheduler = CosineAnnealingLR(optimizer, T_max=config["epochs"], eta_min=config["eta_min"])

    warmup_epochs = config.get("warmup_epochs", 5)
    base_lr = config["learning_rate"]

    for epoch in range(1, config["epochs"] + 1):
        train_one_epoch(model, loss_fn, boundary_loss_fn, train_loader, optimizer, scaler, device, epoch, config)
        miou, macc, aacc = evaluate(model, val_loader, device, config["num_classes"])

        if is_main_process():
            if epoch <= warmup_epochs:
                current_lr = (base_lr * world_size) * epoch / warmup_epochs
                for param_group in optimizer.param_groups:
                    param_group["lr"] = current_lr
            else:
                scheduler.step()

            current_lr = optimizer.param_groups[0]["lr"]
            logging.info(
                f"Epoch: {epoch} | Val mIoU: {miou:.4f} | Val mAcc: {macc:.4f} | Val aAcc: {aacc:.4f} | LR: {current_lr:.6f}"
            )

            if miou > best_miou:
                best_miou = miou
                epochs_no_improve = 0
                os.makedirs(os.path.dirname(config["save_path"]), exist_ok=True)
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

    # Champion parameters from HPO Trial 22
    config = {
        "log_file": "final_model/final_train.log",
        "save_path": "final_model/final_best.pth",
        "data_config": data_config,
        "num_classes": 104,
        "batch_size_per_gpu": 10,
        "img_size": 640,
        "epochs": 250,
        "early_stop_patience": 30,
        "learning_rate": 1.5231101367790159e-05,
        "eta_min": 1e-7,
        "weight_decay": 0.05,
        "warmup_epochs": 5,
        "accumulate_steps": 1,
        "top_k_ratio": 0.2405341818949447,
        "aux_loss_weight": 0.25088299361642474,
        "boundary_loss_weight": 1.2899251413556092,
        "loss_weights": {"focal_weight": 0.8651049076503582, "lovasz_weight": 1 - 0.8651049076503582},
        "num_workers": 8,
        "base_port": 12365,
        "backbone": {
            "backbone_name": "swin_base_patch4_window7_224",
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

    os.makedirs(os.path.dirname(config["log_file"]), exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - RANK:%(process)d - %(levelname)s - %(message)s",
        handlers=[logging.FileHandler(config["log_file"]), logging.StreamHandler()],
    )

    train_img_dir = os.path.join(config["data_config"]["path"], config["data_config"]["train"])
    train_mask_dir = train_img_dir.replace("images", "masks")
    val_img_dir = os.path.join(config["data_config"]["path"], config["data_config"]["val"])
    val_mask_dir = val_img_dir.replace("images", "masks")

    train_transforms = get_train_transforms(config["img_size"])
    val_transforms = get_val_transforms(config["img_size"])

    train_dataset = SemanticFoodSegDataset(
        train_img_dir, train_mask_dir, transform=train_transforms, num_classes=config["num_classes"]
    )
    val_dataset = SemanticFoodSegDataset(
        val_img_dir, val_mask_dir, transform=val_transforms, num_classes=config["num_classes"]
    )

    logging.info(f"Train dataset size: {len(train_dataset)}, Validation dataset size: {len(val_dataset)}")

    mp.spawn(run_training, args=(world_size, config, train_dataset, val_dataset), nprocs=world_size, join=True)


if __name__ == "__main__":
    main()
