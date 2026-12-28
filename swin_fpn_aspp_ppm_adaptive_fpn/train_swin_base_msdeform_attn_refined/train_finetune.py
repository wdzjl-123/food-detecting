import warnings

warnings.filterwarnings("ignore", category=UserWarning)

import os
import random
import numpy as np
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch import nn
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, DistributedSampler
from tqdm import tqdm
from torch.amp import autocast, GradScaler
from torch.optim.lr_scheduler import CosineAnnealingLR
import logging
import yaml
import uuid

from .model import SwinFPNASPPPPM
from .dataset import (
    SemanticFoodSegDataset,
    get_train_transforms,
    get_val_transforms,
    collate_fn_cutmix,
    collate_fn,
)
from .loss import SegmentationLoss, BinaryDiceLoss


def seed_everything(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def setup(rank, world_size, port="12363"):
    os.environ["MASTER_ADDR"] = "localhost"
    os.environ["MASTER_PORT"] = str(port)
    dist.init_process_group(backend="nccl", rank=rank, world_size=world_size)
    torch.cuda.set_device(rank)


def cleanup():
    if dist.is_initialized():
        dist.destroy_process_group()


def is_main_process():
    return not dist.is_initialized() or dist.get_rank() == 0


def build_optimizer(model, config, base_lr):
    decay, no_decay = [], []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if param.ndim <= 1 or name.endswith(".bias") or "norm" in name.lower() or "bn" in name.lower():
            no_decay.append(param)
        else:
            decay.append(param)
    param_groups = [
        {"params": decay, "weight_decay": config.get("weight_decay", 0.05)},
        {"params": no_decay, "weight_decay": 0.0},
    ]
    return torch.optim.AdamW(param_groups, lr=base_lr)


def evaluate(model, dataloader, device, num_classes, config):
    model.eval()
    amp_enabled = config.get("use_amp", True) and device.startswith("cuda")
    ignore_index = config.get("ignore_index", 0)

    confusion = torch.zeros(num_classes, num_classes, device=device)
    correct = torch.zeros(1, device=device)
    total = torch.zeros(1, device=device)

    with torch.no_grad():
        iterator = tqdm(dataloader, desc="Evaluating", disable=not is_main_process())
        for images, masks, _, _, _ in iterator:
            images = images.to(device)
            masks = masks.to(device, dtype=torch.long)

            with autocast(device_type="cuda", dtype=torch.float16, enabled=amp_enabled):
                seg_logits, _, _ = model(images)
            preds = seg_logits.argmax(dim=1)

            masks_flat = masks.view(-1)
            preds_flat = preds.view(-1)

            if ignore_index is not None:
                valid = masks_flat != ignore_index
                masks_flat = masks_flat[valid]
                preds_flat = preds_flat[valid]

            if masks_flat.numel() == 0:
                continue

            correct += (preds_flat == masks_flat).sum()
            total += masks_flat.numel()

            conf = torch.bincount(
                masks_flat * num_classes + preds_flat,
                minlength=num_classes * num_classes,
            )
            confusion += conf.view(num_classes, num_classes)

    if dist.is_initialized():
        dist.all_reduce(confusion)
        dist.all_reduce(correct)
        dist.all_reduce(total)

    gt_totals = confusion.sum(dim=1)
    pred_totals = confusion.sum(dim=0)
    true_pos = confusion.diag()

    valid_mask = torch.ones(num_classes, device=device, dtype=torch.bool)
    if ignore_index is not None:
        valid_mask[ignore_index] = False
    valid_mask &= gt_totals > 0

    if valid_mask.any():
        unions = gt_totals + pred_totals - true_pos
        miou = (true_pos[valid_mask] / unions[valid_mask].clamp_min(1)).mean().item()
        macc = (true_pos[valid_mask] / gt_totals[valid_mask].clamp_min(1)).mean().item()
    else:
        miou = 0.0
        macc = 0.0

    overall_acc = (correct / total.clamp_min(1)).item()
    model.train()
    return miou, macc, overall_acc


def train_one_epoch(model, loss_fn, boundary_loss_fn, train_loader, optimizer, scaler, device, epoch, config):
    model.train()
    amp_enabled = config.get("use_amp", True) and device.startswith("cuda")
    accum_steps = config.get("accumulate_steps", 1)
    grad_clip = config.get("grad_clip_norm", None)

    total_loss_tracker = 0.0
    progress_bar = tqdm(train_loader, desc=f"Training Epoch {epoch}", disable=not is_main_process())

    optimizer.zero_grad()
    for step, (images, masks, boundaries, weight_maps, _) in enumerate(progress_bar, start=1):
        images = images.to(device)
        masks = masks.to(device, dtype=torch.long)
        boundaries = boundaries.to(device)
        weight_maps = weight_maps.to(device)

        with autocast(device_type="cuda", dtype=torch.float16, enabled=amp_enabled):
            seg_logits, boundary_logits, aux_logits = model(images)

            main_loss, _ = loss_fn(seg_logits, masks, weight_maps)

            if aux_logits is not None:
                aux_loss, _ = loss_fn(aux_logits, masks)
            else:
                aux_loss = torch.zeros(1, device=device)

            if boundary_logits is not None:
                boundary_loss = boundary_loss_fn(boundary_logits, boundaries)
            else:
                boundary_loss = torch.zeros(1, device=device)

            total_loss = (
                main_loss
                + config.get("aux_loss_weight", 0.0) * aux_loss
                + config.get("boundary_loss_weight", 0.0) * boundary_loss
            )
            total_loss = total_loss / accum_steps

        scaler.scale(total_loss).backward()
        total_loss_tracker += total_loss.item() * accum_steps

        if step % accum_steps == 0 or step == len(train_loader):
            if grad_clip is not None:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)

            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad()

        if is_main_process():
            progress_bar.set_postfix(loss=f"{total_loss.item() * accum_steps:.4f}")

    avg_loss = total_loss_tracker / len(train_loader)
    if is_main_process():
        logging.info(f"Epoch {epoch} Average Train Loss: {avg_loss:.6f}")
    return avg_loss


def run_training_ddp(rank, world_size, config, train_dataset, val_dataset):
    if rank == 0:
        log_file = config.get("log_file")
        if not logging.root.handlers:
            handlers = [logging.StreamHandler()]
            if log_file:
                os.makedirs(os.path.dirname(log_file), exist_ok=True)
                handlers.insert(0, logging.FileHandler(log_file))
            logging.basicConfig(level=logging.INFO, format=f"%(asctime)s - RANK:{rank} - %(levelname)s - %(message)s", handlers=handlers)

    setup(rank, world_size, config.get("base_port", 12365))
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
        persistent_workers=config.get("persistent_workers", False),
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
    if config.get("use_sync_bn", True):
        model = nn.SyncBatchNorm.convert_sync_batchnorm(model)
    model = DDP(model, device_ids=[rank], find_unused_parameters=False)

    amp_enabled = config.get("use_amp", True)
    scaler = GradScaler(enabled=amp_enabled)

    lr_scale = config.get("lr_scale", world_size)
    base_lr = config["learning_rate"] * lr_scale
    optimizer = build_optimizer(model, config, base_lr)

    warmup_epochs = config.get("warmup_epochs", 5)
    scheduler = CosineAnnealingLR(
        optimizer,
        T_max=max(1, config["epochs"] - warmup_epochs),
        eta_min=config.get("eta_min", 1e-7),
    )

    loss_fn = SegmentationLoss(num_classes=config["num_classes"], **config["loss_weights"]).to(device)
    boundary_loss_fn = BinaryDiceLoss().to(device)

    best_miou = 0.0
    epochs_no_improve = 0

    if is_main_process():
        logging.info(f"--- Starting Training for {config['epochs']} epochs (DDP, world_size={world_size}) ---")

    for epoch in range(1, config["epochs"] + 1):
        train_sampler.set_epoch(epoch)
        train_one_epoch(model, loss_fn, boundary_loss_fn, train_loader, optimizer, scaler, device, epoch, config)

        miou, macc, aacc = evaluate(model, val_loader, device, config["num_classes"], config)

        if epoch <= warmup_epochs:
            current_lr = config["learning_rate"] * lr_scale * epoch / warmup_epochs
            for param_group in optimizer.param_groups:
                param_group["lr"] = current_lr
        else:
            scheduler.step()
            current_lr = optimizer.param_groups[0]["lr"]

        if is_main_process():
            logging.info(
                f"Epoch: {epoch} | Val mIoU: {miou:.4f} | Val mAcc: {macc:.4f} | Val aAcc: {aacc:.4f} | LR: {current_lr:.6f}"
            )
            if miou > best_miou:
                best_miou = miou
                epochs_no_improve = 0
                if config.get("save_path"):
                    os.makedirs(os.path.dirname(config["save_path"]), exist_ok=True)
                    torch.save(model.module.state_dict(), config["save_path"])
                    logging.info(f"✨ New best model saved with mIoU: {best_miou:.4f}")
            else:
                epochs_no_improve += 1
                logging.info(
                    f"Epochs without improvement: {epochs_no_improve}/{config['early_stop_patience']}"
                )
        if dist.is_initialized():
            stop_tensor = torch.tensor([epochs_no_improve >= config["early_stop_patience"]], device=device, dtype=torch.uint8)
            dist.broadcast(stop_tensor, src=0)
            if stop_tensor.item():
                break
        else:
            if epochs_no_improve >= config["early_stop_patience"]:
                break

    if is_main_process() and config.get("result_file"):
        with open(config["result_file"], "w") as f:
            f.write(str(best_miou))

    cleanup()


def run_training_single(config, train_dataset, val_dataset, device):
    train_loader = DataLoader(
        train_dataset,
        batch_size=config["batch_size_per_gpu"],
        shuffle=True,
        num_workers=config["num_workers"],
        pin_memory=device.startswith("cuda"),
        collate_fn=collate_fn_cutmix,
        drop_last=True,
        persistent_workers=config.get("persistent_workers", False),
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=config["batch_size_per_gpu"],
        shuffle=False,
        num_workers=config["num_workers"],
        pin_memory=device.startswith("cuda"),
        collate_fn=collate_fn,
    )

    model = SwinFPNASPPPPM(config).to(device)

    amp_enabled = config.get("use_amp", True) and device.startswith("cuda")
    scaler = GradScaler(enabled=amp_enabled)
    optimizer = build_optimizer(model, config, config["learning_rate"])

    warmup_epochs = config.get("warmup_epochs", 5)
    scheduler = CosineAnnealingLR(
        optimizer,
        T_max=max(1, config["epochs"] - warmup_epochs),
        eta_min=config.get("eta_min", 1e-7),
    )

    loss_fn = SegmentationLoss(num_classes=config["num_classes"], **config["loss_weights"]).to(device)
    boundary_loss_fn = BinaryDiceLoss().to(device)

    best_miou = 0.0
    epochs_no_improve = 0

    logging.info(f"--- Starting Training for {config['epochs']} epochs (single GPU) ---")

    for epoch in range(1, config["epochs"] + 1):
        train_one_epoch(model, loss_fn, boundary_loss_fn, train_loader, optimizer, scaler, device, epoch, config)

        miou, macc, aacc = evaluate(model, val_loader, device, config["num_classes"], config)

        if epoch <= warmup_epochs:
            current_lr = config["learning_rate"] * epoch / warmup_epochs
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
            if config.get("save_path"):
                os.makedirs(os.path.dirname(config["save_path"]), exist_ok=True)
                torch.save(model.state_dict(), config["save_path"])
                logging.info(f"✨ New best model saved with mIoU: {best_miou:.4f}")
        else:
            epochs_no_improve += 1
            logging.info(
                f"Epochs without improvement: {epochs_no_improve}/{config['early_stop_patience']}"
            )

        if epochs_no_improve >= config["early_stop_patience"]:
            logging.info(f"Early stopping triggered after {epoch} epochs.")
            break

    if config.get("result_file"):
        with open(config["result_file"], "w") as f:
            f.write(str(best_miou))

    return best_miou


def run_trial(config):
    seed_everything(config.get("seed", 42))

    available_gpus = torch.cuda.device_count()
    use_ddp = config.get("use_ddp", False) and available_gpus > 1

    with open("data.yaml", "r") as f:
        data_config = yaml.safe_load(f)
    config["data_config"] = data_config

    result_file = f"temp_result_{uuid.uuid4()}.txt"
    config["result_file"] = result_file

    train_img_dir = os.path.join(data_config["path"], data_config["train"])
    val_img_dir = os.path.join(data_config["path"], data_config["val"])
    train_mask_dir = train_img_dir.replace("images", "masks")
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

    if is_main_process():
        logging.info(f"Train dataset size: {len(train_dataset)}, Validation dataset size: {len(val_dataset)}")

    try:
        if use_ddp:
            world_size = min(available_gpus, config.get("world_size", available_gpus))
            mp.spawn(
                run_training_ddp,
                args=(world_size, config, train_dataset, val_dataset),
                nprocs=world_size,
                join=True,
            )
            try:
                with open(result_file, "r") as f:
                    best_miou = float(f.read())
            except (FileNotFoundError, ValueError):
                best_miou = 0.0
        else:
            device = "cuda:0" if available_gpus > 0 else "cpu"
            best_miou = run_training_single(config, train_dataset, val_dataset, device)
    finally:
        if os.path.exists(result_file):
            os.remove(result_file)

    return best_miou


def main():
    config = {
        "log_file": "swin_fpn_aspp_ppm_adaptive_fpn/train_swin_base_msdeform_attn_refined/train.log",
        "save_path": "swin_fpn_aspp_ppm_adaptive_fpn/train_swin_base_msdeform_attn_refined/best_model.pth",
        "num_classes": 104,
        "batch_size_per_gpu": 8,
        "img_size": 640,
        "epochs": 250,
        "early_stop_patience": 30,
        "learning_rate": 1e-5,
        "eta_min": 1e-7,
        "weight_decay": 0.05,
        "warmup_epochs": 5,
        "accumulate_steps": 1,
        "aux_loss_weight": 0.4,
        "boundary_loss_weight": 1.0,
        "loss_weights": {"focal_weight": 0.7, "lovasz_weight": 0.3},
        "num_workers": 8,
        "use_ddp": False,
        "use_amp": True,
        "use_sync_bn": True,
        "grad_clip_norm": 1.0,
        "ignore_index": 0,
        "seed": 42,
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
        "top_k_ratio": 0.2,
        "freeze_backbone_stages": 0,
    }

    for handler in logging.root.handlers[:]:
        logging.root.removeHandler(handler)
    handlers = [logging.StreamHandler()]
    if config.get("log_file"):
        os.makedirs(os.path.dirname(config["log_file"]), exist_ok=True)
        handlers.insert(0, logging.FileHandler(config["log_file"]))
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s", handlers=handlers)

    best_miou = run_trial(config)
    logging.info("--- Training Finished ---")
    logging.info(f"Best validation mIoU from this run: {best_miou:.4f}")


if __name__ == "__main__":
    main()
