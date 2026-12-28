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
from tqdm import tqdm

# Import from parent directory modules
from ..dataset import SemanticFoodSegDataset, collate_fn, get_train_transforms, get_val_transforms
from ..evaluate import evaluate
from ..loss import SegmentationLoss

# Import from the new LoRA model file
from .model_lora import SwinFPNASPPPMLoRA


def setup(rank, world_size, port):
    os.environ["MASTER_ADDR"] = "localhost"
    os.environ["MASTER_PORT"] = str(port)
    dist.init_process_group(backend="nccl", rank=rank, world_size=world_size)
    torch.cuda.set_device(rank)


def cleanup():
    dist.destroy_process_group()


def is_main_process():
    return not dist.is_initialized() or dist.get_rank() == 0


def get_parameter_groups(model):
    """Utility to get parameter groups for differential learning rate."""
    total_params = 0
    lora_params = []
    decoder_params = []

    for name, param in model.named_parameters():
        total_params += param.numel()
        if param.requires_grad:
            if "lora_" in name:
                lora_params.append(param)
            else:
                decoder_params.append(param)

    num_lora_params = sum(p.numel() for p in lora_params)
    num_decoder_params = sum(p.numel() for p in decoder_params)
    num_trainable = num_lora_params + num_decoder_params

    if is_main_process():
        print(f"Total Parameters: {total_params / 1e6:.2f}M")
        print(f"Trainable Decoder Parameters: {num_decoder_params / 1e6:.2f}M")
        print(f"Trainable LoRA Parameters: {num_lora_params / 1e6:.3f}M")
        print(f"Total Trainable Parameters: {num_trainable / 1e6:.2f}M")
        print(f"Trainable Ratio: {num_trainable / total_params * 100:.4f}%")

    return lora_params, decoder_params


def train_one_epoch(model, criterions, train_loader, optimizer, scaler, device, epoch, config):
    model.train()
    total_loss_tracker = 0.0
    sampler = train_loader.sampler
    if isinstance(sampler, DistributedSampler):
        sampler.set_epoch(epoch)

    main_loss_fn, aux_loss_fn, boundary_loss_fn = criterions

    progress_bar = tqdm(train_loader, desc=f"Training Epoch {epoch}", disable=not is_main_process())
    for images, masks, boundaries, _ in progress_bar:
        images = images.to(device, non_blocking=True)
        masks = masks.to(device, non_blocking=True)
        boundaries = boundaries.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        with autocast(device_type="cuda", dtype=torch.bfloat16):
            seg_logits, boundary_logits, aux_logits = model(images)
            loss_main, _ = main_loss_fn(seg_logits, masks)
            loss_aux = aux_loss_fn(aux_logits, masks)
            loss_boundary = boundary_loss_fn(boundary_logits, boundaries)
            total_loss = (
                loss_main + config["aux_loss_weight"] * loss_aux + config["boundary_loss_weight"] * loss_boundary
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


def run_training(rank, world_size, config, train_dataset, val_dataset):
    port = config["base_port"]
    if rank == 0:
        log_file = config["log_file"]
        for handler in logging.root.handlers[:]:
            logging.root.removeHandler(handler)
        logging.basicConfig(
            level=logging.INFO,
            format=f"%(asctime)s - RANK:{rank} - %(levelname)s - %(message)s",
            handlers=[logging.FileHandler(log_file), logging.StreamHandler()],
        )

    setup(rank, world_size, port)
    device = f"cuda:{rank}"

    train_loader = DataLoader(
        train_dataset,
        batch_size=config["batch_size_per_gpu"],
        sampler=DistributedSampler(train_dataset, num_replicas=world_size, rank=rank, shuffle=True),
        num_workers=config["num_workers"],
        pin_memory=True,
        collate_fn=collate_fn,
        drop_last=True,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=config["batch_size_per_gpu"],
        sampler=DistributedSampler(val_dataset, num_replicas=world_size, rank=rank, shuffle=False),
        num_workers=config["num_workers"],
        pin_memory=True,
        collate_fn=collate_fn,
    )

    model = SwinFPNASPPPMLoRA(config).to(device)

    if config.get("lora", {}).get("enable", False):
        if is_main_process():
            print("Applying Hybrid Fine-tuning: Freezing backbone (non-LoRA) and enabling decoder/heads...")
        for name, param in model.named_parameters():
            if "backbone" in name and "lora_" not in name:
                param.requires_grad = False
            else:
                param.requires_grad = True

    model = DDP(model, device_ids=[rank], find_unused_parameters=True)

    lora_params, decoder_params = get_parameter_groups(model.module)
    optimizer_params = [
        {"params": decoder_params, "lr": config["learning_rate"] * world_size},
        {"params": lora_params, "lr": config["lora_learning_rate"] * world_size},
    ]
    optimizer = torch.optim.AdamW(optimizer_params, weight_decay=config["weight_decay"])

    scaler = GradScaler()
    # ADDED: Learning Rate Scheduler
    scheduler = CosineAnnealingLR(optimizer, T_max=config["epochs"], eta_min=config["eta_min"])

    main_loss_fn = SegmentationLoss(num_classes=config["num_classes"], **config["loss_weights"]).to(device)
    aux_loss_fn = torch.nn.CrossEntropyLoss(ignore_index=255).to(device)
    boundary_loss_fn = torch.nn.BCEWithLogitsLoss().to(device)
    criterions = (main_loss_fn, aux_loss_fn, boundary_loss_fn)

    best_miou = 0.0
    epochs_no_improve = 0
    stop_signal = torch.tensor(0, device=device)

    for epoch in range(1, config["epochs"] + 1):
        train_one_epoch(model, criterions, train_loader, optimizer, scaler, device, epoch, config)
        miou, macc, aacc = evaluate(model, val_loader, device, config["num_classes"])

        if is_main_process():
            logging.info(f"Epoch: {epoch} | Val mIoU: {miou:.4f} | Val mAcc: {macc:.4f} | Val aAcc: {aacc:.4f}")
            lr_decoder = optimizer.param_groups[0]["lr"]
            lr_lora = optimizer.param_groups[1]["lr"]
            logging.info(f"Current LRs -> Decoder: {lr_decoder:.6f}, LoRA: {lr_lora:.6f}")

            # ADDED: Step the scheduler
            scheduler.step()

            if miou > best_miou:
                best_miou = miou
                epochs_no_improve = 0
                torch.save(model.module.state_dict(), config["save_path"])
                logging.info(f"✨ New best model saved with mIoU: {best_miou:.4f}")
            else:
                epochs_no_improve += 1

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
        print("No GPUs found. Exiting.")
        return

    config = {
        "log_file": "lora_hybrid_finetune.log",
        "save_path": "lora_hybrid_best.pth",
        "data_config": "data.yaml",
        "num_classes": 104,
        "batch_size_per_gpu": 16,
        "img_size": 512,
        "epochs": 150,
        "early_stop_patience": 20,
        "learning_rate": 1e-4,
        "lora_learning_rate": 2e-5,
        "eta_min": 1e-6,
        "weight_decay": 0.05,
        "aux_loss_weight": 0.4,
        "boundary_loss_weight": 0.1,
        "loss_weights": {"ce_weight": 0.5, "dice_weight": 0.5, "lovasz_weight": 0.0},
        "num_workers": 4,
        "base_port": 12500,
        "lora": {"enable": True, "rank": 8, "alpha": 16},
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

    data_config_path = os.path.join(os.path.dirname(__file__), "..", "..", config["data_config"])
    with open(data_config_path) as f:
        data_paths = yaml.safe_load(f)

    base_path = os.getcwd()
    train_img_dir = os.path.join(base_path, data_paths["path"], data_paths["train"])
    train_mask_dir = train_img_dir.replace("images", "masks")
    val_img_dir = os.path.join(base_path, data_paths["path"], data_paths["val"])
    val_mask_dir = val_img_dir.replace("images", "masks")

    train_dataset = SemanticFoodSegDataset(
        train_img_dir,
        train_mask_dir,
        transform=get_train_transforms(config["img_size"]),
        num_classes=config["num_classes"],
    )
    val_dataset = SemanticFoodSegDataset(
        val_img_dir, val_mask_dir, transform=get_val_transforms(config["img_size"]), num_classes=config["num_classes"]
    )

    mp.spawn(run_training, args=(world_size, config, train_dataset, val_dataset), nprocs=world_size, join=True)


if __name__ == "__main__":
    main()
