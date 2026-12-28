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
from swin_fpn_aspp_ppm.dataset import SemanticFoodSegDataset, collate_fn, get_train_transforms, get_val_transforms
from swin_fpn_aspp_ppm.evaluate import evaluate
from swin_fpn_aspp_ppm.loss import SegmentationLoss

# Import from the new MCBA model file
from .model_mcba import SegformerMCBA


def setup(rank, world_size, port):
    os.environ["MASTER_ADDR"] = "localhost"
    os.environ["MASTER_PORT"] = str(port)
    dist.init_process_group(backend="nccl", rank=rank, world_size=world_size)
    torch.cuda.set_device(rank)


def cleanup():
    dist.destroy_process_group()


def is_main_process():
    return not dist.is_initialized() or dist.get_rank() == 0


def print_trainable_parameters(model):
    """Utility to print the number of trainable parameters."""
    total_params = 0
    trainable_adapter_params = 0
    trainable_decoder_params = 0
    trainable_classifier_params = 0

    if is_main_process():
        print("--- Trainable Parameters --- ")
    for name, param in model.named_parameters():
        total_params += param.numel()
        if param.requires_grad:
            if "adapter" in name:
                trainable_adapter_params += param.numel()
            elif "decoder_head" in name:
                trainable_decoder_params += param.numel()
            elif "classifier" in name:
                trainable_classifier_params += param.numel()
            if is_main_process():
                print(f"  - {name}")

    total_trainable_params = trainable_adapter_params + trainable_decoder_params + trainable_classifier_params

    if is_main_process():
        print(f"Total Model Parameters: {total_params / 1e6:.2f}M")
        print(f"Trainable Adapter Parameters: {trainable_adapter_params / 1e6:.3f}M")
        print(f"Trainable Decoder Head Parameters: {trainable_decoder_params / 1e6:.3f}M")
        print(f"Trainable Classifier Parameters: {trainable_classifier_params / 1e6:.3f}M")
        print(f"Total Trainable Parameters: {total_trainable_params / 1e6:.3f}M")
        print(f"Trainable Ratio: {total_trainable_params / total_params * 100:.4f}%")


def train_one_epoch(model, loss_fn, train_loader, optimizer, scaler, device, epoch):
    model.train()
    total_loss_tracker = 0.0
    sampler = train_loader.sampler
    if isinstance(sampler, DistributedSampler):
        sampler.set_epoch(epoch)

    progress_bar = tqdm(train_loader, desc=f"Training Epoch {epoch}", disable=not is_main_process())
    for images, masks, _, _ in progress_bar:
        images = images.to(device, non_blocking=True)
        masks = masks.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        with autocast(device_type="cuda", dtype=torch.bfloat16):
            logits = model(images)
            loss, _ = loss_fn(logits, masks)

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        total_loss_tracker += loss.item()
        if is_main_process():
            progress_bar.set_postfix(loss=f"{loss.item():.4f}")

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

    model = SegformerMCBA(config).to(device)

    # --- Freeze parameters based on MCBA strategy ---
    # First, freeze all parameters
    for param in model.parameters():
        param.requires_grad = False

    # Then, enable gradients only for adapters, decoder_head, and classifier
    for name, param in model.named_parameters():
        if "adapter" in name or "decoder_head" in name or "classifier" in name:
            param.requires_grad = True

    model = DDP(model, device_ids=[rank], find_unused_parameters=True)

    print_trainable_parameters(model.module)
    trainable_params = filter(lambda p: p.requires_grad, model.parameters())
    optimizer = torch.optim.AdamW(
        trainable_params, lr=config["learning_rate"] * world_size, weight_decay=config["weight_decay"]
    )

    scaler = GradScaler()
    scheduler = CosineAnnealingLR(optimizer, T_max=config["epochs"], eta_min=config["eta_min"])

    loss_fn = SegmentationLoss(num_classes=config["num_classes"], **config["loss_weights"]).to(device)

    best_miou = 0.0
    epochs_no_improve = 0
    stop_signal = torch.tensor(0, device=device)

    for epoch in range(1, config["epochs"] + 1):
        train_one_epoch(model, loss_fn, train_loader, optimizer, scaler, device, epoch)
        miou, macc, aacc = evaluate(model, val_loader, device, config["num_classes"])

        if is_main_process():
            logging.info(f"Epoch: {epoch} | Val mIoU: {miou:.4f} | Val mAcc: {macc:.4f} | Val aAcc: {aacc:.4f}")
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
        "log_file": "mcba_finetune.log",
        "save_path": "mcba_best.pth",
        "data_config": "data.yaml",
        "num_classes": 104,
        "batch_size_per_gpu": 16,  # Can likely use a larger batch size
        "img_size": 512,
        "epochs": 200,
        "early_stop_patience": 25,
        "learning_rate": 5e-3,  # Increased for faster initial learning
        "eta_min": 1e-6,
        "weight_decay": 0.01,
        "loss_weights": {"ce_weight": 0.5, "dice_weight": 0.5, "lovasz_weight": 0.0},
        "num_workers": 4,
        "base_port": 12600,
        "decoder_dim": 256,
        "adapter": {
            "enable": True,
            "boundary_stages": [0, 1],  # Apply BoundaryAdapter to first two stages
            "context_stages": [2, 3],  # Apply ContextAdapter to last two stages
            "boundary_kernel_size": 3,
            "context_reduction_factor": 8,
        },
        "backbone": {
            "name": "b1",  # Using a SegFormer backbone
        },
    }

    data_config_path = config["data_config"]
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
