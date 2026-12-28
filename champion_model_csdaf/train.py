import argparse
import logging
import os

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import yaml
from torch.amp import GradScaler, autocast
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.optim.lr_scheduler import CosineAnnealingWarmRestarts
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler
from tqdm import tqdm

from .dataset import SemanticFoodSegDataset, collate_fn, get_train_transforms, get_val_transforms
from .evaluate import evaluate
from .loss import SegmentationLoss
from .model import ChampionModelCSDAF


def ensure_parent_dir(path):
    parent_dir = os.path.dirname(path)
    if parent_dir:
        os.makedirs(parent_dir, exist_ok=True)


def setup(rank, world_size):
    os.environ["MASTER_ADDR"] = "localhost"
    os.environ["MASTER_PORT"] = os.environ.get("CSDAF_MASTER_PORT", "12367")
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
            seg_logits, _, aux_logits = model(images)

            main_loss, _ = loss_fn(seg_logits, masks)
            aux_loss, _ = loss_fn(aux_logits, masks)

            total_loss = main_loss + config["aux_loss_weight"] * aux_loss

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
        ensure_parent_dir(config["log_file"])
        logging.basicConfig(
            level=logging.INFO,
            format="%(asctime)s - %(levelname)s - %(message)s",
            handlers=[logging.FileHandler(config["log_file"]), logging.StreamHandler()],
        )

    os.environ["CSDAF_MASTER_PORT"] = str(config["master_port"])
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

    model = ChampionModelCSDAF(config).to(device)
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
    parser = argparse.ArgumentParser(description="Train ChampionModelCSDAF and its ablations.")
    parser.add_argument("--ablation-mode", choices=["full", "no_csdaf", "spatial_only", "channel_only"], default="full")
    parser.add_argument("--save-path", default=None)
    parser.add_argument("--log-file", default=None)
    parser.add_argument("--img-size", type=int, default=512)
    parser.add_argument("--batch-size", type=int, default=10, help="Batch size per GPU.")
    parser.add_argument("--warmup-epochs", type=int, default=2)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--early-stop-patience", type=int, default=20)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--finetune-lr", type=float, default=1e-5)
    parser.add_argument("--weight-decay", type=float, default=0.05)
    parser.add_argument("--aux-loss-weight", type=float, default=0.4)
    parser.add_argument("--ce-weight", type=float, default=0.6)
    parser.add_argument("--dice-weight", type=float, default=0.4)
    parser.add_argument("--lovasz-weight", type=float, default=0.2)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--master-port", type=int, default=12367)
    parser.add_argument("--backbone-name", default="swin_large_patch4_window7_224")
    args = parser.parse_args()

    world_size = torch.cuda.device_count()
    if world_size == 0:
        print("No GPUs found.")
        return

    with open("data.yaml") as f:
        data_config = yaml.safe_load(f)

    if args.ablation_mode == "full":
        default_log_file = "champion_csdaf_training.log"
        default_save_path = "champion_csdaf_best.pth"
    else:
        default_log_file = f"champion_csdaf_{args.ablation_mode}.log"
        default_save_path = f"champion_csdaf_{args.ablation_mode}.pth"

    config = {
        "log_file": args.log_file or default_log_file,
        "save_path": args.save_path or default_save_path,
        "data_config": data_config,
        "num_classes": 104,
        "ablation_mode": args.ablation_mode,
        "master_port": args.master_port,
        "batch_size_per_gpu": args.batch_size,
        "img_size": args.img_size,
        "warmup_epochs": args.warmup_epochs,
        "epochs": args.epochs,
        "early_stop_patience": args.early_stop_patience,
        "learning_rate": args.learning_rate,
        "finetune_lr": args.finetune_lr,
        "weight_decay": args.weight_decay,
        "aux_loss_weight": args.aux_loss_weight,
        "loss_weights": {
            "ce_weight": args.ce_weight,
            "dice_weight": args.dice_weight,
            "lovasz_weight": args.lovasz_weight,
        },
        "scheduler": {"T_0": 15, "T_mult": 2, "eta_min": 1e-6},
        "num_workers": args.num_workers,
        "backbone": {
            "backbone_name": args.backbone_name,
            "pretrained": True,
            "out_indices": (0, 1, 2, 3),
        },
    }

    ensure_parent_dir(config["log_file"])
    ensure_parent_dir(config["save_path"])

    mp.spawn(run_training, args=(world_size, config), nprocs=world_size, join=True)


if __name__ == "__main__":
    main()
