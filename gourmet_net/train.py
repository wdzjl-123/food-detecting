import logging
import os

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torchmetrics
import yaml
from torch.cuda.amp import GradScaler, autocast
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.nn.utils import clip_grad_norm_
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler
from tqdm import tqdm

from .dataset import FoodSegDataset, collate_fn, get_train_transforms, get_val_transforms
from .evaluate import evaluate
from .loss import GourmetLoss
from .model import GourmetNet


def setup(rank, world_size):
    os.environ["MASTER_ADDR"] = "localhost"
    os.environ["MASTER_PORT"] = "12355"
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
    for images, targets in progress_bar:
        images = images.to(device)
        targets = [{k: v.to(device) for k, v in t.items()} for t in targets]

        optimizer.zero_grad()
        with autocast():
            predictions = model(images)
            loss_dict = loss_fn(predictions, targets)
            loss = loss_dict["total_loss"]

        scaler.scale(loss).backward()
        clip_grad_norm_(model.parameters(), max_norm=1.0)
        scaler.step(optimizer)
        scaler.update()

        total_loss += loss.item()
        if is_main_process():
            progress_bar.set_postfix(loss=loss.item())

    total_loss_tensor = torch.tensor(total_loss).to(device)
    dist.all_reduce(total_loss_tensor, op=dist.ReduceOp.SUM)
    avg_loss = total_loss_tensor.item() / len(train_loader.dataset)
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

    # Use paths from data_config
    train_img_dir = os.path.join(config["data_config"]["path"], config["data_config"]["train"])
    train_mask_dir = train_img_dir.replace("images", "masks")  # Assuming masks are in 'masks' subfolder
    val_img_dir = os.path.join(config["data_config"]["path"], config["data_config"]["val"])
    val_mask_dir = val_img_dir.replace("images", "masks")  # Assuming masks are in 'masks' subfolder

    train_transform = get_train_transforms(img_size=config["img_size"])
    val_transform = get_val_transforms(img_size=config["img_size"])

    train_dataset = FoodSegDataset(train_img_dir, train_mask_dir, transform=train_transform)
    val_dataset = FoodSegDataset(val_img_dir, val_mask_dir, transform=val_transform)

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

    model = GourmetNet(config["model"]).to(device)

    if os.path.exists(config["save_path"]) and config.get("fine_tune", False):
        if is_main_process():
            logging.info("\nLoading best model weights for fine-tuning...")
        model.load_state_dict(torch.load(config["save_path"], map_location=device, weights_only=True))
        dist.barrier()

    model = DDP(model, device_ids=[rank], find_unused_parameters=True)
    loss_fn = GourmetLoss(config["loss"]).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config["learning_rate"] * world_size)
    scaler = GradScaler()
    scheduler = ReduceLROnPlateau(optimizer, mode="max", factor=0.1, patience=3, verbose=True)

    if is_main_process():
        logging.info("--- GourmetNet DDP Training with AMP & Evaluation ---")
        logging.info(f"Total Batch Size: {config['batch_size_per_gpu'] * world_size}")

    best_miou = 0.0
    epochs_no_improve = 0  # Initialize for early stopping
    early_stop_patience = config["early_stop_patience"]
    stop_signal = torch.tensor(0, device=device)

    for epoch in range(1, config["epochs"] + 1):
        avg_train_loss = train_one_epoch(model, loss_fn, train_loader, optimizer, scaler, device, epoch)

        all_preds, all_gts = evaluate(model, val_loader, device)

        gathered_preds = [None for _ in range(world_size)]
        gathered_gts = [None for _ in range(world_size)]
        dist.all_gather_object(gathered_preds, all_preds)
        dist.all_gather_object(gathered_gts, all_gts)

        if is_main_process():
            final_preds = torch.cat([pred for batch_preds in gathered_preds for pred in batch_preds])
            final_gts = torch.cat([gt for batch_gts in gathered_gts for gt in batch_gts])

            jaccard = torchmetrics.JaccardIndex(
                task="multiclass", num_classes=config["model"]["head"]["num_classes"] + 1
            )
            accuracy = torchmetrics.Accuracy(task="multiclass", num_classes=config["model"]["head"]["num_classes"] + 1)

            miou = jaccard(final_preds, final_gts)
            macc = accuracy(final_preds, final_gts)

            scheduler.step(miou)

            logging.info(f"Epoch {epoch} Summary:")
            logging.info(f"  - Avg Train Loss: {avg_train_loss:.6f}")
            logging.info(f"  - Validation mIoU: {miou:.4f}")
            logging.info(f"  - Validation mAcc: {macc:.4f}")

            if miou > best_miou:
                best_miou = miou
                epochs_no_improve = 0
                torch.save(model.module.state_dict(), config["save_path"])
                logging.info(f"✨ New best model saved with mIoU: {best_miou:.4f}")
            else:
                epochs_no_improve += 1
                logging.info(f"Epochs without improvement: {epochs_no_improve}/{early_stop_patience}")

                if epochs_no_improve >= early_stop_patience:
                    logging.info(f"Early stopping triggered after {epoch} epochs.")
                    stop_signal.fill_(1)

        dist.broadcast(stop_signal, src=0)
        if stop_signal.item() == 1:
            break

    cleanup()


def main():
    world_size = torch.cuda.device_count()
    if world_size == 0:
        print("No GPUs found. Running on CPU is not recommended.")
        return

    # Load data.yaml
    with open("data.yaml") as f:
        data_config = yaml.safe_load(f)

    config = {
        "log_file": "gourmet_net_training.log",
        "save_path": "gourmetnet_best.pth",
        "data_config": data_config,  # Pass the loaded data_config
        "batch_size_per_gpu": 24,
        "img_size": 448,
        "learning_rate": 1e-5,  # Lower learning rate for fine-tuning
        "fine_tune": True,  # Flag to enable fine-tuning from best model
        "epochs": 400,  # Reduced epochs for fine-tuning
        "early_stop_patience": 20,
        "num_workers": 4 * world_size,  # Restore num_workers
        "model": {
            "backbone": {
                "backbone_name": "convnext_base.fb_in22k",
                "pretrained": True,
            },
            "neck": {
                "out_channels": 256,
                "num_bifpn_layers": 3,
            },
            "head": {
                "num_classes": 104,
                "num_queries": 100,
                "num_decoder_layers": 8,  # Increased from 6
            },
        },
        "loss": {
            "cost_class": 2.0,
            "cost_mask": 5.0,
            "cost_dice": 5.0,
            "weights": {"loss_ce": 1.0, "loss_mask": 5.0, "loss_dice": 5.0, "loss_edge": 1.0, "loss_lovasz": 2.0},
            "eos_coef": 0.1,
        },
    }

    mp.spawn(run_training, args=(world_size, config), nprocs=world_size, join=True)


if __name__ == "__main__":
    main()
