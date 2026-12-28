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
from .loss import XHeadLoss
from .model import XHeadModel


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
    seg_loss_tracker = 0.0
    bnd_loss_tracker = 0.0
    aux_loss_tracker = 0.0
    scale_entropy_loss_tracker = 0.0
    proto_pull_loss_tracker = 0.0
    proto_push_loss_tracker = 0.0

    sampler = train_loader.sampler
    if isinstance(sampler, DistributedSampler):
        sampler.set_epoch(epoch)

    progress_bar = tqdm(train_loader, desc=f"Training Epoch {epoch}", disable=not is_main_process())
    for images, masks, boundaries, img_paths in progress_bar:  # Unpack 4 values
        images = images.to(device)
        masks = masks.to(device)
        boundaries = boundaries.to(device)  # Move boundaries to device
        # img_paths are not tensors, no need to move to device

        optimizer.zero_grad()
        with autocast(device_type="cuda", dtype=torch.bfloat16):
            seg_logits, boundary_logits, aux_logits, explain = model(images)  # model now handles resizing internally
            total_loss, loss_dict = loss_fn(seg_logits, boundary_logits, aux_logits, explain, masks)

        scaler.scale(total_loss).backward()
        scaler.step(optimizer)
        scaler.update()

        total_loss_tracker += loss_dict["total_loss"]
        seg_loss_tracker += loss_dict["seg_loss"]
        bnd_loss_tracker += loss_dict["boundary_loss"]
        aux_loss_tracker += loss_dict["aux_loss"]
        scale_entropy_loss_tracker += loss_dict["scale_entropy_loss"]
        proto_pull_loss_tracker += loss_dict["proto_pull_loss"]
        proto_push_loss_tracker += loss_dict["proto_push_loss"]

        if is_main_process():
            progress_bar.set_postfix(
                total_loss=f"{loss_dict['total_loss']:.4f}",
                seg=f"{loss_dict['seg_loss']:.4f}",
                bnd=f"{loss_dict['boundary_loss']:.4f}",
                aux=f"{loss_dict['aux_loss']:.4f}",
            )

    avg_total_loss = total_loss_tracker / len(train_loader)
    avg_seg_loss = seg_loss_tracker / len(train_loader)
    avg_bnd_loss = bnd_loss_tracker / len(train_loader)
    avg_aux_loss = aux_loss_tracker / len(train_loader)
    avg_scale_entropy_loss = scale_entropy_loss_tracker / len(train_loader)
    avg_proto_pull_loss = proto_pull_loss_tracker / len(train_loader)
    avg_proto_push_loss = proto_push_loss_tracker / len(train_loader)

    if is_main_process():
        logging.info(
            f"Epoch {epoch} Average Train Loss: {avg_total_loss:.6f} (Seg: {avg_seg_loss:.4f}, Bnd: {avg_bnd_loss:.4f}, Aux: {avg_aux_loss:.4f}, ScaleEnt: {avg_scale_entropy_loss:.4f}, ProtoPull: {avg_proto_pull_loss:.4f}, ProtoPush: {avg_proto_push_loss:.4f})"
        )

    return avg_total_loss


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

    model = XHeadModel(
        backbone_name=config["backbone"]["backbone_name"],
        pretrained=config["backbone"]["pretrained"],
        num_classes=config["num_classes"],
        fpn_out=config["fpn_out_channels"],
        ssp_out=config["ssp_out_channels"],
        tgc_out=config["tgc_out_channels"],
        fuse_out=config["fuse_out_channels"],
        head_mid=config["head_mid_channels"],
        proto_k=config["proto_k"],
        sync_bn=config["sync_bn"],
    ).to(device)

    if config.get("stage1_weights_path"):
        weights_path = config["stage1_weights_path"]
        if os.path.exists(weights_path):
            if is_main_process():
                logging.info(f"Loading stage 1 weights from {weights_path} for X-Head fine-tuning...")
            map_location = {"cuda:%d" % 0: "cuda:%d" % rank}
            model.load_state_dict(torch.load(weights_path, map_location=map_location), strict=False)
        else:
            if is_main_process():
                logging.error(f"Stage 1 weights not found at {weights_path}. Starting from scratch.")

    model = DDP(model, device_ids=[rank], find_unused_parameters=False)

    loss_fn = XHeadLoss(
        lambda_bnd=config["lambda_bnd"],
        lambda_aux=config["lambda_aux"],
        lambda_scale_entropy=config["lambda_scale_entropy"],
        lambda_proto=config["lambda_proto"],
        num_classes=config["num_classes"],
        ignore_index=config["ignore_index"],
        proto_k=config["proto_k"],
    ).to(device)

    best_miou = 0.0
    epochs_no_improve = 0
    stop_signal = torch.tensor(0, device=device)

    if is_main_process():
        logging.info(f"--- Starting X-Head Training for {config['epochs']} epochs ---")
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
        miou, macc, aacc, _ = evaluate(model, val_loader, device, config["num_classes"])
        train_one_epoch(model, loss_fn, train_loader, optimizer, scaler, device, epoch, config)

        if is_main_process():
            logging.info(f"Epoch: {epoch} | Val mIoU: {miou:.4f} | Val mAcc: {macc:.4f} | Val aAcc: {aacc:.4f}")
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


def main():
    world_size = torch.cuda.device_count()
    if world_size == 0:
        print("No GPUs found.")
        return

    with open("data.yaml") as f:
        data_config = yaml.safe_load(f)

    config = {
        "log_file": "x_head_training.log",
        "save_path": "x_head_best.pth",
        "stage1_weights_path": None,  # No pre-trained weights for X-Head yet
        "data_config": data_config,
        "num_classes": 104,
        "ignore_index": 255,  # Default ignore index for CrossEntropyLoss
        "batch_size_per_gpu": 48,
        "img_size": 512,  # Reverted to 512
        "warmup_epochs": 0,
        "epochs": 150,  # Increased epochs for X-Head
        "early_stop_patience": 20,  # Increased patience
        "finetune_lr": 5e-5,  # Adjusted learning rate for new head
        "weight_decay": 0.1,  # Increased weight decay
        "scheduler": {"T_0": 10, "T_mult": 2, "eta_min": 1e-7},
        "num_workers": 4,
        "backbone": {
            "backbone_name": "swin_base_patch4_window7_224",
            "pretrained": True,
            "out_indices": (0, 1, 2, 3),
        },
        # X-Head specific parameters
        "fpn_out_channels": 192,
        "ssp_out_channels": 256,
        "tgc_out_channels": 256,
        "fuse_out_channels": 256,
        "head_mid_channels": 256,
        "proto_k": 2,
        "sync_bn": False,  # Set to True for distributed training with SyncBatchNorm
        # Loss lambdas
        "lambda_bnd": 1.0,
        "lambda_aux": 0.4,
        "lambda_scale_entropy": 0.05,  # Increased
        "lambda_proto": 0.5,  # Increased
    }

    mp.spawn(run_training, args=(world_size, config), nprocs=world_size, join=True)


if __name__ == "__main__":
    main()
