import argparse
import logging
import os
import sys

# --- New Imports for Optuna ---
import optuna
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import yaml
from torch.amp import GradScaler, autocast
from torch.multiprocessing import Manager
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.optim.lr_scheduler import CosineAnnealingWarmRestarts
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler
from tqdm import tqdm

from .dataset import SemanticFoodSegDataset, collate_fn, get_train_transforms, get_val_transforms
from .evaluate import evaluate
from .loss import SegmentationLoss
from .model import SE_FoodSegNet
from .optuna_config import finetune_search_space, proxy_search_space


def setup(rank, world_size, port):
    os.environ["MASTER_ADDR"] = "localhost"
    os.environ["MASTER_PORT"] = str(port)
    dist.init_process_group(backend="nccl", rank=rank, world_size=world_size)
    torch.cuda.set_device(rank)


def cleanup():
    dist.destroy_process_group()


def is_main_process():
    return not dist.is_initialized() or dist.get_rank() == 0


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


def run_training(rank, world_size, config, train_dataset, val_dataset, results_dict, trial):
    port = config["base_port"]
    if rank == 0:
        log_file = config["log_file"]
        for handler in logging.root.handlers[:]:
            logging.root.removeHandler(handler)
        logging.basicConfig(
            level=logging.INFO,
            format=f"%(asctime)s - RANK:{rank} - TRIAL:{config['trial_number']} - %(levelname)s - %(message)s",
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

    model = SE_FoodSegNet(config).to(device)
    model = DDP(model, device_ids=[rank], find_unused_parameters=True)

    aux_loss_fn = torch.nn.CrossEntropyLoss(ignore_index=255).to(device)
    boundary_loss_fn = torch.nn.BCEWithLogitsLoss().to(device)

    best_miou = 0.0
    epochs_no_improve = 0
    stop_signal = torch.tensor(0, device=device)

    if is_main_process():
        logging.info(f"--- Starting Finetune Stage for {config['epochs']} epochs ---")

    backbone_params = list(model.module.backbone.parameters())
    other_params = [p for n, p in model.named_parameters() if p.requires_grad and "backbone" not in n]

    optimizer_params = [
        {"params": backbone_params, "lr": float(config["finetune_lr"]) * float(config["backbone_lr_multiplier"])},
        {"params": other_params, "lr": float(config["finetune_lr"])},
    ]

    optimizer = torch.optim.AdamW(optimizer_params, weight_decay=config["weight_decay"])
    scheduler = CosineAnnealingWarmRestarts(
        optimizer,
        T_0=config["scheduler"]["T_0"],
        T_mult=config["scheduler"]["T_mult"],
        eta_min=float(config["scheduler"]["eta_min"]),
    )
    scaler = GradScaler()

    finetune_loss_weights = config["loss_weights"]
    finetune_main_loss_fn = SegmentationLoss(num_classes=config["num_classes"], **finetune_loss_weights).to(device)
    finetune_criterions = (finetune_main_loss_fn, aux_loss_fn, boundary_loss_fn)

    for epoch in range(1, config["epochs"] + 1):
        train_one_epoch(model, finetune_criterions, train_loader, optimizer, scaler, device, epoch, config)
        miou, macc, aacc = evaluate(model, val_loader, device, config["num_classes"])

        if is_main_process():
            logging.info(f"Epoch: {epoch} | Val mIoU: {miou:.4f} | Val mAcc: {macc:.4f} | Val aAcc: {aacc:.4f}")
            scheduler.step()

            if miou > best_miou:
                best_miou = miou
                epochs_no_improve = 0
            else:
                epochs_no_improve += 1

            # --- Optuna Pruning Logic ---
            trial.report(miou, epoch)
            if trial.should_prune():
                logging.info(f"Trial {trial.number} pruned at epoch {epoch}.")
                results_dict["best_miou"] = 0.0  # Report a poor score for pruned trials
                # Use a special exception to tell Optuna the trial was pruned
                raise optuna.exceptions.TrialPruned()

            if epochs_no_improve >= config["early_stop_patience"]:
                logging.info(f"Early stopping triggered after {epoch} epochs.")
                stop_signal.fill_(1)

        dist.broadcast(stop_signal, src=0)
        if stop_signal.item() == 1:
            break

    if is_main_process():
        logging.info(f"Trial finished. Best mIoU for this trial: {best_miou}")
        results_dict["best_miou"] = best_miou.item() if torch.is_tensor(best_miou) else best_miou

    cleanup()


def objective(trial, base_config, train_dataset, val_dataset, tuning_stage):
    """Optuna objective function."""
    config = base_config.copy()
    config["trial_number"] = trial.number

    # Select search space based on tuning_stage
    if tuning_stage == "proxy":
        search_space = proxy_search_space(trial)
        config["epochs"] = 30  # Run for fewer epochs in proxy stage
        config["img_size"] = 256  # Use lower resolution in proxy stage
        config["freeze_backbone"] = True  # Freeze backbone in proxy stage
        # Fix backbone_lr_multiplier for proxy stage as it's frozen
        config["backbone_lr_multiplier"] = 0.0  # Fixed value for proxy stage
    elif tuning_stage == "finetune":
        search_space = finetune_search_space(trial)
        config["epochs"] = 200  # Run for full epochs in finetune stage
        config["img_size"] = 512  # Use full resolution in finetune stage
        config["freeze_backbone"] = False  # Unfreeze backbone in finetune stage
        # backbone_lr_multiplier is suggested in finetune_search_space
        config["backbone_lr_multiplier"] = search_space["backbone_lr_multiplier"]
    else:
        raise ValueError(f"Unknown tuning_stage: {tuning_stage}")

    # Apply suggested hyperparameters (only if they are in the search_space)
    config["finetune_lr"] = search_space["finetune_lr"]
    config["weight_decay"] = search_space["weight_decay"]

    # Loss weights are now suggested directly in search_space
    config["loss_weights"] = {
        "ce_weight": search_space["ce_weight"],
        "dice_weight": search_space["dice_weight"],
        "lovasz_weight": search_space["lovasz_weight"],
        "aux_loss_weight": search_space.get(
            "aux_loss_weight", config["aux_loss_weight"]
        ),  # Use default if not in search space
        "boundary_loss_weight": search_space.get(
            "boundary_loss_weight", config["boundary_loss_weight"]
        ),  # Use default if not in search space
    }

    world_size = torch.cuda.device_count()
    if world_size == 0:
        return 0.0

    with Manager() as manager:
        results_dict = manager.dict()
        results_dict["best_miou"] = 0.0

        try:
            config["base_port"] = 12400 + trial.number
            # Pass the trial object and tuning_stage to the training function
            mp.spawn(
                run_training,
                args=(world_size, config, train_dataset, val_dataset, results_dict, trial, tuning_stage),
                nprocs=world_size,
                join=True,
            )
            best_miou = results_dict.get("best_miou", 0.0)
        except optuna.exceptions.TrialPruned:
            # Catch the pruned exception and report it to Optuna
            raise optuna.exceptions.TrialPruned()
        except Exception as e:
            print(f"TRIAL {trial.number} FAILED with an exception: {e}", file=sys.stderr)
            best_miou = 0.0

    return best_miou


def run_training(rank, world_size, config, train_dataset, val_dataset, results_dict, trial, tuning_stage):
    port = config["base_port"]
    if rank == 0:
        log_file = config["log_file"]
        for handler in logging.root.handlers[:]:
            logging.root.removeHandler(handler)
        logging.basicConfig(
            level=logging.INFO,
            format=f"%(asctime)s - RANK:{rank} - TRIAL:{config['trial_number']} - %(levelname)s - %(message)s",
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

    model = SE_FoodSegNet(config).to(device)
    model = DDP(model, device_ids=[rank], find_unused_parameters=True)

    aux_loss_fn = torch.nn.CrossEntropyLoss(ignore_index=255).to(device)
    boundary_loss_fn = torch.nn.BCEWithLogitsLoss().to(device)

    best_miou = 0.0
    epochs_no_improve = 0
    stop_signal = torch.tensor(0, device=device)

    # Adjust freeze_backbone based on tuning_stage
    if tuning_stage == "proxy":
        config["freeze_backbone"] = True
    elif tuning_stage == "finetune":
        config["freeze_backbone"] = False

    if is_main_process():
        logging.info(f"--- Starting Finetune Stage for {config['epochs']} epochs ---")

    backbone_params = list(model.module.backbone.parameters())
    other_params = [p for n, p in model.named_parameters() if p.requires_grad and "backbone" not in n]

    optimizer_params = [
        {"params": backbone_params, "lr": float(config["finetune_lr"]) * float(config["backbone_lr_multiplier"])},
        {"params": other_params, "lr": float(config["finetune_lr"])},
    ]

    optimizer = torch.optim.AdamW(optimizer_params, weight_decay=config["weight_decay"])
    scheduler = CosineAnnealingWarmRestarts(
        optimizer,
        T_0=config["scheduler"]["T_0"],
        T_mult=config["scheduler"]["T_mult"],
        eta_min=float(config["scheduler"]["eta_min"]),
    )
    scaler = GradScaler()

    finetune_loss_weights = config["loss_weights"]
    finetune_main_loss_fn = SegmentationLoss(num_classes=config["num_classes"], **finetune_loss_weights).to(device)
    finetune_criterions = (finetune_main_loss_fn, aux_loss_fn, boundary_loss_fn)

    for epoch in range(1, config["epochs"] + 1):
        train_one_epoch(model, finetune_criterions, train_loader, optimizer, scaler, device, epoch, config)
        miou, macc, aacc = evaluate(model, val_loader, device, config["num_classes"])

        if is_main_process():
            logging.info(f"Epoch: {epoch} | Val mIoU: {miou:.4f} | Val mAcc: {macc:.4f} | Val aAcc: {aacc:.4f}")
            scheduler.step()

            if miou > best_miou:
                best_miou = miou
                epochs_no_improve = 0
            else:
                epochs_no_improve += 1

            # --- Optuna Pruning Logic ---
            trial.report(miou, epoch)
            if trial.should_prune():
                logging.info(f"Trial {trial.number} pruned at epoch {epoch}.")
                results_dict["best_miou"] = 0.0  # Report a poor score for pruned trials
                # Use a special exception to tell Optuna the trial was pruned
                raise optuna.exceptions.TrialPruned()

            if epochs_no_improve >= config["early_stop_patience"]:
                logging.info(f"Early stopping triggered after {epoch} epochs.")
                stop_signal.fill_(1)

        dist.broadcast(stop_signal, src=0)
        if stop_signal.item() == 1:
            break

    if is_main_process():
        logging.info(f"Trial finished. Best mIoU for this trial: {best_miou}")
        results_dict["best_miou"] = best_miou.item() if torch.is_tensor(best_miou) else best_miou

    cleanup()


def main():
    parser = argparse.ArgumentParser(description="Hyperparameter optimization for SE-FoodSegNet Model with Optuna")
    parser.add_argument(
        "--config", type=str, default="se_foodsegnet/config.yaml", help="Path to the base training configuration file."
    )
    parser.add_argument("--n_trials", type=int, default=50, help="Number of Optuna trials to run.")
    parser.add_argument("--study_name", type=str, default="segmentation_study", help="Name for the Optuna study.")
    parser.add_argument(
        "--tuning_stage",
        type=str,
        default="proxy",
        choices=["proxy", "finetune"],
        help="Which tuning stage to run (proxy or finetune).",
    )
    args = parser.parse_args()

    with open(args.config) as f:
        config = yaml.safe_load(f)

    data_config_path = config["data_config"]
    with open(data_config_path) as f:
        data_paths = yaml.safe_load(f)

    train_img_dir = os.path.join(data_paths["path"], data_paths["train"])
    train_mask_dir = train_img_dir.replace("images", "masks")
    val_img_dir = os.path.join(data_paths["path"], data_paths["val"])
    val_mask_dir = val_img_dir.replace("images", "masks")

    # Adjust dataset transforms and img_size based on tuning_stage
    if args.tuning_stage == "proxy":
        current_img_size = 256  # Proxy stage uses 256x256
        config["epochs"] = 30  # Proxy stage runs for fewer epochs
    elif args.tuning_stage == "finetune":
        current_img_size = 512  # Finetune stage uses 512x512
        config["epochs"] = 200  # Finetune stage runs for full epochs
    else:
        current_img_size = config["img_size"]  # Fallback to config if not specified

    transforms = get_train_transforms(img_size=current_img_size)
    train_dataset = SemanticFoodSegDataset(
        train_img_dir, train_mask_dir, transform=transforms, num_classes=config["num_classes"]
    )
    val_dataset = SemanticFoodSegDataset(
        val_img_dir, val_mask_dir, transform=get_val_transforms(current_img_size), num_classes=config["num_classes"]
    )

    objective_func = lambda trial: objective(trial, config, train_dataset, val_dataset, args.tuning_stage)

    study = optuna.create_study(
        direction="maximize",
        study_name=args.study_name,
        storage="sqlite:///optuna_study.db",
        load_if_exists=True,
        pruner=optuna.pruners.MedianPruner(),  # Add a pruner
    )

    study.optimize(objective_func, n_trials=args.n_trials)

    print("\n--- Optuna Study Finished ---")
    print("Study statistics: ")
    print(f"  Number of finished trials: {len(study.trials)}")
    print("\nBest trial:")
    trial = study.best_trial
    print(f"  Value (mIoU): {trial.value:.4f}")
    print("  Best Parameters: ")
    for key, value in trial.params.items():
        print(f"    {key}: {value}")


if __name__ == "__main__":
    main()
