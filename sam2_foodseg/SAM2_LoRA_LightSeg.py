"""
Minimal SAM2 + LoRA fine-tuning script adapted for FoodSeg103.

This script follows the structure described in the shared Canvas example:
    * loads a SAM2 image encoder (Hiera backbone) and freezes base weights
    * injects optional LoRA adapters into selected Linear layers
    * attaches a light FPN decoder to predict segmentation logits at 1/4 resolution
    * trains with CE + Dice losses and reports mIoU / mAcc / aAcc metrics

Dataset layout (default: datasets/FoodSeg103_final_split):
    datasets/FoodSeg103_final_split/
        train/
            images/*.jpg|png
            masks/*.png        # single-channel semantic labels
        val/
            images/...
            masks/...
        test/                  # optional, not used during training

Example command:
    python sam2_foodseg/SAM2_LoRA_LightSeg.py \\
        --sam2_cfg sam2/configs/sam2.1/sam2.1_hiera_t.yaml \\
        --sam2_ckpt sam2/checkpoints/sam2.1_hiera_tiny.pt \\
        --data_root datasets/FoodSeg103_final_split \\
        --num_classes 104 \\
        --img_size 1024 \\
        --batch_size 2 \\
        --epochs 60 \\
        --lr 3e-4
"""

from __future__ import annotations

import argparse
import math
import random
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms import functional as TF

try:
    from sam2.build_sam import build_sam2  # type: ignore
except ImportError:  # pragma: no cover - handled at runtime
    build_sam2 = None

from PIL import Image
import numpy as np


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class FoodSegDataset(Dataset):
    """Basic dataset for FoodSeg103 formatted with images/ and masks/ folders."""

    def __init__(
        self,
        root: Path,
        split: str,
        img_size: int = 1024,
        augment: bool = False,
    ) -> None:
        self.root = Path(root)
        self.split = split
        self.img_size = img_size
        self.augment = augment

        image_dir = self.root / split / "images"
        mask_dir = self.root / split / "masks"
        if not image_dir.exists() or not mask_dir.exists():
            raise FileNotFoundError(f"Expected images/ and masks/ under {self.root / split}")

        valid_exts = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
        self.samples = sorted(p for p in image_dir.iterdir() if p.suffix.lower() in valid_exts)
        if not self.samples:
            raise RuntimeError(f"No images found in {image_dir}")

        self.mask_dir = mask_dir

    def __len__(self) -> int:
        return len(self.samples)

    def _load_image(self, path: Path) -> torch.Tensor:
        image = Image.open(path).convert("RGB")
        image = image.resize((self.img_size, self.img_size), resample=Image.BILINEAR)
        image_tensor = TF.to_tensor(image)  # float32 in [0, 1]
        return image_tensor

    def _load_mask(self, path: Path) -> torch.Tensor:
        mask = Image.open(path)
        if mask.mode != "L":
            mask = mask.convert("L")
        mask = mask.resize((self.img_size, self.img_size), resample=Image.NEAREST)
        mask_tensor = torch.from_numpy(np.array(mask, dtype=np.int64)).long()
        return mask_tensor

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        image_path = self.samples[idx]
        mask_path = self.mask_dir / image_path.name.replace(".jpg", ".png")
        if not mask_path.exists():
            mask_path = self.mask_dir / image_path.name.replace(".jpeg", ".png")
        if not mask_path.exists():
            mask_path = self.mask_dir / image_path.name.replace(".JPG", ".png")
        if not mask_path.exists():
            mask_path = self.mask_dir / image_path.name.replace(".JPEG", ".png")
        if not mask_path.exists():
            mask_path = self.mask_dir / (image_path.stem + ".png")
        if not mask_path.exists():
            raise FileNotFoundError(f"Mask not found for {image_path.name}")

        image = self._load_image(image_path)
        mask = self._load_mask(mask_path)

        if self.augment:
            if random.random() < 0.5:
                image = TF.hflip(image)
                mask = torch.flip(mask, dims=[1])

        return {
            "image": image,
            "mask": mask,
            "id": image_path.stem,
        }


class LoRALinear(nn.Module):
    """Linear layer with a low-rank additive adapter."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = True,
        rank: int = 8,
        alpha: float = 16.0,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.rank = rank
        self.alpha = alpha
        self.scaling = alpha / rank if rank > 0 else 1.0
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

        self.weight = nn.Parameter(torch.empty(out_features, in_features), requires_grad=False)
        if bias:
            self.bias = nn.Parameter(torch.empty(out_features), requires_grad=False)
        else:
            self.register_parameter("bias", None)

        if rank > 0:
            self.lora_A = nn.Parameter(torch.zeros(rank, in_features))
            self.lora_B = nn.Parameter(torch.zeros(out_features, rank))
            nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
            nn.init.zeros_(self.lora_B)
        else:
            self.register_parameter("lora_A", None)
            self.register_parameter("lora_B", None)

    @classmethod
    def from_linear(
        cls,
        linear: nn.Linear,
        rank: int,
        alpha: float,
        dropout: float,
    ) -> "LoRALinear":
        new_module = cls(
            in_features=linear.in_features,
            out_features=linear.out_features,
            bias=linear.bias is not None,
            rank=rank,
            alpha=alpha,
            dropout=dropout,
        )
        new_module.weight.data.copy_(linear.weight.data)
        if linear.bias is not None and new_module.bias is not None:
            new_module.bias.data.copy_(linear.bias.data)
        return new_module

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        result = F.linear(x, self.weight, self.bias)
        if self.rank > 0:
            lora_intermediate = F.linear(self.dropout(x), self.lora_A)
            lora_out = F.linear(lora_intermediate, self.lora_B)
            result = result + self.scaling * lora_out
        return result


def _locate_module(root: nn.Module, name: str) -> Tuple[nn.Module, str]:
    if "." not in name:
        return root, name
    parent = root
    parts = name.split(".")
    for part in parts[:-1]:
        parent = getattr(parent, part)
    return parent, parts[-1]


def inject_lora_adapters(
    module: nn.Module,
    rank: int,
    alpha: float,
    dropout: float,
    lora_all: bool,
    name_filter: Optional[List[str]],
) -> int:
    """Replace selected nn.Linear modules with LoRALinear modules."""
    replacements: List[Tuple[str, nn.Linear]] = []
    for name, child in list(module.named_modules()):
        if not isinstance(child, nn.Linear):
            continue
        if lora_all:
            replacements.append((name, child))
        elif name_filter and any(frag in name for frag in name_filter):
            replacements.append((name, child))

    for name, linear in replacements:
        parent, attr = _locate_module(module, name)
        setattr(parent, attr, LoRALinear.from_linear(linear, rank=rank, alpha=alpha, dropout=dropout))

    return len(replacements)


class LightFPNDecoder(nn.Module):
    """Simple decoder that upsamples multi-scale SAM2 features to 1/4 resolution logits."""

    def __init__(
        self,
        in_channels: int = 256,
        mid_channels: int = 128,
        highres_channels: Tuple[int, int] = (64, 32),
        num_classes: int = 104,
    ) -> None:
        super().__init__()
        self.lateral3 = nn.Conv2d(in_channels, mid_channels, kernel_size=1)
        self.lateral2 = nn.Conv2d(highres_channels[0], mid_channels, kernel_size=1)
        self.lateral1 = nn.Conv2d(highres_channels[1], mid_channels, kernel_size=1)

        self.smooth2 = nn.Sequential(
            nn.Conv2d(mid_channels, mid_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(mid_channels),
            nn.GELU(),
        )
        self.smooth1 = nn.Sequential(
            nn.Conv2d(mid_channels, mid_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(mid_channels),
            nn.GELU(),
        )
        self.classifier = nn.Conv2d(mid_channels, num_classes, kernel_size=1)

    def forward(
        self,
        image_embeddings: torch.Tensor,
        high_res_feats1: torch.Tensor,
        high_res_feats2: torch.Tensor,
    ) -> torch.Tensor:
        c3 = self.lateral3(image_embeddings)
        c2 = self.lateral2(high_res_feats1)
        c1 = self.lateral1(high_res_feats2)

        x = F.interpolate(c3, size=c2.shape[-2:], mode="bilinear", align_corners=False)
        x = self.smooth2(x + c2)
        x = F.interpolate(x, size=c1.shape[-2:], mode="bilinear", align_corners=False)
        x = self.smooth1(x + c1)
        logits = self.classifier(x)
        return logits


class SAM2LightSeg(nn.Module):
    """Full model = frozen SAM2 encoder + trainable light decoder."""

    def __init__(self, image_encoder: nn.Module, decoder: LightFPNDecoder) -> None:
        super().__init__()
        self.encoder = image_encoder
        self.decoder = decoder

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        features = self.encoder(images)
        if isinstance(features, dict):
            image_embeddings = features.get("image_embeddings")
            high_res_feats1 = features.get("high_res_feats1") or features.get("high_res_features1")
            high_res_feats2 = features.get("high_res_feats2") or features.get("high_res_features2")
        elif isinstance(features, (list, tuple)) and len(features) >= 3:
            image_embeddings, high_res_feats1, high_res_feats2 = features[:3]
        else:
            raise RuntimeError("Unexpected encoder output structure.")

        if image_embeddings is None or high_res_feats1 is None or high_res_feats2 is None:
            available = list(features.keys()) if isinstance(features, dict) else type(features)
            raise KeyError(f"Encoder outputs missing required keys, got {available}")

        logits = self.decoder(image_embeddings, high_res_feats1, high_res_feats2)
        return logits


def dice_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    num_classes: int,
    ignore_index: int,
    eps: float = 1e-6,
) -> torch.Tensor:
    valid_mask = targets != ignore_index
    if valid_mask.sum() == 0:
        return logits.new_tensor(0.0)

    targets_clamped = torch.where(valid_mask, targets, torch.zeros_like(targets))
    target_one_hot = F.one_hot(targets_clamped, num_classes=num_classes).permute(0, 3, 1, 2).float()
    target_one_hot = target_one_hot * valid_mask.unsqueeze(1)

    probs = torch.softmax(logits, dim=1)
    probs = probs * valid_mask.unsqueeze(1)

    dims = (0, 2, 3)
    intersection = torch.sum(probs * target_one_hot, dim=dims)
    cardinality = torch.sum(probs + target_one_hot, dim=dims)
    dice = (2.0 * intersection + eps) / (cardinality + eps)
    return (1.0 - dice).mean()


@dataclass
class Metrics:
    miou: float
    macc: float
    aacc: float


def update_confusion_matrix(
    conf_mat: torch.Tensor,
    preds: torch.Tensor,
    targets: torch.Tensor,
    num_classes: int,
    ignore_index: int,
) -> None:
    preds = preds.view(-1)
    targets = targets.view(-1)
    mask = targets != ignore_index
    preds = preds[mask]
    targets = targets[mask]
    if preds.numel() == 0:
        return
    indices = targets * num_classes + preds
    counts = torch.bincount(indices, minlength=num_classes * num_classes)
    conf_mat += counts.view(num_classes, num_classes)


def compute_metrics(conf_mat: torch.Tensor) -> Metrics:
    conf = conf_mat.double()
    correct = torch.diag(conf)
    gt = conf.sum(dim=1)
    pred = conf.sum(dim=0)
    union = gt + pred - correct

    aacc = correct.sum() / (conf.sum() + 1e-6)
    macc = torch.where(gt > 0, correct / (gt + 1e-6), torch.zeros_like(gt)).mean()
    miou = torch.where(union > 0, correct / (union + 1e-6), torch.zeros_like(union)).mean()
    return Metrics(miou=miou.item(), macc=macc.item(), aacc=aacc.item())


def create_dataloaders(
    args: argparse.Namespace,
) -> Tuple[DataLoader, DataLoader]:
    root = Path(args.data_root)
    train_ds = FoodSegDataset(root=root, split="train", img_size=args.img_size, augment=True)
    val_ds = FoodSegDataset(root=root, split="val", img_size=args.img_size, augment=False)

    def collate(batch: List[Dict[str, torch.Tensor]]) -> Dict[str, torch.Tensor]:
        images = torch.stack([sample["image"] for sample in batch], dim=0)
        masks = torch.stack([sample["mask"] for sample in batch], dim=0)
        ids = [sample["id"] for sample in batch]
        return {"images": images, "masks": masks, "ids": ids}

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True,
        drop_last=True,
        collate_fn=collate,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.val_batch_size,
        shuffle=False,
        num_workers=max(1, args.num_workers // 2),
        pin_memory=True,
        drop_last=False,
        collate_fn=collate,
    )
    return train_loader, val_loader


def prepare_target(
    masks: torch.Tensor,
    output_size: Tuple[int, int],
    ignore_index: int,
) -> torch.Tensor:
    masks = masks.unsqueeze(1).float()
    masks = F.interpolate(masks, size=output_size, mode="nearest")
    masks = masks[:, 0, :, :].long()
    return masks


def train_one_epoch(
    model: SAM2LightSeg,
    data_loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    scheduler: Optional[torch.optim.lr_scheduler._LRScheduler],
    scaler: torch.cuda.amp.GradScaler,
    device: torch.device,
    num_classes: int,
    ignore_index: int,
    amp_dtype: Optional[torch.dtype],
    log_interval: int,
    epoch: int,
    grad_clip: float,
) -> Dict[str, float]:
    model.train()
    running_loss = 0.0
    running_ce = 0.0
    running_dice = 0.0
    total_samples = 0

    for step, batch in enumerate(data_loader, start=1):
        images = batch["images"].to(device, non_blocking=True)
        masks = batch["masks"].to(device, non_blocking=True)

        with torch.autocast(
            device_type=device.type,
            dtype=amp_dtype,
            enabled=amp_dtype is not None and device.type == "cuda",
        ):
            logits = model(images)
            targets = prepare_target(masks, logits.shape[-2:], ignore_index)
            ce = F.cross_entropy(logits, targets, ignore_index=ignore_index)
            dice = dice_loss(logits, targets, num_classes=num_classes, ignore_index=ignore_index)
            loss = ce + dice

        scaler.scale(loss).backward()
        if grad_clip > 0:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        scaler.step(optimizer)
        scaler.update()
        optimizer.zero_grad(set_to_none=True)
        if scheduler is not None:
            scheduler.step()

        batch_size = images.shape[0]
        running_loss += loss.detach().item() * batch_size
        running_ce += ce.detach().item() * batch_size
        running_dice += dice.detach().item() * batch_size
        total_samples += batch_size

        if step % log_interval == 0 or step == len(data_loader):
            current_lr = optimizer.param_groups[0]["lr"]
            print(
                f"[Epoch {epoch:03d}] Step {step:04d}/{len(data_loader):04d} "
                f"LR {current_lr:.6f} Loss {loss.item():.4f} (CE {ce.item():.4f}, Dice {dice.item():.4f})"
            )

    return {
        "loss": running_loss / total_samples,
        "ce": running_ce / total_samples,
        "dice": running_dice / total_samples,
    }


@torch.no_grad()
def evaluate(
    model: SAM2LightSeg,
    data_loader: DataLoader,
    device: torch.device,
    num_classes: int,
    ignore_index: int,
    amp_dtype: Optional[torch.dtype],
) -> Tuple[Dict[str, float], Metrics]:
    model.eval()
    total_loss = 0.0
    total_ce = 0.0
    total_dice = 0.0
    total_samples = 0
    confusion = torch.zeros((num_classes, num_classes), dtype=torch.float64, device=torch.device("cpu"))

    for batch in data_loader:
        images = batch["images"].to(device, non_blocking=True)
        masks = batch["masks"].to(device, non_blocking=True)

        with torch.autocast(
            device_type=device.type,
            dtype=amp_dtype,
            enabled=amp_dtype is not None and device.type == "cuda",
        ):
            logits = model(images)
            targets = prepare_target(masks, logits.shape[-2:], ignore_index)
            ce = F.cross_entropy(logits, targets, ignore_index=ignore_index)
            dice = dice_loss(logits, targets, num_classes=num_classes, ignore_index=ignore_index)
            loss = ce + dice

        preds = torch.argmax(logits, dim=1)
        update_confusion_matrix(confusion, preds.cpu(), targets.cpu(), num_classes, ignore_index)

        batch_size = images.shape[0]
        total_loss += loss.item() * batch_size
        total_ce += ce.item() * batch_size
        total_dice += dice.item() * batch_size
        total_samples += batch_size

    metrics = compute_metrics(confusion)
    return (
        {
            "loss": total_loss / total_samples,
            "ce": total_ce / total_samples,
            "dice": total_dice / total_samples,
        },
        metrics,
    )


def select_trainable_params(model: nn.Module) -> Iterable[nn.Parameter]:
    for name, param in model.named_parameters():
        if param.requires_grad:
            yield param


def initialize_model(args: argparse.Namespace, device: torch.device) -> SAM2LightSeg:
    if build_sam2 is None:
        raise ImportError("sam2 is not installed. Install it with `pip install -e .` inside the SAM2 repo.")

    print("Loading SAM2 encoder...")
    try:
        built = build_sam2(
            model_cfg=args.sam2_cfg,
            ckpt_path=args.sam2_ckpt,
            device=device,
            mode="image",
        )
    except TypeError:
        built = build_sam2(args.sam2_cfg, args.sam2_ckpt, device=device)  # type: ignore[arg-type]

    sam2_model = built[0] if isinstance(built, (list, tuple)) else built
    image_encoder = getattr(sam2_model, "image_encoder", None)
    if image_encoder is None and hasattr(sam2_model, "model"):
        image_encoder = getattr(sam2_model.model, "image_encoder", None)
    if image_encoder is None:
        raise AttributeError("Could not locate image_encoder inside SAM2 model.")

    print("Injecting LoRA adapters...")
    injected = inject_lora_adapters(
        module=image_encoder,
        rank=args.lora_rank,
        alpha=args.lora_alpha,
        dropout=args.lora_dropout,
        lora_all=args.lora_all,
        name_filter=args.lora_name_filter,
    )
    print(f"Injected LoRA adapters into {injected} Linear layers.")

    for name, param in image_encoder.named_parameters():
        if "lora_" in name:
            param.requires_grad_(True)
        else:
            param.requires_grad_(False)

    decoder = LightFPNDecoder(
        in_channels=args.decoder_in_channels,
        mid_channels=args.decoder_mid_channels,
        highres_channels=(args.decoder_highres_c1, args.decoder_highres_c2),
        num_classes=args.num_classes,
    )

    model = SAM2LightSeg(image_encoder=image_encoder, decoder=decoder)
    model.to(device)
    return model


def parse_args(arg_list: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="LoRA fine-tuning of SAM2 encoder for FoodSeg103.")
    parser.add_argument("--sam2_cfg", type=str, required=True, help="Path to SAM2 model config YAML.")
    parser.add_argument("--sam2_ckpt", type=str, required=True, help="Path to SAM2 checkpoint (.pt).")
    parser.add_argument("--data_root", type=str, default="datasets/FoodSeg103_final_split")
    parser.add_argument("--output_dir", type=str, default="runs/sam2_foodseg")
    parser.add_argument("--experiment_name", type=str, default="default")

    parser.add_argument("--img_size", type=int, default=1024)
    parser.add_argument("--num_classes", type=int, default=104)
    parser.add_argument("--batch_size", type=int, default=2)
    parser.add_argument("--val_batch_size", type=int, default=2)
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--betas", type=float, nargs=2, default=(0.9, 0.999))
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--grad_clip", type=float, default=1.0)
    parser.add_argument("--poly_power", type=float, default=0.9)

    parser.add_argument("--lora_rank", type=int, default=8)
    parser.add_argument("--lora_alpha", type=float, default=16.0)
    parser.add_argument("--lora_dropout", type=float, default=0.0)
    parser.add_argument("--lora_all", action="store_true", help="Inject LoRA into all Linear layers.")
    parser.add_argument(
        "--lora_name_filter",
        type=str,
        nargs="*",
        default=["stages.3", "blocks", "attn", "mlp"],
        help="Substring filters for selecting Linear layers when --lora_all is not set.",
    )

    parser.add_argument("--decoder_in_channels", type=int, default=256, help="Channels for image_embeddings.")
    parser.add_argument("--decoder_mid_channels", type=int, default=128)
    parser.add_argument("--decoder_highres_c1", type=int, default=64)
    parser.add_argument("--decoder_highres_c2", type=int, default=32)

    parser.add_argument("--device", type=str, default=None, help="Override device (e.g., cuda:0)")
    parser.add_argument("--amp_dtype", type=str, default="bfloat16", choices=["bfloat16", "float16", "none"])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--log_interval", type=int, default=25)
    parser.add_argument("--ignore_index", type=int, default=255)
    parser.add_argument(
        "--early_stop_patience",
        type=int,
        default=0,
        help="早停策略的耐心值（单位：epoch，0 表示关闭早停）。",
    )

    args = parser.parse_args(arg_list)
    return args


def get_amp_dtype(name: str) -> Optional[torch.dtype]:
    if name == "bfloat16":
        return torch.bfloat16
    if name == "float16":
        return torch.float16
    return None


def ensure_output_dir(args: argparse.Namespace) -> Path:
    exp_dir = Path(args.output_dir) / args.experiment_name
    exp_dir.mkdir(parents=True, exist_ok=True)
    return exp_dir


def save_checkpoint(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    metrics: Metrics,
    path: Path,
) -> None:
    torch.save(
        {
            "epoch": epoch,
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "metrics": metrics.__dict__,
        },
        path,
    )


def run(args: argparse.Namespace) -> Dict[str, object]:
    exp_dir = ensure_output_dir(args)
    set_seed(args.seed)

    device = torch.device(args.device) if args.device else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = get_amp_dtype(args.amp_dtype)

    model = initialize_model(args, device)
    train_loader, val_loader = create_dataloaders(args)

    optimizer = torch.optim.AdamW(
        select_trainable_params(model),
        lr=args.lr,
        betas=tuple(args.betas),
        weight_decay=args.weight_decay,
    )

    total_steps = args.epochs * len(train_loader)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lr_lambda=lambda step: (1 - min(step, total_steps) / total_steps) ** args.poly_power,
    )

    scaler = torch.cuda.amp.GradScaler(enabled=amp_dtype is not None and amp_dtype == torch.float16)

    best_miou = -1.0
    best_metrics = None
    best_epoch = -1
    no_improve_epochs = 0
    early_stop_patience = max(0, args.early_stop_patience)
    stopped_epoch = None
    last_epoch = 0

    start_time = time.time()
    for epoch in range(1, args.epochs + 1):
        last_epoch = epoch
        train_stats = train_one_epoch(
            model=model,
            data_loader=train_loader,
            optimizer=optimizer,
            scheduler=scheduler,
            scaler=scaler,
            device=device,
            num_classes=args.num_classes,
            ignore_index=args.ignore_index,
            amp_dtype=amp_dtype,
            log_interval=args.log_interval,
            epoch=epoch,
            grad_clip=args.grad_clip,
        )

        val_stats, metrics = evaluate(
            model=model,
            data_loader=val_loader,
            device=device,
            num_classes=args.num_classes,
            ignore_index=args.ignore_index,
            amp_dtype=amp_dtype,
        )

        print(
            f"[Epoch {epoch:03d}] Train Loss {train_stats['loss']:.4f} "
            f"| Val Loss {val_stats['loss']:.4f} "
            f"| mIoU {metrics.miou:.4f} mAcc {metrics.macc:.4f} aAcc {metrics.aacc:.4f}"
        )

        improved = metrics.miou > best_miou
        if improved:
            best_miou = metrics.miou
            best_metrics = metrics
            best_epoch = epoch
            no_improve_epochs = 0
            save_checkpoint(
                model=model,
                optimizer=optimizer,
                epoch=epoch,
                metrics=metrics,
                path=exp_dir / "best.pth",
            )
            print(f"  -> New best checkpoint saved at epoch {epoch} with mIoU {metrics.miou:.4f}")
        else:
            if early_stop_patience > 0:
                no_improve_epochs += 1

        save_checkpoint(
            model=model,
            optimizer=optimizer,
            epoch=epoch,
            metrics=metrics,
            path=exp_dir / "last.pth",
        )

        if early_stop_patience > 0 and stopped_epoch is None and no_improve_epochs >= early_stop_patience:
            stopped_epoch = epoch
            print(
                f"Early stopping triggered at epoch {epoch}: "
                f"mIoU 未提升已连续 {early_stop_patience} 个 epoch。"
            )
            break

    elapsed = time.time() - start_time
    summary = {
        "elapsed_hours": elapsed / 3600,
        "best_epoch": best_epoch,
        "best_metrics": best_metrics,
        "output_dir": str(exp_dir),
        "stopped_epoch": stopped_epoch,
        "completed_epochs": last_epoch,
    }

    if best_metrics is not None:
        print(
            f"Training completed in {elapsed/3600:.2f}h. "
            f"Best epoch {best_epoch} -> mIoU {best_metrics.miou:.4f}, "
            f"mAcc {best_metrics.macc:.4f}, aAcc {best_metrics.aacc:.4f}"
        )
    else:
        print(f"Training completed in {elapsed/3600:.2f}h but no validation metrics were recorded.")

    if stopped_epoch is not None:
        print(f"Training stopped early at epoch {stopped_epoch} (patience = {early_stop_patience}).")

    return summary


def main() -> None:
    args = parse_args()
    run(args)


if __name__ == "__main__":
    main()
