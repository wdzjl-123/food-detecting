import argparse
import os

import torch
import yaml
from torch.utils.data import DataLoader
from torchmetrics import Accuracy, JaccardIndex
from tqdm import tqdm

from .dataset import SemanticFoodSegDataset, collate_fn, get_val_transforms
from .model import SwinFPNASPPPPM


def evaluate(model, dataloader, device, num_classes):
    model.eval()
    jaccard = JaccardIndex(task="multiclass", num_classes=num_classes, ignore_index=0).to(device)
    accuracy_mean = Accuracy(task="multiclass", num_classes=num_classes, average="macro", ignore_index=0).to(device)
    accuracy_all = Accuracy(task="multiclass", num_classes=num_classes, average="micro", ignore_index=0).to(device)

    with torch.no_grad():
        for images, masks, _, _ in tqdm(dataloader, desc="Evaluating"):
            images = images.to(device)
            masks = masks.to(device)

            with torch.amp.autocast(device_type="cuda", dtype=torch.float16):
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


def main():
    parser = argparse.ArgumentParser(description="Evaluate a trained model.")
    parser.add_argument(
        "--model_path",
        type=str,
        required=True,
        help="Path to the trained model weights.",
        default="swin_small_adaptive_fpn_results/swin_small_adaptive_fpn_best.pth",
    )
    parser.add_argument("--data_config", type=str, default="data.yaml", help="Path to the data config file.")
    parser.add_argument(
        "--dataset_split",
        type=str,
        default="val",
        choices=["train", "val", "test"],
        help="Dataset split to evaluate on.",
    )
    parser.add_argument("--img_size", type=int, default=512, help="Image size for evaluation.")
    parser.add_argument("--batch_size", type=int, default=16, help="Batch size for evaluation.")
    parser.add_argument("--num_workers", type=int, default=16, help="Number of workers for data loading.")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"

    with open(args.data_config) as f:
        data_config = yaml.safe_load(f)

    # Create dataset
    img_dir = os.path.join(data_config["path"], data_config[args.dataset_split])
    mask_dir = img_dir.replace("images", "masks")
    dataset = SemanticFoodSegDataset(img_dir, mask_dir, transform=get_val_transforms(args.img_size), num_classes=104)
    dataloader = DataLoader(
        dataset, batch_size=args.batch_size, num_workers=args.num_workers, pin_memory=True, collate_fn=collate_fn
    )

    # Create model
    # The model config is hardcoded to match the training script
    model_config = {
        "num_classes": 104,
        "img_size": args.img_size,
        "backbone": {
            "backbone_name": "swin_small_patch4_window7_224",
            "pretrained": False,  # No need to be pretrained for evaluation
            "out_indices": (0, 1, 2, 3),
        },
        "sota": {
            "aspp_out_channels": 256,
            "ppm_out_channels": 512,
            "fusion_out_channels": 512,
        },
        "fpn_out_channels": 256,
    }
    model = SwinFPNASPPPPM(model_config).to(device)
    model.load_state_dict(torch.load(args.model_path, map_location=device))

    print(f"Evaluating model {args.model_path} on the {args.dataset_split} set...")
    miou, macc, aacc = evaluate(model, dataloader, device, 104)

    print(f"Evaluation results on {args.dataset_split} set:")
    print(f"  mIoU: {miou:.4f}")
    print(f"  mAcc: {macc:.4f}")
    print(f"  aAcc: {aacc:.4f}")


if __name__ == "__main__":
    main()
