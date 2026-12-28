import argparse
import os

import torch
import yaml
from torch.utils.data import DataLoader
from torchmetrics import Accuracy, JaccardIndex
from tqdm import tqdm

from .dataset import SemanticFoodSegDataset, get_val_transforms
from .model import SwinFPNASPPPPM


def evaluate(model, dataloader, device, num_classes):
    model.eval()
    jaccard = JaccardIndex(task="multiclass", num_classes=num_classes, ignore_index=0).to(device)
    accuracy_mean = Accuracy(task="multiclass", num_classes=num_classes, average="macro", ignore_index=0).to(device)
    accuracy_all = Accuracy(task="multiclass", num_classes=num_classes, average="micro", ignore_index=0).to(device)

    with torch.no_grad():
        # Correctly unpack 5 items from the dataloader
        for images, masks, _, _, _ in tqdm(dataloader, desc="Evaluating"):
            images = images.to(device)
            # Ensure masks are of type Long for the loss function
            masks = masks.to(device, dtype=torch.long)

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
        help="Path to the trained model weights.",
        default="swin_fpn_aspp_ppm_adaptive_fpn/train_swin_base_msdeform_attn/swin_msdeform_attn_best.pth",
    )
    parser.add_argument("--data_config", type=str, default="data.yaml", help="Path to the data config file.")
    parser.add_argument(
        "--dataset_split",
        type=str,
        default="val",
        choices=["train", "val", "test"],
        help="Dataset split to evaluate on.",
    )
    parser.add_argument("--img_size", type=int, default=640, help="Image size for evaluation.")
    parser.add_argument("--batch_size", type=int, default=10, help="Batch size for evaluation.")
    parser.add_argument("--num_workers", type=int, default=8, help="Number of workers for data loading.")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"

    with open(args.data_config) as f:
        data_config = yaml.safe_load(f)

    # Define a simple collate function for validation/testing
    def collate_fn_val(batch):
        images, masks, boundaries, weight_maps, img_names = zip(*batch)
        return (
            torch.stack(images, 0),
            torch.stack(masks, 0),
            torch.stack(boundaries, 0),
            torch.stack(weight_maps, 0),
            img_names,
        )

    # Create dataset
    img_dir = os.path.join(data_config["path"], data_config[args.dataset_split])
    mask_dir = img_dir.replace("images", "masks")
    dataset = SemanticFoodSegDataset(img_dir, mask_dir, transform=get_val_transforms(args.img_size), num_classes=104)
    dataloader = DataLoader(
        dataset, batch_size=args.batch_size, num_workers=args.num_workers, pin_memory=True, collate_fn=collate_fn_val
    )

    # Create model with the correct config, including top_k_ratio
    model_config = {
        "num_classes": 104,
        "img_size": args.img_size,
        "backbone": {
            "backbone_name": "swin_base_patch4_window7_224",
            "pretrained": False,  # No need to be pretrained for evaluation
            "out_indices": (0, 1, 2, 3),
        },
        "sota": {
            "aspp_out_channels": 256,
            "ppm_out_channels": 512,
            "fusion_out_channels": 512,
        },
        "fpn_out_channels": 256,
        "top_k_ratio": 0.2,  # Added to match the trained model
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
