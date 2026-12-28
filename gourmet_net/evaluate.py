import logging
import os
import sys

import torch
import torch.nn.functional as F
import torchmetrics
import yaml
from torch.utils.data import DataLoader
from tqdm import tqdm

from .dataset import FoodSegDataset, collate_fn, get_val_transforms
from .model import GourmetNet


def evaluate(model, dataloader, device):
    model.eval()

    all_preds = []
    all_gts = []

    progress_bar = tqdm(dataloader, desc="Evaluating", leave=False)

    with torch.no_grad():
        for images, targets in progress_bar:
            images = images.to(device)

            outputs = model(images)
            pred_masks = outputs["pred_masks"]
            pred_logits = outputs["pred_logits"]

            if targets and "masks" in targets[0] and targets[0]["masks"].numel() > 0:
                target_shape = targets[0]["masks"].shape[-2:]
            else:
                target_shape = (images.shape[-2], images.shape[-1])

            pred_masks_upsampled = F.interpolate(pred_masks, size=target_shape, mode="bilinear", align_corners=False)
            pred_probs = pred_logits.softmax(-1)

            batch_semantic_maps = []
            for i in range(pred_masks_upsampled.shape[0]):
                semantic_map = torch.einsum("qhw,qc->chw", pred_masks_upsampled[i], pred_probs[i, :, :-1])
                batch_semantic_maps.append(semantic_map)

            final_pred_logits = torch.stack(batch_semantic_maps)
            final_pred = final_pred_logits.argmax(dim=1)

            gt_masks = []
            for target in targets:
                h, w = final_pred.shape[-2:]
                semantic_mask = torch.zeros((h, w), dtype=torch.long, device=device)
                for mask, label in zip(target["masks"], target["labels"]):
                    resized_mask = (
                        F.interpolate(mask.unsqueeze(0).unsqueeze(0).float(), size=(h, w), mode="nearest")
                        .squeeze()
                        .bool()
                    )
                    semantic_mask[resized_mask] = label.item()
                gt_masks.append(semantic_mask)

            final_gt = torch.stack(gt_masks)

            all_preds.append(final_pred.cpu())
            all_gts.append(final_gt.cpu())

    return all_preds, all_gts


if __name__ == "__main__":
    # --- Setup Logging ---
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logging.info(f"Using device: {device}")

    # --- Configuration ---
    # Load data.yaml
    with open("data.yaml") as f:
        data_config = yaml.safe_load(f)

    # Define model configuration (should match train.py's model config)
    model_config = {
        "batch_size": 16,  # Adjust as per your GPU memory
        "img_size": 448,
        "num_workers": 8,
        "model": {
            "backbone": {
                "backbone_name": "convnext_base.fb_in22k",
                "pretrained": False,
            },
            "neck": {
                "out_channels": 256,
                "num_bifpn_layers": 3,
            },
            "head": {
                "num_classes": 104,
                "num_queries": 100,
                "num_decoder_layers": 8,
            },
        },
    }

    # Path to the trained model weights
    weights_path = "gourmetnet_best.pth"  # Adjust if your saved model has a different name

    # --- Instantiate Model ---
    from .model import GourmetNet  # Import model here

    model = GourmetNet(model_config["model"]).to(device)

    # Load trained weights
    if os.path.exists(weights_path):
        logging.info(f"Loading model weights from {weights_path}")
        model.load_state_dict(torch.load(weights_path, map_location=device))
    else:
        logging.error(f"Error: Model weights not found at {weights_path}. Please train the model first.")
        sys.exit()

    # --- Prepare Test DataLoader ---
    test_img_dir = os.path.join(data_config["path"], data_config["test"])
    test_mask_dir = test_img_dir.replace("images", "masks")

    test_transform = get_val_transforms(img_size=model_config["img_size"])
    test_dataset = FoodSegDataset(test_img_dir, test_mask_dir, transform=test_transform)
    test_loader = DataLoader(
        test_dataset,
        batch_size=8,  # Increased for 2x96GB GPUs (instance segmentation)
        shuffle=False,
        num_workers=model_config["num_workers"],
        pin_memory=True,
        collate_fn=collate_fn,
    )

    # --- Run Evaluation ---
    logging.info("\n--- Running Evaluation on Test Set ---")
    # For GourmetNet, evaluate returns all_preds, all_gts which need to be processed by torchmetrics
    all_preds, all_gts = evaluate(model, test_loader, device)

    final_preds = torch.cat(all_preds)
    final_gts = torch.cat(all_gts)

    jaccard = torchmetrics.JaccardIndex(
        task="multiclass", num_classes=model_config["model"]["head"]["num_classes"] + 1
    ).to(device)
    accuracy = torchmetrics.Accuracy(
        task="multiclass", num_classes=model_config["model"]["head"]["num_classes"] + 1
    ).to(device)

    miou = jaccard(final_preds.to(device), final_gts.to(device))
    macc = accuracy(final_preds.to(device), final_gts.to(device))

    logging.info("\n--- Evaluation Results ---")
    logging.info(f"Test mIoU: {miou.item():.4f}")
    logging.info(f"Test mAcc: {macc.item():.4f}")
