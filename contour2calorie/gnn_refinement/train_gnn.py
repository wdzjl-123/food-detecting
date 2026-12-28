# contour2calorie/gnn_refinement/train_gnn.py
import argparse
import os
import sys

import albumentations as A
import numpy as np
import torch
import torch.nn.functional as F
from albumentations.pytorch import ToTensorV2
from torch import nn
from torch.utils.data import DataLoader
from tqdm import tqdm

# --- Path Setup ---
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

# --- Module Imports ---
from gnn_model import FeatureExtractor, GNNRefinementNet

from contour2calorie.train_efficient_unet import (
    FoodSegDataset,
    calculate_hausdorff_distance,
    calculate_metrics,
    contours_to_masks,
    masks_to_contours,
)
from snake_food_segmentation.models.efficient_unet_snake import EfficientUNetSnake


# =================================================================================
# 1. Chamfer Distance Loss
# =================================================================================
class ChamferDistanceLoss(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, points1, points2):
        diff = points1.unsqueeze(2) - points2.unsqueeze(1)
        dist_matrix = torch.sum(diff * diff, dim=-1)
        dist_p1_to_p2, _ = torch.min(dist_matrix, dim=2)
        dist_p2_to_p1, _ = torch.min(dist_matrix, dim=1)
        return dist_p1_to_p2.mean() + dist_p2_to_p1.mean()


# =================================================================================
# 2. Hybrid Segmentation Loss
# =================================================================================
class SegmentationLoss(nn.Module):
    def __init__(self):
        super().__init__()
        self.bce_loss = nn.BCEWithLogitsLoss()
        # A simple Dice Loss implementation
        self.dice_loss = lambda pred, target: 1 - (2.0 * (pred * target).sum() + 1) / (pred.sum() + target.sum() + 1)

    def forward(self, pred_logits, gt_mask):
        pred = torch.sigmoid(pred_logits)
        loss_bce = self.bce_loss(pred_logits, gt_mask)
        loss_dice = self.dice_loss(pred, gt_mask)
        return 0.8 * loss_bce + 0.2 * loss_dice


# =================================================================================
# 3. Complete Hybrid Model (U-Net + GNN)
# =================================================================================
class UNetWithGNNRefiner(nn.Module):
    def __init__(self, unet_checkpoint_path, unet_iterations=1, num_points=128):
        super().__init__()
        self.num_points = num_points
        self.unet = EfficientUNetSnake(iterations=unet_iterations, num_points=self.num_points)
        print(f"Loading pretrained UNet from: {unet_checkpoint_path}")
        self.unet.load_state_dict(torch.load(unet_checkpoint_path, map_location="cpu"))

        self.feature_extractor = FeatureExtractor()
        # U-Net decoder channels for efficientnet-b3 based model are (256, 128, 64, 32), as the decoder has 4 blocks.
        # We sample from the last two stages (highest resolution), which have 64 and 32 channels respectively.
        gnn_input_dim = 64 + 32
        self.gnn_refiner = GNNRefinementNet(input_feature_dim=gnn_input_dim)

    def forward(self, x):
        with torch.no_grad():
            self.unet.eval()
            unet_features = self.unet.encoder(x)
            decoder_outputs = self.unet.decoder(unet_features)
            final_decoder_feature = decoder_outputs[-1]
            logits = self.unet.segmentation_head(final_decoder_feature)
            upsampled_logits = F.interpolate(logits, size=x.shape[2:], mode="bilinear", align_corners=False)
            coarse_mask = torch.sigmoid(upsampled_logits)
            binary_mask = (coarse_mask > 0.5).float()
            initial_contours = masks_to_contours(binary_mask, self.num_points)

        features_to_sample = [decoder_outputs[-1], decoder_outputs[-2]]
        contour_features = self.feature_extractor(features_to_sample, initial_contours)

        offsets = self.gnn_refiner(initial_contours, contour_features)
        refined_contours = initial_contours + offsets

        return upsampled_logits, refined_contours


# =================================================================================
# 4. Training and Validation Loops
# =================================================================================
def train_gnn_epoch(data_loader, model, optimizer, loss_fn, device):
    model.train()
    total_loss = 0
    loop = tqdm(data_loader, desc="Training GNN")
    for images, gt_masks in loop:
        images, gt_masks = images.to(device), gt_masks.to(device)

        with torch.no_grad():
            _, _refined_contours_pred = model(images)
            gt_contours = masks_to_contours(gt_masks, model.num_points)

        # Re-run forward pass with gradients for GNN
        model.gnn_refiner.train()
        _, refined_contours_pred_grad = model(images)

        loss = loss_fn(refined_contours_pred_grad, gt_contours)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item()
        loop.set_postfix(loss=loss.item())
    return total_loss / len(data_loader)


def validate_model(data_loader, model, seg_loss_fn, refine_loss_fn, device):
    model.eval()
    total_seg_loss, total_refine_loss = 0, 0
    all_metrics = {"unet_iou": [], "refined_iou": [], "refined_hd": []}

    loop = tqdm(data_loader, desc="Validating")
    with torch.no_grad():
        for images, gt_masks in loop:
            images, gt_masks = images.to(device), gt_masks.to(device)

            pred_logits, refined_contours = model(images)

            # Losses
            total_seg_loss += seg_loss_fn(pred_logits, gt_masks).item()
            gt_contours = masks_to_contours(gt_masks, model.num_points)
            total_refine_loss += refine_loss_fn(refined_contours, gt_contours).item()

            # Metrics
            unet_masks = (torch.sigmoid(pred_logits) > 0.5).float()
            refined_masks = contours_to_masks(refined_contours, images.shape[2:])

            for i in range(images.size(0)):
                unet_iou, _, _, _ = calculate_metrics(unet_masks[i], gt_masks[i])
                refined_iou, _, _, _ = calculate_metrics(refined_masks[i], gt_masks[i])
                hd = calculate_hausdorff_distance(refined_contours[i], gt_contours[i])

                all_metrics["unet_iou"].append(unet_iou)
                all_metrics["refined_iou"].append(refined_iou)
                if not np.isnan(hd):
                    all_metrics["refined_hd"].append(hd)

    avg_metrics = {key: np.mean(values) if values else 0 for key, values in all_metrics.items()}
    avg_metrics["seg_loss"] = total_seg_loss / len(data_loader)
    avg_metrics["refine_loss"] = total_refine_loss / len(data_loader)
    return avg_metrics


# =================================================================================
# 5. Main Function
# =================================================================================
def main(args):
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    DATA_DIR = "/home/wdzjl/ultralytics/datasets/FoodSeg103_prepared/"
    TRAIN_IMG_DIR = os.path.join(DATA_DIR, "train/images/")
    TRAIN_MASK_DIR = os.path.join(DATA_DIR, "train/masks/")
    VAL_IMG_DIR = os.path.join(DATA_DIR, "validation/images/")
    VAL_MASK_DIR = os.path.join(DATA_DIR, "validation/masks/")

    transform = A.Compose(
        [
            A.Resize(256, 256),
            A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ToTensorV2(),
        ]
    )
    train_ds = FoodSegDataset(TRAIN_IMG_DIR, TRAIN_MASK_DIR, transform=transform)
    val_ds = FoodSegDataset(VAL_IMG_DIR, VAL_MASK_DIR, transform=transform)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=4, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=4)

    model = UNetWithGNNRefiner(unet_checkpoint_path=args.unet_checkpoint).to(DEVICE)
    seg_loss_fn = SegmentationLoss()
    refine_loss_fn = ChamferDistanceLoss()

    # --- Stage 1: Pre-training GNN ---
    print("\n--- Stage 1: Pre-training GNN Refinement Network ---")
    optimizer_gnn = torch.optim.Adam(model.gnn_refiner.parameters(), lr=args.lr_gnn)
    for epoch in range(args.epochs_gnn):
        train_gnn_epoch(train_loader, model, optimizer_gnn, refine_loss_fn, DEVICE)

    print("--- GNN Pre-training Finished ---")

    # --- Stage 2: End-to-End Fine-tuning ---
    print("\n--- Stage 2: End-to-End Fine-tuning ---")
    model.unet.train()  # Set unet to train mode
    optimizer_finetune = torch.optim.Adam(model.parameters(), lr=args.lr_finetune)
    best_refined_iou = -1.0

    for epoch in range(args.epochs_finetune):
        model.train()
        loop = tqdm(train_loader, desc=f"Finetune Epoch {epoch + 1}/{args.epochs_finetune}")
        for images, gt_masks in loop:
            images, gt_masks = images.to(DEVICE), gt_masks.to(DEVICE)

            pred_logits, refined_contours = model(images)

            loss_seg = seg_loss_fn(pred_logits, gt_masks)
            gt_contours = masks_to_contours(gt_masks, model.num_points)
            loss_refine = refine_loss_fn(refined_contours, gt_contours)

            total_loss = args.lambda_seg * loss_seg + args.lambda_refine * loss_refine

            optimizer_finetune.zero_grad()
            total_loss.backward()
            optimizer_finetune.step()
            loop.set_postfix(loss=total_loss.item())

        # Validation
        val_metrics = validate_model(val_loader, model, seg_loss_fn, refine_loss_fn, DEVICE)
        print(
            f"Validation - UNet IoU: {val_metrics['unet_iou']:.4f}, Refined IoU: {val_metrics['refined_iou']:.4f}, Refined HD: {val_metrics['refined_hd']:.4f}"
        )

        if val_metrics["refined_iou"] > best_refined_iou:
            best_refined_iou = val_metrics["refined_iou"]
            print(f"✨ New best model saved with Refined IoU: {best_refined_iou:.4f}")
            torch.save(model.state_dict(), args.save_path)

    print("--- End-to-End Fine-tuning Finished ---")
    print(f"Best model saved to {args.save_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train UNet with GNN Refinement")
    parser.add_argument(
        "--unet_checkpoint",
        type=str,
        default="/home/wdzjl/ultralytics/contour2calorie/snake_iters_1_scale_5.0.pth",
        help="Path to the pretrained EfficientUNetSnake model.",
    )
    parser.add_argument(
        "--save_path",
        type=str,
        default="contour2calorie/gnn_refinement/gnn_refined_model_best.pth",
        help="Path to save the best fine-tuned model.",
    )
    parser.add_argument("--lr_gnn", type=float, default=1e-4)
    parser.add_argument("--lr_finetune", type=float, default=1e-5)
    parser.add_argument("--epochs_gnn", type=int, default=10)
    parser.add_argument("--epochs_finetune", type=int, default=50)
    parser.add_argument("--lambda_seg", type=float, default=1.0)
    parser.add_argument("--lambda_refine", type=float, default=0.5)
    parser.add_argument("--batch_size", type=int, default=4)

    # Check for PyG installation
    try:
        import torch_geometric
    except ImportError:
        print("Error: PyTorch Geometric is not installed. Please install it.")
        print("pip install torch_geometric")
        sys.exit(1)

    main(parser.parse_args())
