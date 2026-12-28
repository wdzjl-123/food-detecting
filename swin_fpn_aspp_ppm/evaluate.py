import torch
import torch.nn.functional as F
from tqdm import tqdm
import numpy as np
import torch.distributed as dist

from .model import SwinFPNASPPPPM # Updated model name

def reduce_tensor(tensor):
    rt = tensor.clone()
    dist.all_reduce(rt, op=dist.ReduceOp.SUM)
    rt /= dist.get_world_size()
    return rt

def calculate_metrics(predictions, targets, num_classes, ignore_index=255):
    # Ensure predictions and targets are on CPU for numpy operations
    predictions = predictions.cpu().numpy()
    targets = targets.cpu().numpy()

    # Filter out ignore_index
    valid_pixels = (targets != ignore_index)
    predictions = predictions[valid_pixels]
    targets = targets[valid_pixels]

    if targets.size == 0:
        return 0.0, 0.0, 0.0 # No valid pixels to evaluate

    # Overall accuracy (pixel accuracy)
    aacc = np.sum(predictions == targets) / targets.size

    # Per-class accuracy and IoU
    intersection = np.zeros(num_classes)
    union = np.zeros(num_classes)
    target_count = np.zeros(num_classes)

    for cls in range(num_classes):
        # Intersection: pixels where both prediction and target are 'cls'
        intersection[cls] = np.sum((predictions == cls) & (targets == cls))
        # Union: pixels where either prediction or target is 'cls'
        union[cls] = np.sum((predictions == cls) | (targets == cls))
        # Target count: pixels where target is 'cls'
        target_count[cls] = np.sum(targets == cls)

    # Mean accuracy (mAcc)
    # Avoid division by zero for classes not present in targets
    class_accuracies = np.where(target_count > 0, intersection / target_count, np.nan)
    macc = np.nanmean(class_accuracies) # Mean of valid class accuracies

    # Mean IoU (mIoU)
    # Avoid division by zero for classes not present in targets or where union is zero
    iou_per_class = np.where(union > 0, intersection / union, np.nan)
    miou = np.nanmean(iou_per_class) # Mean of valid class IoUs

    return miou, macc, aacc

def evaluate(model, val_loader, device, num_classes):
    model.eval()
    total_miou = 0.0
    total_macc = 0.0
    total_aacc = 0.0
    num_batches = 0

    with torch.no_grad():
        progress_bar = tqdm(val_loader, desc="Evaluating", disable=dist.get_rank() != 0)
        for images, masks, _, _ in progress_bar: # Ignore boundary and img_paths for evaluation
            images = images.to(device, non_blocking=True)
            masks = masks.to(device, non_blocking=True)

            seg_logits = model(images) # Only need seg_logits for evaluation
            predictions = torch.argmax(seg_logits, dim=1)

            # Calculate metrics for current batch
            batch_miou, batch_macc, batch_aacc = calculate_metrics(predictions, masks, num_classes)

            # Accumulate metrics
            total_miou += batch_miou
            total_macc += batch_macc
            total_aacc += batch_aacc
            num_batches += 1

    # Reduce metrics across all processes
    total_miou = reduce_tensor(torch.tensor(total_miou, device=device, dtype=torch.float)).item()
    total_macc = reduce_tensor(torch.tensor(total_macc, device=device, dtype=torch.float)).item()
    total_aacc = reduce_tensor(torch.tensor(total_aacc, device=device, dtype=torch.float)).item()
    num_batches = reduce_tensor(torch.tensor(num_batches, device=device, dtype=torch.float)).item()

    # Average metrics
    avg_miou = total_miou / num_batches if num_batches > 0 else 0.0
    avg_macc = total_macc / num_batches if num_batches > 0 else 0.0
    avg_aacc = total_aacc / num_batches if num_batches > 0 else 0.0

    return avg_miou, avg_macc, avg_aacc