import numpy as np
import torch
import torch.nn.functional as F
import random
import torch.optim as optim

# ====================================================================
# 1. Metrics Calculator
# ====================================================================

class SegmentationMetrics:
    """
    Computes key metrics for semantic segmentation:
    - Pixel Accuracy
    - Mean Accuracy (per-class accuracy average)
    - Mean Intersection over Union (mIoU)
    - Frequency Weighted Intersection over Union (FWIoU)
    """
    def __init__(self, num_classes):
        self.num_classes = num_classes
        self.confusion_matrix = np.zeros((num_classes, num_classes))

    def _fast_hist(self, label_true, label_pred):
        # Mask to ignore pixels where either the ground truth or prediction is outside the class range
        mask = (label_true >= 0) & (label_true < self.num_classes)
        # Calculate the confusion matrix for the valid pixels
        hist = np.bincount(
            self.num_classes * label_true[mask].astype(int) + label_pred[mask],
            minlength=self.num_classes ** 2,
        ).reshape(self.num_classes, self.num_classes)
        return hist

    def update(self, label_trues, label_preds):
        """
        Update the confusion matrix with a batch of predictions and ground truths.
        Args:
            label_trues (torch.Tensor or np.ndarray): Ground truth masks (N, H, W)
            label_preds (torch.Tensor or np.ndarray): Predicted masks (N, H, W)
        """
        # Convert tensors to numpy arrays if they are not already
        if torch.is_tensor(label_trues):
            label_trues = label_trues.cpu().numpy()
        if torch.is_tensor(label_preds):
            label_preds = label_preds.cpu().numpy()

        for lt, lp in zip(label_trues, label_preds):
            self.confusion_matrix += self._fast_hist(lt.flatten(), lp.flatten())

    def get_scores(self):
        """
        Returns a dictionary of calculated metrics.
        """
        hist = self.confusion_matrix
        # True positives (diagonal)
        tp = np.diag(hist)
        # Sum of predictions for each class (columns)
        sum_pred = hist.sum(axis=0)
        # Sum of ground truths for each class (rows)
        sum_gt = hist.sum(axis=1)

        # Pixel Accuracy
        pixel_acc = tp.sum() / hist.sum()

        # Intersection over Union (IoU) for each class
        with np.errstate(divide='ignore', invalid='ignore'):
            iou = tp / (sum_gt + sum_pred - tp)
        # Mean IoU
        mean_iou = np.nanmean(iou)

        # Per-class Accuracy
        with np.errstate(divide='ignore', invalid='ignore'):
            acc = tp / sum_gt
        # Mean Accuracy
        mean_acc = np.nanmean(acc)

        # Frequency Weighted IoU
        freq = sum_gt / hist.sum()
        fw_iou = (freq[freq > 0] * iou[freq > 0]).sum()

        return {
            'Pixel_Accuracy': pixel_acc,
            'Mean_Accuracy': mean_acc,
            'Mean_IoU': mean_iou,
            'FreqW_IoU': fw_iou,
        }

    def reset(self):
        """
        Resets the confusion matrix to zeros.
        """
        self.confusion_matrix = np.zeros((self.num_classes, self.num_classes))

# ====================================================================
# 2. TTA (Test-Time Augmentation) - for more robust evaluation
# ====================================================================

def tta_inference(model, image, device):
    """
    Performs Test-Time Augmentation by inferring on the original image and its horizontal flip.
    The final prediction is the average of the two.
    """
    # Original image inference
    seg_logits, _, _ = model(image.to(device))
    probs = F.softmax(seg_logits, dim=1)

    # Flipped image inference
    flipped_image = torch.flip(image, dims=[3])
    flipped_seg_logits, _, _ = model(flipped_image.to(device))
    flipped_probs = F.softmax(flipped_seg_logits, dim=1)

    # Un-flip the prediction and average
    final_probs = (probs + torch.flip(flipped_probs, dims=[3])) / 2.0

    return final_probs

# ====================================================================
# 3. Training Helpers
# ====================================================================

def set_seed(seed=42):
    """Sets the seed for reproducibility."""
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)  # if you are using multi-GPU.
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def get_optimizer(model, name='AdamW', lr=1e-4, weight_decay=1e-2):
    """Returns an optimizer instance."""
    if name == 'Adam':
        return optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    elif name == 'AdamW':
        return optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    else:
        raise ValueError(f"Optimizer {name} not supported.")

def get_scheduler(optimizer, name='CosineAnnealingLR', epochs=100):
    """Returns a learning rate scheduler instance."""
    if name == 'CosineAnnealingLR':
        return optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-6)
    elif name == 'StepLR':
        return optim.lr_scheduler.StepLR(optimizer, step_size=int(0.1 * epochs), gamma=0.1)
    else:
        raise ValueError(f"Scheduler {name} not supported.")
