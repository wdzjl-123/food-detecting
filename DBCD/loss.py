import torch
import torch.nn as nn
import torch.nn.functional as F

# ====================================================================
# 1. Dice Loss for Segmentation
# ====================================================================

class DiceLoss(nn.Module):
    """
    Dice Loss, a popular loss function for semantic segmentation.
    It measures the overlap between the predicted and ground truth masks.
    """
    def __init__(self, smooth=1e-6, ignore_index=255):
        super(DiceLoss, self).__init__()
        self.smooth = smooth
        self.ignore_index = ignore_index

    def forward(self, logits, targets):
        # Apply softmax to get probabilities
        probs = F.softmax(logits, dim=1)
        num_classes = logits.shape[1]

        # One-hot encode the target mask
        if len(targets.shape) == 3:
            targets_one_hot = F.one_hot(targets, num_classes=num_classes).permute(0, 3, 1, 2)
        else: # Already one-hot
            targets_one_hot = targets

        # Create a mask to ignore specified index
        mask = (targets != self.ignore_index).unsqueeze(1)

        # Flatten predictions and targets
        probs_flat = probs.flatten(2)
        targets_flat = targets_one_hot.flatten(2)
        mask_flat = mask.flatten(2)

        # Apply the mask
        probs_flat = probs_flat * mask_flat
        targets_flat = targets_flat * mask_flat

        # Calculate intersection and union
        intersection = (probs_flat * targets_flat).sum(2)
        union = probs_flat.sum(2) + targets_flat.sum(2)

        # Calculate Dice score and Dice loss
        dice_score = (2. * intersection + self.smooth) / (union + self.smooth)
        dice_loss = 1 - dice_score.mean()

        return dice_loss

# ====================================================================
# 2. Combined Loss for the DBCD Model
# ====================================================================

class DBCDLoss(nn.Module):
    """
    A combined loss function for the DBCD model, which has three outputs:
    1. Main segmentation logits
    2. Boundary logits
    3. Auxiliary segmentation logits
    """
    def __init__(self, num_classes, seg_weight=1.0, boundary_weight=10.0, aux_weight=0.4, ignore_index=255):
        super(DBCDLoss, self).__init__()
        self.num_classes = num_classes
        self.seg_weight = seg_weight
        self.boundary_weight = boundary_weight
        self.aux_weight = aux_weight
        self.ignore_index = ignore_index

        # Loss for main segmentation output (a mix of CrossEntropy and Dice)
        self.ce_loss = nn.CrossEntropyLoss(ignore_index=self.ignore_index)
        self.dice_loss = DiceLoss(ignore_index=self.ignore_index)

        # Loss for the boundary prediction (binary cross-entropy)
        self.bce_loss = nn.BCEWithLogitsLoss()

        print(f"DBCDLoss initialized with weights: Seg={seg_weight}, Boundary={boundary_weight}, Aux={aux_weight}")

    def forward(self, seg_logits, boundary_logits, aux_logits, seg_targets, boundary_targets):
        # --- Main Segmentation Loss ---
        # Note: Don't use softmax before CE loss, it's included.
        loss_ce = self.ce_loss(seg_logits, seg_targets)
        loss_dice = self.dice_loss(seg_logits, seg_targets)
        loss_seg = loss_ce + loss_dice

        # --- Boundary Loss ---
        # Ensure boundary targets are float for BCE loss
        loss_boundary = self.bce_loss(boundary_logits, boundary_targets.float())

        # --- Auxiliary Segmentation Loss ---
        loss_aux = self.ce_loss(aux_logits, seg_targets)

        # --- Total Weighted Loss ---
        total_loss = (
            self.seg_weight * loss_seg + 
            self.boundary_weight * loss_boundary + 
            self.aux_weight * loss_aux
        )

        # Return individual components for logging
        return total_loss, {
            'loss_seg': loss_seg.item(),
            'loss_boundary': loss_boundary.item(),
            'loss_aux': loss_aux.item(),
            'loss_total': total_loss.item()
        }
