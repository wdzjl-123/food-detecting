import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

# ======================================================================================
# Focal Loss
# ======================================================================================
class FocalLoss(nn.Module):
    def __init__(self, alpha=0.25, gamma=2, ignore_index=0, reduction='mean'):
        super(FocalLoss, self).__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.ignore_index = ignore_index
        self.reduction = reduction

    def forward(self, inputs, targets):
        ce_loss = F.cross_entropy(inputs, targets, reduction='none', ignore_index=self.ignore_index)
        pt = torch.exp(-ce_loss)
        focal_loss = self.alpha * (1 - pt)**self.gamma * ce_loss

        if self.reduction == 'mean':
            return focal_loss.mean()
        elif self.reduction == 'sum':
            return focal_loss.sum()
        return focal_loss

# ======================================================================================
# Lovasz-Softmax Loss
# Source: https://github.com/bermanmaxim/LovaszSoftmax/blob/master/pytorch/lovasz_losses.py
# ======================================================================================
def lovasz_grad(gt_sorted):
    p = len(gt_sorted)
    gts = gt_sorted.sum()
    intersection = gts - torch.cumsum(gt_sorted, dim=0)
    union = gts + torch.cumsum(1 - gt_sorted, dim=0)
    jaccard = 1. - intersection / union
    if p > 1:
        jaccard[1:p] = jaccard[1:p] - jaccard[0:-1]
    return jaccard

def flatten_probas(probas, labels, ignore=None):
    if probas.dim() == 3:
        probas = probas.unsqueeze(0)
    B, C, H, W = probas.size()
    probas = probas.permute(0, 2, 3, 1).contiguous().view(-1, C)
    labels = labels.view(-1)
    if ignore is None:
        return probas, labels
    valid = (labels != ignore)
    vprobas = probas[valid]
    vlabels = labels[valid]
    return vprobas, vlabels

def lovasz_softmax_flat(probas, labels, classes='present'):
    if probas.numel() == 0:
        return probas.sum() * 0.
    C = probas.size(1)
    losses = []
    class_to_sum = list(range(C)) if classes in ['all', 'present'] else classes
    for c in class_to_sum:
        fg = (labels == c).float()
        if (classes == 'present' and fg.sum() == 0):
            continue
        if C == 1:
            if len(classes) > 1:
                raise ValueError('Sigmoid output possible only with 1 class')
            class_pred = probas[:, 0]
        else:
            class_pred = probas[:, c]
        errors = (fg - class_pred).abs()
        errors_sorted, perm = torch.sort(errors, 0, descending=True)
        perm = perm.data
        fg_sorted = fg[perm]
        losses.append(torch.dot(errors_sorted, lovasz_grad(fg_sorted)))
    
    if len(losses) == 0:
        return torch.tensor(0.0, device=probas.device)
        
    return torch.stack(losses).mean()

class LovaszSoftmax(nn.Module):
    def __init__(self, classes='present', ignore_index=0):
        super(LovaszSoftmax, self).__init__()
        self.classes = classes
        self.ignore_index = ignore_index

    def forward(self, probas, labels):
        return lovasz_softmax_flat(*flatten_probas(probas, labels, self.ignore_index), classes=self.classes)

# ======================================================================================
# Binary Dice Loss (for boundary head)
# ======================================================================================
class BinaryDiceLoss(nn.Module):
    def __init__(self, smooth=1.0):
        super(BinaryDiceLoss, self).__init__()
        self.smooth = smooth

    def forward(self, logits, targets):
        probs = torch.sigmoid(logits)
        
        probs_flat = probs.view(-1)
        targets_flat = targets.view(-1)
        
        intersection = (probs_flat * targets_flat).sum()
        dice_score = (2. * intersection + self.smooth) / (probs_flat.sum() + targets_flat.sum() + self.smooth)
        
        return 1. - dice_score

# ======================================================================================
# Main Segmentation Loss
# ======================================================================================
class SegmentationLoss(nn.Module):
    def __init__(self, num_classes, focal_weight=0.5, lovasz_weight=0.5):
        super().__init__()
        self.num_classes = num_classes
        self.focal_weight = focal_weight
        self.lovasz_weight = lovasz_weight
        # Instance for calculating per-pixel loss for weighting
        self.focal_loss_none = FocalLoss(gamma=2, alpha=0.25, reduction='none')
        # Instance for standard mean reduction (for aux head)
        self.focal_loss_mean = FocalLoss(gamma=2, alpha=0.25, reduction='mean')
        self.lovasz_softmax = LovaszSoftmax()

    def forward(self, logits, masks, weight_map=None):
        total_loss = 0
        loss_components = {}

        # --- Focal Loss with Boundary Weighting ---
        if self.focal_weight > 0:
            # Apply boundary weight map if provided
            if weight_map is not None:
                # Calculate per-pixel loss
                f_loss_per_pixel = self.focal_loss_none(logits, masks)
                # Ensure weight_map is broadcastable to the loss tensor's shape
                weight_map = weight_map.to(f_loss_per_pixel.device)
                f_loss = (f_loss_per_pixel * weight_map).mean()
            else:
                # Use the standard mean loss if no weight map
                f_loss = self.focal_loss_mean(logits, masks)
                
            total_loss += self.focal_weight * f_loss
            loss_components['focal_loss'] = f_loss.item()

        # --- Lovasz-Softmax Loss ---
        if self.lovasz_weight > 0:
            # Lovasz is trickier to weight per-pixel, so we apply it globally for now.
            l_loss = self.lovasz_softmax(probas=F.softmax(logits, dim=1), labels=masks)
            total_loss += self.lovasz_weight * l_loss
            loss_components['lovasz_loss'] = l_loss.item()
            
        return total_loss, loss_components