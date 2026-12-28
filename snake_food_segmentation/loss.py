# loss.py
import torch
from torch import nn


class DiceLoss(nn.Module):
    def __init__(self, smooth=1.0):
        super().__init__()
        self.smooth = smooth

    def forward(self, pred, target):
        pred = pred.contiguous().view(-1)
        target = target.contiguous().view(-1)
        intersection = (pred * target).sum()
        return 1 - (2.0 * intersection + self.smooth) / (pred.sum() + target.sum() + self.smooth)


def chamfer_distance(p1, p2):
    p1 = p1.unsqueeze(2)
    p2 = p2.unsqueeze(1)
    dist = torch.sum((p1 - p2) ** 2, dim=-1)
    min_dist_1, _ = torch.min(dist, dim=2)
    min_dist_2, _ = torch.min(dist, dim=1)
    return torch.mean(min_dist_1) + torch.mean(min_dist_2)


class HybridLoss(nn.Module):
    def __init__(self, seg_weight=1.0, snake_weight=0.0001):
        super().__init__()
        self.seg_weight = seg_weight
        self.snake_weight = snake_weight
        self.dice_loss = DiceLoss()

    def forward(self, coarse_mask_pred, final_contour_pred, gt_mask, gt_contour):
        loss_seg = self.dice_loss(coarse_mask_pred, gt_mask)
        loss_snake = chamfer_distance(final_contour_pred, gt_contour)
        total_loss = self.seg_weight * loss_seg + self.snake_weight * loss_snake
        return total_loss, loss_seg, loss_snake
