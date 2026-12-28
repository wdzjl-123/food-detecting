import torch
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment
from torch import nn

# --- Individual Loss Components ---


class FocalLoss(nn.Module):
    def __init__(self, alpha=0.25, gamma=2.0, reduction="mean"):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction

    def forward(self, inputs, targets):
        BCE_loss = F.binary_cross_entropy_with_logits(inputs, targets, reduction="none")
        pt = torch.exp(-BCE_loss)
        F_loss = self.alpha * (1 - pt) ** self.gamma * BCE_loss
        if self.reduction == "mean":
            return torch.mean(F_loss)
        return F_loss.sum() if self.reduction == "sum" else F_loss


class DiceLoss(nn.Module):
    def __init__(self, smooth=1.0):
        super().__init__()
        self.smooth = smooth

    def forward(self, inputs, targets):
        inputs = torch.sigmoid(inputs)
        inputs = inputs.view(-1)
        targets = targets.view(-1)
        intersection = (inputs * targets).sum()
        dice = (2.0 * intersection + self.smooth) / (inputs.sum() + targets.sum() + self.smooth)
        return 1 - dice


# --- Hungarian Matcher ---


class HungarianMatcher(nn.Module):
    def __init__(self, cost_class: float = 1, cost_mask: float = 1, cost_dice: float = 1):
        super().__init__()
        self.cost_class = cost_class
        self.cost_mask = cost_mask
        self.cost_dice = cost_dice

    @torch.no_grad()
    def forward(self, outputs, targets):
        bs, _num_queries = outputs["pred_logits"].shape[:2]
        indices = []
        for i in range(bs):
            out_prob = outputs["pred_logits"][i].softmax(-1)
            out_mask = outputs["pred_masks"][i]
            tgt_ids = targets[i]["labels"]

            # Handle cases with no ground truth objects
            if len(tgt_ids) == 0:
                indices.append((torch.tensor([], dtype=torch.int64), torch.tensor([], dtype=torch.int64)))
                continue

            tgt_mask = targets[i]["masks"].float()

            # Downsample gt masks to match prediction resolution
            tgt_mask = F.interpolate(tgt_mask.unsqueeze(0), size=out_mask.shape[-2:], mode="nearest").squeeze(0)

            # Convert prediction masks to probabilities
            out_mask = out_mask.sigmoid()

            # Compute the classification cost
            cost_class = -out_prob[:, tgt_ids]

            # Compute the mask costs
            out_mask_flat = out_mask.flatten(1)
            tgt_mask_flat = tgt_mask.flatten(1)
            cost_mask = torch.cdist(out_mask_flat, tgt_mask_flat, p=1)
            cost_dice = 1 - (2 * (out_mask_flat @ tgt_mask_flat.T)) / (
                out_mask_flat.sum(1, keepdim=True) + tgt_mask_flat.sum(1, keepdim=True).T + 1e-6
            )

            C = self.cost_mask * cost_mask + self.cost_class * cost_class + self.cost_dice * cost_dice

            # Check for invalid values and replace them
            if not torch.isfinite(C).all():
                print("WARNING: Cost matrix contains invalid values. Replacing with a large number.")
                C = torch.nan_to_num(C, nan=1e6, posinf=1e6, neginf=-1e6)

            C = C.cpu()

            row_ind, col_ind = linear_sum_assignment(C)
            indices.append((row_ind, col_ind))
        return [(torch.as_tensor(i, dtype=torch.int64), torch.as_tensor(j, dtype=torch.int64)) for i, j in indices]


# --- Main Loss Class ---

from .lovasz_loss import LovaszSoftmax


class GourmetLoss(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.matcher = HungarianMatcher(
            cost_class=config.get("cost_class", 2.0),
            cost_mask=config.get("cost_mask", 5.0),
            cost_dice=config.get("cost_dice", 5.0),
        )
        self.weights = config.get("weights", {"loss_ce": 2.0, "loss_mask": 5.0, "loss_dice": 5.0, "loss_edge": 1.0})
        self.num_classes = config.get("num_classes", 104)
        self.eos_coef = config.get("eos_coef", 0.1)  # Weight for no-object class
        self.lovasz = LovaszSoftmax(ignore=self.num_classes)
        empty_weight = torch.ones(self.num_classes + 1)
        empty_weight[-1] = self.eos_coef
        self.register_buffer("empty_weight", empty_weight)

    def loss_labels(self, outputs, targets, indices):
        src_logits = outputs["pred_logits"]
        idx = self._get_src_permutation_idx(indices)
        target_classes_o = torch.cat([t["labels"][J] for t, (_, J) in zip(targets, indices)])
        target_classes = torch.full(src_logits.shape[:2], self.num_classes, dtype=torch.int64, device=src_logits.device)
        target_classes[idx] = target_classes_o
        loss_ce = F.cross_entropy(src_logits.transpose(1, 2), target_classes, self.empty_weight)
        return {"loss_ce": loss_ce}

    def loss_masks(self, outputs, targets, indices):
        src_idx = self._get_src_permutation_idx(indices)
        self._get_tgt_permutation_idx(indices)
        src_masks = outputs["pred_masks"][src_idx]
        target_masks = torch.cat([t["masks"][i] for t, (_, i) in zip(targets, indices)]).to(src_masks)

        # Downsample target masks to match prediction resolution
        target_masks = F.interpolate(
            target_masks.unsqueeze(1).float(), size=src_masks.shape[-2:], mode="nearest"
        ).squeeze(1)

        loss_mask = F.binary_cross_entropy_with_logits(src_masks, target_masks.float(), reduction="mean")
        loss_dice = DiceLoss()(src_masks, target_masks.float())
        return {"loss_mask": loss_mask, "loss_dice": loss_dice}

    def loss_edges(self, outputs, targets):
        # This loss does not depend on matching
        edge_loss = nn.BCEWithLogitsLoss()
        # Create edge targets from masks
        gt_edges = torch.stack(
            [
                F.max_pool2d(t["masks"].any(0).float().unsqueeze(0), 3, 1, 1) - t["masks"].any(0).float().unsqueeze(0)
                for t in targets
            ]
        )

        # Downsample ground truth edges to match prediction resolution
        gt_edges = F.interpolate(gt_edges, size=outputs["pred_edges"].shape[-2:], mode="nearest")

        return {"loss_edge": edge_loss(outputs["pred_edges"], gt_edges)}

    def _get_src_permutation_idx(self, indices):
        batch_idx = torch.cat([torch.full_like(src, i) for i, (src, _) in enumerate(indices)])
        src_idx = torch.cat([src for (src, _) in indices])
        return batch_idx, src_idx

    def _get_tgt_permutation_idx(self, indices):
        batch_idx = torch.cat([torch.full_like(tgt, i) for i, (_, tgt) in enumerate(indices)])
        tgt_idx = torch.cat([tgt for (_, tgt) in indices])
        return batch_idx, tgt_idx

    def forward(self, outputs, targets):
        indices = self.matcher(outputs, targets)
        losses = {}
        losses.update(self.loss_labels(outputs, targets, indices))
        losses.update(self.loss_masks(outputs, targets, indices))
        losses.update(self.loss_edges(outputs, targets))

        # Add Lovasz-Softmax loss
        src_logits = outputs["pred_logits"]
        target_classes = torch.full(src_logits.shape[:2], self.num_classes, dtype=torch.int64, device=src_logits.device)
        idx = self._get_src_permutation_idx(indices)
        target_classes_o = torch.cat([t["labels"][J] for t, (_, J) in zip(targets, indices)])
        target_classes[idx] = target_classes_o
        loss_lovasz = self.lovasz(F.softmax(src_logits, dim=-1), target_classes)
        losses["loss_lovasz"] = loss_lovasz

        total_loss = sum(losses[k] * self.weights.get(k, 1.0) for k in losses if k != "total_loss")
        losses["total_loss"] = total_loss
        return losses
