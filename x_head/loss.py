import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

def get_edge_map(mask, kernel_size=3):
    """
    Generates an edge map from a binary mask using morphological operations.
    Args:
        mask (torch.Tensor): Binary mask tensor (B, 1, H, W).
        kernel_size (int): Size of the kernel for dilation/erosion.
    Returns:
        torch.Tensor: Edge map tensor (B, 1, H, W).
    """
    if mask.ndim == 3: # Add channel dimension if missing
        mask = mask.unsqueeze(1)

    kernel = torch.ones(1, 1, kernel_size, kernel_size, device=mask.device)
    
    # Dilate and erode the mask
    dilated_mask = F.conv2d(mask.float(), kernel, padding=kernel_size // 2)
    eroded_mask = F.conv2d(mask.float(), kernel, padding=kernel_size // 2)

    # Convert to binary
    dilated_mask = (dilated_mask > 0).float()
    eroded_mask = (eroded_mask > 0).float()

    # Edge is the difference between dilated and eroded
    edge_map = dilated_mask - eroded_mask
    return edge_map

class XHeadLoss(nn.Module):
    def __init__(self, lambda_bnd=1.0, lambda_aux=0.4, lambda_scale_entropy=0.01, lambda_proto=0.1,
                 num_classes=104, ignore_index=255, proto_k=2):
        super().__init__()
        self.lambda_bnd = lambda_bnd
        self.lambda_aux = lambda_aux
        self.lambda_scale_entropy = lambda_scale_entropy
        self.lambda_proto = lambda_proto
        self.num_classes = num_classes
        self.ignore_index = ignore_index
        self.proto_k = proto_k

        self.ce_loss = nn.CrossEntropyLoss(ignore_index=ignore_index)
        self.bce_loss = nn.BCEWithLogitsLoss() # For boundary, combines sigmoid and BCE

    def forward(self, seg_logits, boundary_logits, aux_logits, explain, targets):
        # L_seg: Main Segmentation Loss (Cross Entropy)
        seg_loss = self.ce_loss(seg_logits, targets)

        # L_bnd: Boundary Loss (Binary Cross Entropy)
        valid_targets = targets.clone()
        valid_targets[valid_targets == self.ignore_index] = 0 
        binary_target_mask = (valid_targets != 0).float() 
        edge_targets = get_edge_map(binary_target_mask.unsqueeze(1))
        boundary_loss = self.bce_loss(boundary_logits, edge_targets)

        # L_aux: Auxiliary Loss (Cross Entropy)
        aux_loss = self.ce_loss(aux_logits, targets)

        # L_scale_entropy: Entropy regularization for SSP scale weights
        # Encourage sparsity/interpretability in scale selection
        scale_weights = explain["scale_weights"]
        # Avoid log(0) by adding a small epsilon
        epsilon = 1e-8
        scale_entropy = -torch.sum(scale_weights * torch.log(scale_weights + epsilon), dim=1).mean()

        # L_proto_pull & L_proto_push: Prototype regularization
        proto_maps = explain["proto_maps"] # [B, C*K, H, W]
        B, _, H, W = proto_maps.shape
        
        # Reshape proto_maps to [B, C, K, H, W]
        proto_maps_reshaped = proto_maps.view(B, self.num_classes, self.proto_k, H, W)

        # Create a mask for valid pixels (not ignore_index)
        valid_mask = (targets != self.ignore_index).unsqueeze(1).float() # [B, 1, H, W]

        proto_pull_loss = 0
        proto_push_loss = 0

        for b in range(B):
            for h in range(H):
                for w in range(W):
                    if valid_mask[b, 0, h, w] == 1:
                        gt_class = targets[b, h, w].item()
                        if gt_class < self.num_classes: # Ensure it's a valid class index
                            # Pull: Maximize similarity to prototypes of the ground truth class
                            # We want to maximize, so we minimize -similarity
                            pull_val = -proto_maps_reshaped[b, gt_class, :, h, w].max()
                            proto_pull_loss += pull_val

                            # Push: Minimize similarity to prototypes of all other classes
                            # We want to minimize, so we minimize similarity
                            push_val_list = []
                            for c in range(self.num_classes):
                                if c != gt_class:
                                    push_val_list.append(proto_maps_reshaped[b, c, :, h, w].max())
                            if push_val_list:
                                proto_push_loss += torch.stack(push_val_list).max()
        
        # Normalize by batch size and spatial dimensions
        num_valid_pixels = valid_mask.sum()
        if num_valid_pixels > 0:
            proto_pull_loss /= num_valid_pixels
            proto_push_loss /= num_valid_pixels
        else:
            proto_pull_loss = torch.tensor(0.0, device=seg_logits.device)
            proto_push_loss = torch.tensor(0.0, device=seg_logits.device)

        total_loss = seg_loss + \
                     self.lambda_bnd * boundary_loss + \
                     self.lambda_aux * aux_loss + \
                     self.lambda_scale_entropy * scale_entropy + \
                     self.lambda_proto * (proto_pull_loss + proto_push_loss)

        return total_loss, {
            'total_loss': total_loss.item(),
            'seg_loss': seg_loss.item(),
            'boundary_loss': boundary_loss.item(),
            'aux_loss': aux_loss.item(),
            'scale_entropy_loss': scale_entropy.item(),
            'proto_pull_loss': proto_pull_loss.item(),
            'proto_push_loss': proto_push_loss.item()
        }
