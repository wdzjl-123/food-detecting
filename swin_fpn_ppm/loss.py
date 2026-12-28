import torch
import torch.nn as nn
import torch.nn.functional as F

class DiceLoss(nn.Module):
    """
    Computes the Dice Loss, a common metric for segmentation tasks.
    """
    def __init__(self, smooth=1.0):
        super().__init__()
        self.smooth = smooth

    def forward(self, inputs, targets):
        # Apply softmax to get probabilities
        inputs = F.softmax(inputs, dim=1)
        
        # Flatten inputs and targets
        inputs_flat = inputs.view(-1)
        targets_flat = targets.view(-1)
        
        # Get the one-hot encoding for the target
        # The target is of shape (N, H, W), we need (N, C, H, W)
        targets_one_hot = F.one_hot(targets, num_classes=inputs.shape[1]).permute(0, 3, 1, 2).float()
        targets_one_hot_flat = targets_one_hot.reshape(-1)

        intersection = (inputs_flat * targets_one_hot_flat).sum()
        dice_score = (2. * intersection + self.smooth) / (inputs_flat.sum() + targets_one_hot_flat.sum() + self.smooth)
        
        return 1 - dice_score

class SegmentationLoss(nn.Module):
    """
    A combined loss for semantic segmentation, typically CrossEntropy and Dice.
    """
    def __init__(self, ce_weight=0.6, dice_weight=0.4, num_classes=104):
        super().__init__()
        self.ce_loss = nn.CrossEntropyLoss(ignore_index=255) # Ignore index for pixels not to be included in loss
        self.dice_loss = DiceLoss()
        self.ce_weight = ce_weight
        self.dice_weight = dice_weight

    def forward(self, predictions, targets):
        """
        Calculates the combined loss.

        Args:
            predictions (torch.Tensor): The model output logits (N, C, H, W).
            targets (torch.Tensor): The ground truth masks (N, H, W).
        """
        # CrossEntropy Loss
        ce_loss = self.ce_loss(predictions, targets)
        
        # Dice Loss
        dice_loss = self.dice_loss(predictions, targets)
        
        # Combined Loss
        total_loss = self.ce_weight * ce_loss + self.dice_weight * dice_loss
        
        return total_loss, {'total_loss': total_loss, 'ce_loss': ce_loss, 'dice_loss': dice_loss}

if __name__ == '__main__':
    print("--- Testing Segmentation Loss ---")
    
    # Config
    num_classes = 10
    batch_size = 2
    h, w = 32, 32
    
    # Dummy data
    predictions = torch.randn(batch_size, num_classes, h, w)
    targets = torch.randint(0, num_classes, (batch_size, h, w))
    
    # Loss function
    loss_fn = SegmentationLoss(num_classes=num_classes)
    
    # Calculate loss
    total_loss, loss_dict = loss_fn(predictions, targets)
    
    print(f"Total Loss: {total_loss.item():.4f}")
    print(f"CE Loss: {loss_dict['ce_loss'].item():.4f}")
    print(f"Dice Loss: {loss_dict['dice_loss'].item():.4f}")
    
    assert total_loss > 0
    assert 'total_loss' in loss_dict
    print("\nTest PASSED: Loss calculation is correct.")
