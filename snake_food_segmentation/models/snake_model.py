# models/snake_model.py
import torch
import torch.nn as nn
import torch.nn.functional as F
import segmentation_models_pytorch as smp
from ..utils import masks_to_contours

class SnakeConv(nn.Module):
    def __init__(self, state_dim, feature_dim, conv_hidden=128):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(state_dim + feature_dim, conv_hidden, 1),
            nn.ReLU(),
            nn.Dropout1d(0.25), # Added Dropout
            nn.Conv1d(conv_hidden, conv_hidden, 1),
            nn.ReLU(),
            nn.Dropout1d(0.25), # Added Dropout
            nn.Conv1d(conv_hidden, 2, 1)
        )

    def forward(self, contour_points, features):
        h, w = features.shape[2:]
        normalized_points = contour_points.clone()
        normalized_points[..., 0] = (normalized_points[..., 0] / (w - 1)) * 2 - 1
        normalized_points[..., 1] = (normalized_points[..., 1] / (h - 1)) * 2 - 1

        sampled_features = F.grid_sample(features, normalized_points.unsqueeze(1), align_corners=True)
        sampled_features = sampled_features.squeeze(2)

        # --- 修改：使用归一化后的坐标进行拼接 ---
        # 这是解决nan loss的关键，确保拼接的两个张量尺度一致
        contour_features = normalized_points.permute(0, 2, 1)
        full_features = torch.cat([contour_features, sampled_features], dim=1)

        pad_size = 4
        padded_features = F.pad(full_features, (pad_size, pad_size), mode='circular')
        
        offsets = self.conv(padded_features)
        offsets = offsets[..., pad_size:-pad_size]

        return offsets.permute(0, 2, 1)

class UNetSnake(nn.Module):
    def __init__(self, num_points=128, iterations=3):
        super().__init__()
        self.unet = smp.Unet(
            encoder_name="resnet34",
            encoder_weights="imagenet",
            in_channels=3,
            classes=1,
        )
        
        self.feature_dim = 32 
        self.snake_conv = SnakeConv(state_dim=2, feature_dim=self.feature_dim)
        self.num_points = num_points
        self.iterations = iterations
        self.dropout = nn.Dropout2d(0.25) # Added Dropout2d

        self.feature_hook = None
        def hook_fn(module, input, output):
            self.feature_hook = output
        
        self.unet.decoder.blocks[3].register_forward_hook(hook_fn)

    def forward(self, x):
        logits = self.unet(x)
        coarse_mask = torch.sigmoid(logits)
        unet_features = self.feature_hook
        unet_features = self.dropout(unet_features) # Apply dropout to features

        with torch.no_grad():
            binary_mask = (coarse_mask > 0.5).float()
            initial_contours = masks_to_contours(binary_mask, self.num_points)

        current_contours = initial_contours
        for _ in range(self.iterations):
            offsets = self.snake_conv(current_contours, unet_features)
            current_contours = current_contours + offsets

        return coarse_mask, current_contours