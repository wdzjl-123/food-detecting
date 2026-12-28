import torch
import torch.nn as nn
import torch.nn.functional as F

class ContextAwareAdapter(nn.Module):
    """
    An adapter that enhances context understanding in deep layers of a network.
    It uses global average pooling and a channel attention mechanism.
    """
    def __init__(self, dim, r=8):
        super().__init__()
        self.adapter_conv = nn.Conv2d(dim, dim, 1, 1)

        self.attention_bottleneck = nn.Sequential(
            nn.Linear(dim, dim // r),
            nn.ReLU(inplace=True),
            nn.Linear(dim // r, dim),
            nn.Sigmoid()
        )
        self.pool = nn.AdaptiveAvgPool2d((1, 1))

    def forward(self, x, height, width):
        residual = x
        B, N, C = x.shape
        x = x.permute(0, 2, 1).reshape(B, C, height, width)
        
        x_conv = self.adapter_conv(x)
        
        pooled_x = self.pool(x_conv).view(B, C)
        attention_weights = self.attention_bottleneck(pooled_x).view(B, C, 1, 1)
        
        x_out = x_conv * attention_weights
        x_out = x_out.flatten(2).transpose(1, 2)

        return residual + x_out

class BoundaryAwareAdapter(nn.Module):
    """
    An adapter that enhances boundary and texture details in shallow layers.
    """
    def __init__(self, dim, kernel_size=3, r=4):
        super().__init__()
        self.conv_path = nn.Sequential(
            nn.Conv2d(dim, dim // r, kernel_size=1, bias=False),
            nn.BatchNorm2d(dim // r),
            nn.GELU(),
            nn.Conv2d(dim // r, dim // r, kernel_size, padding=kernel_size//2, bias=False),
            nn.BatchNorm2d(dim // r),
            nn.GELU(),
            nn.Conv2d(dim // r, dim, kernel_size=1, bias=False),
            nn.BatchNorm2d(dim),
        )
        self.spatial_attn = nn.Sequential(
            nn.Conv2d(2, 1, kernel_size=7, padding=3, bias=False),
            nn.Sigmoid()
        )

    def forward(self, x, height, width):
        residual = x
        B, N, C = x.shape
        # Reshape from (B, N, C) to (B, C, H, W)
        x_img = x.permute(0, 2, 1).reshape(B, C, height, width)

        conv_features = self.conv_path(x_img)

        max_pool = torch.max(x_img, dim=1, keepdim=True)[0]
        avg_pool = torch.mean(x_img, dim=1, keepdim=True)
        aggregated_features = torch.cat([max_pool, avg_pool], dim=1)
        attention_map = self.spatial_attn(aggregated_features)

        # Reshape output back to (B, N, C) for residual connection
        x_out = (conv_features * attention_map).flatten(2).transpose(1, 2)

        return residual + x_out