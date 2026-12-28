# snake_food_segmentation/models/unet_edge_refinement.py
import torch
import torch.nn as nn
import torch.nn.functional as F
import timm
import numpy as np

# 导入我们之前已经验证过的注意力U-Net组件
from .efficient_unet_attention import AttentionGate, DecoderBlock, UNetDecoder

# =================================================================================
# 1. 边缘优化模块 (Edge Refinement Module - ERM) - 我们的创新点！
# =================================================================================
class EdgeRefinementModule(nn.Module):
    """
    A module designed to explicitly refine the edges of segmentation maps.
    It combines high-level semantic features with low-level, gradient-based
    edge features from the original image.
    """
    def __init__(self, in_channels, out_channels, mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)):
        super().__init__()
        self.mean = torch.tensor(mean).view(1, -1, 1, 1)
        self.std = torch.tensor(std).view(1, -1, 1, 1)
        
        # Path for semantic features from the decoder
        self.semantic_path = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )
        
        # Path for explicit edge features from the image
        # We use a fixed Sobel filter to extract gradients
        self.sobel_conv = self._make_sobel_conv()
        
        # Fusion part
        self.fusion_conv = nn.Sequential(
            # We concatenate semantic features (out_channels) and edge features (2 channels)
            nn.Conv2d(out_channels + 2, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

    def _make_sobel_conv(self):
        """Creates a non-trainable 2D convolution for Sobel edge detection."""
        # Sobel filter for horizontal and vertical gradients
        sobel_kernel_x = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=np.float32)
        sobel_kernel_y = np.array([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=np.float32)
        
        # Combine into a single kernel for a Conv2d layer
        # (out_channels, in_channels, H, W)
        sobel_kernel = np.stack([sobel_kernel_x, sobel_kernel_y]) # Shape: (2, 3, 3)
        sobel_kernel = np.repeat(sobel_kernel[:, np.newaxis, :, :], 1, axis=1) # Shape: (2, 1, 3, 3)
        
        conv = nn.Conv2d(1, 2, kernel_size=3, stride=1, padding=1, bias=False)
        conv.weight.data.copy_(torch.from_numpy(sobel_kernel))
        
        # Make the layer non-trainable
        for param in conv.parameters():
            param.requires_grad = False
            
        return conv

    def _denormalize(self, image_normalized):
        """Denormalizes an image tensor.
        Args:
            image_normalized (torch.Tensor): Normalized image tensor.
        """
        # Move mean and std to the same device as the input image
        mean = self.mean.to(image_normalized.device)
        std = self.std.to(image_normalized.device)
        return image_normalized * std + mean

    def _to_grayscale(self, image_rgb):
        """Converts an RGB image tensor to grayscale."""
        # Using the standard luminosity method
        return 0.299 * image_rgb[:, 0:1, :, :] + 0.587 * image_rgb[:, 1:2, :, :] + 0.114 * image_rgb[:, 2:3, :, :]

    def forward(self, features, image):
        """
        Args:
            features (torch.Tensor): High-level features from the decoder.
            image (torch.Tensor): The original input image.
        """
        # 1. Process semantic features
        semantic_features = self.semantic_path(features)
        
        # 2. Process edge features
        # Downsample image to match feature map size
        image_resized = F.interpolate(image, size=features.shape[2:], mode='bilinear', align_corners=False)
        # Denormalize the image before applying Sobel filter
        image_denormalized = self._denormalize(image_resized)
        image_gray = self._to_grayscale(image_denormalized)
        edge_features = self.sobel_conv(image_gray)
        
        # 3. Fuse features
        combined_features = torch.cat([semantic_features, edge_features], dim=1)
        
        # 4. Final refinement
        refined_features = self.fusion_conv(combined_features)
        
        return refined_features

# =================================================================================
# 2. 带有边缘优化模块的U-Net模型
# =================================================================================
class EfficientUNetEdgeRefinement(nn.Module):
    """
    The final model, integrating our new EdgeRefinementModule (ERM).
    """
    def __init__(
        self,
        encoder_name='efficientnet_b3',
        pretrained=True,
        decoder_channels=(256, 128, 64, 32),
        num_classes=1
    ):
        super().__init__()
        
        self.encoder = timm.create_model(
            encoder_name,
            features_only=True,
            pretrained=pretrained,
            out_indices=(0, 1, 2, 3, 4)
        )
        encoder_channels = [info['num_chs'] for info in self.encoder.feature_info]
        
        self.decoder = UNetDecoder(
            encoder_channels=encoder_channels,
            decoder_channels=decoder_channels
        )
        
        # Our custom Edge Refinement Module is inserted here!
        self.edge_refinement_module = EdgeRefinementModule(
            in_channels=decoder_channels[-1],
            out_channels=decoder_channels[-1]
        )
        
        self.segmentation_head = nn.Conv2d(decoder_channels[-1], num_classes, kernel_size=1)

    def forward(self, x):
        input_size = x.shape[2:]
        features = self.encoder(x)
        
        decoder_output = self.decoder(features)
        
        # Apply edge refinement
        refined_output = self.edge_refinement_module(decoder_output, x)
        
        logits = self.segmentation_head(refined_output)
        
        upsampled_logits = F.interpolate(logits, size=input_size, mode='bilinear', align_corners=False)

        return upsampled_logits

if __name__ == '__main__':
    print("--- Model Test: EfficientUNetEdgeRefinement ---")
    model = EfficientUNetEdgeRefinement(encoder_name='efficientnet_b3')
    model.eval()
    print("Model with Edge Refinement Module created successfully.")

    dummy_input = torch.randn(2, 3, 256, 256)
    print(f"Input shape: {dummy_input.shape}")

    with torch.no_grad():
        output_logits = model(dummy_input)

    print(f"Output logits shape: {output_logits.shape}")
    assert output_logits.shape == (2, 1, 256, 256)
    print("\nTest PASSED. Our new model is structurally sound and ready for training.")
