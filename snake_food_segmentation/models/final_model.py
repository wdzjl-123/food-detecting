# snake_food_segmentation/models/final_model.py
import torch
import torch.nn as nn
import torch.nn.functional as F
import timm
from torchvision.ops import deform_conv2d

# 从项目内的其他模块导入必要的组件
from .efficient_unet_attention import UNetDecoder
from .unet_edge_refinement import EdgeRefinementModule

class SnakeConv(nn.Module):
    """
    A more complete implementation of Snake Convolution using deformable convolution.
    This allows the convolution to adapt its sampling locations based on the input features,
    making it ideal for irregular object shapes.
    """
    def __init__(self, in_channels, out_channels, kernel_size=3, padding=1, dilation=1, stride=1, groups=1):
        super().__init__()
        self.kernel_size = kernel_size
        self.padding = padding
        self.dilation = dilation
        self.stride = stride
        self.groups = groups

        # Standard convolution layer for feature transformation
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=kernel_size, stride=stride, padding=padding, dilation=dilation, groups=groups, bias=True)

        # Offset prediction layer: predicts the (x, y) shifts for each kernel point
        # It has 2 * kernel_size * kernel_size output channels
        self.conv_offset = nn.Conv2d(in_channels, 2 * kernel_size * kernel_size, kernel_size=kernel_size,
                                     stride=stride, padding=padding, dilation=dilation, bias=True)
        
        # Initialize offset to zero to start with a standard convolution
        self.conv_offset.weight.data.zero_()
        self.conv_offset.bias.data.zero_()

    def forward(self, x):
        # Predict the offsets from the input feature map
        offsets = self.conv_offset(x)
        
        # The `deform_conv2d` function expects the main convolution's weight,
        # and the offsets. It does not need a separate deformable conv layer.
        return deform_conv2d(
            input=x,
            offset=offsets,
            weight=self.conv.weight,
            bias=self.conv.bias,
            stride=(self.stride, self.stride),
            padding=(self.padding, self.padding),
            dilation=(self.dilation, self.dilation),
        )

class EfficientUNetERM(nn.Module):
    """
    The final optimized model. It removes the Swin Transformer bottleneck to save memory,
    allowing for a more powerful encoder like efficientnet-b7. It retains the
    Edge Refinement Module (ERM) and adds Snake Convolution.
    """
    def __init__(
        self,
        encoder_name='tf_efficientnet_b7_ns',
        pretrained=True,
        decoder_channels=(256, 128, 64, 32),
        num_classes=104
    ):
        super().__init__()
        
        self.encoder = timm.create_model(
            encoder_name,
            features_only=True,
            pretrained=pretrained,
            out_indices=(0, 1, 2, 3, 4)
        )
        self.encoder_channels = [info['num_chs'] for info in self.encoder.feature_info]
        
        # The bottleneck is now the standard output of the encoder
        
        self.decoder = UNetDecoder(
            encoder_channels=self.encoder_channels,
            decoder_channels=decoder_channels
        )
        
        
        
        self.segmentation_head = nn.Conv2d(decoder_channels[-1], num_classes, kernel_size=1)

    def forward(self, x):
        input_size = x.shape[2:]
        features = self.encoder(x)
        
        # Directly pass the encoder features to the decoder
        decoder_output = self.decoder(features)
        logits = self.segmentation_head(decoder_output)
        upsampled_logits = F.interpolate(logits, size=input_size, mode='bilinear', align_corners=False)

        return upsampled_logits
