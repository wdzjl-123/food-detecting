
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.ops import DeformConv2d

# A Separable Convolution block for efficiency, used in BiFPN.
class SeparableConvBlock(nn.Module):
    def __init__(self, in_channels, out_channels=None, norm=True, activation=False):
        super().__init__()
        if out_channels is None:
            out_channels = in_channels
        self.depthwise_conv = nn.Conv2d(in_channels, in_channels, kernel_size=3, padding=1, groups=in_channels, bias=False)
        self.pointwise_conv = nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=True)
        self.norm = nn.BatchNorm2d(out_channels) if norm else nn.Identity()
        self.activation = nn.ReLU() if activation else nn.Identity()

    def forward(self, x):
        x = self.depthwise_conv(x)
        x = self.pointwise_conv(x)
        x = self.norm(x)
        x = self.activation(x)
        return x

class BiFPNLayer(nn.Module):
    """
    A more functional implementation of a single BiFPN layer.
    It includes weighted feature fusion.
    """
    def __init__(self, num_channels, num_levels=4, epsilon=1e-4):
        super().__init__()
        self.num_levels = num_levels
        self.epsilon = epsilon

        # Convolutional layers for each path
        self.convs_up = nn.ModuleList([SeparableConvBlock(num_channels) for _ in range(num_levels)])
        self.convs_down = nn.ModuleList([SeparableConvBlock(num_channels) for _ in range(num_levels)])

        # Feature fusion weights
        self.w_up_fuse = nn.Parameter(torch.ones(num_levels, 2, dtype=torch.float32), requires_grad=True)
        self.w_down_fuse = nn.Parameter(torch.ones(num_levels, 3, dtype=torch.float32), requires_grad=True)

        self.relu = nn.ReLU()

    def forward(self, features):
        # features are ordered from high-res to low-res
        # Top-down path
        up_features = []
        # Start from the lowest resolution feature
        prev_up = features[-1]
        up_features.append(prev_up)

        for i in range(self.num_levels - 2, -1, -1):
            w = F.relu(self.w_up_fuse[i])
            w = w / (torch.sum(w, dim=0) + self.epsilon)
            
            upsampled_prev = F.interpolate(prev_up, size=features[i].shape[2:], mode='bilinear', align_corners=False)
            fused_feature = self.convs_up[i](
                w[0] * features[i] + w[1] * upsampled_prev
            )
            up_features.insert(0, fused_feature)
            prev_up = fused_feature

        # Bottom-up path
        down_features = []
        prev_down = up_features[0]
        down_features.append(prev_down)

        for i in range(1, self.num_levels):
            w = F.relu(self.w_down_fuse[i])
            w = w / (torch.sum(w, dim=0) + self.epsilon)

            downsampled_prev = F.max_pool2d(prev_down, kernel_size=2, stride=2)
            fused_feature = self.convs_down[i](
                w[0] * features[i] + w[1] * up_features[i] + w[2] * downsampled_prev
            )
            down_features.append(fused_feature)
            prev_down = fused_feature
            
        return down_features

class GourmetNeck(nn.Module):
    def __init__(self, config):
        super().__init__()
        in_channels_list = config.get('in_channels_list', [192, 384, 768, 1536])
        out_channels = config.get('out_channels', 256)
        num_bifpn_layers = config.get('num_bifpn_layers', 2)
        num_levels = len(in_channels_list)

        print(f"Building GourmetNeck with in_channels: {in_channels_list}")

        # --- Input projection layers ---
        self.input_projections = nn.ModuleList([
            nn.Conv2d(in_channels, out_channels, kernel_size=1) for in_channels in in_channels_list
        ])

        # --- Deformable Fusion for lower layers ---
        self.deformable_convs = nn.ModuleList([
            DeformConv2d(out_channels, out_channels, kernel_size=3, padding=1) for _ in range(2)
        ])
        self.offset_predictors = nn.ModuleList([
            nn.Conv2d(out_channels, 2 * 3 * 3, kernel_size=3, padding=1) for _ in range(2)
        ])

        # --- BiFPN Layers ---
        self.bifpn_layers = nn.ModuleList([
            BiFPNLayer(out_channels, num_levels=num_levels) for _ in range(num_bifpn_layers)
        ])

    def forward(self, features):
        # 1. Project input features to a common channel dimension
        projected_features = [self.input_projections[i](features[i]) for i in range(len(features))]

        # 2. Apply deformable fusion to the last two (lowest-res) feature maps
        offset1 = self.offset_predictors[0](projected_features[-2])
        projected_features[-2] = self.deformable_convs[0](projected_features[-2], offset1)
        offset2 = self.offset_predictors[1](projected_features[-1])
        projected_features[-1] = self.deformable_convs[1](projected_features[-1], offset2)

        # 3. Pass through BiFPN layers
        bifpn_features = projected_features
        for layer in self.bifpn_layers:
            bifpn_features = layer(bifpn_features)
        
        return bifpn_features

def build_neck(config):
    return GourmetNeck(config)
