import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import SegformerModel
from typing import List, Tuple

from .mcba_modules import ContextAwareAdapter, BoundaryAwareAdapter

class MCBAWrapper(nn.Module):
    """
    A custom wrapper to correctly handle the forward pass for MCBA adapters.
    It accepts all arguments for the original attention block and passes them correctly.
    """
    def __init__(self, original_block, adapter_block):
        super().__init__()
        self.original_block = original_block
        self.adapter_block = adapter_block

    def forward(self, hidden_states: torch.Tensor, height: int, width: int, output_attentions: bool = False) -> Tuple[torch.Tensor, ...]:
        # Pass all arguments to the original attention block
        attention_outputs = self.original_block(hidden_states, height, width, output_attentions)
        
        # The main feature tensor is the first element of the output tuple
        x = attention_outputs[0]
        
        # Apply our adapter to the feature tensor
        x_adapted = self.adapter_block(x, height, width)
        
        # Return the adapted feature tensor, plus any other original outputs (like attention weights if requested)
        return (x_adapted,) + attention_outputs[1:]

class SegformerMCBA(nn.Module):
    """
    A SegFormer-based model with Multi-scale Context and Boundary-aware Adapters (MCBA) injected.
    """
    def __init__(self, config):
        super().__init__()
        self.config = config
        backbone_config = config.get('backbone', {})
        adapter_config = config.get('adapter', {})

        model_name = f"nvidia/segformer-{backbone_config.get('name', 'b1')}-finetuned-ade-512-512"
        print(f"Loading backbone from Hugging Face: {model_name}")
        self.backbone = SegformerModel.from_pretrained(model_name, use_safetensors=True)
        
        self.feature_dims = self.backbone.config.hidden_sizes

        if adapter_config.get('enable', False):
            print("Injecting MCBA adapters into SegFormer backbone...")
            self.inject_mcba_adapters(adapter_config)
            print("MCBA injection complete.")

        self.decoder_head = SegFormerHead(self.feature_dims, config.get('decoder_dim', 256))
        self.classifier = nn.Conv2d(config.get('decoder_dim', 256), config.get('num_classes', 104), kernel_size=1)

    def inject_mcba_adapters(self, adapter_config):
        """Injects adapters by wrapping the attention modules with MCBAWrapper."""
        for i, stage in enumerate(self.backbone.encoder.block):
            for j, layer in enumerate(stage):
                original_attention_block = layer.attention
                
                adapter = None
                if i in adapter_config.get('boundary_stages', [0, 1]):
                    adapter = BoundaryAwareAdapter(
                        dim=self.feature_dims[i],
                        kernel_size=adapter_config.get('boundary_kernel_size', 3)
                    )
                elif i in adapter_config.get('context_stages', [2, 3]):
                    adapter = ContextAwareAdapter(
                        dim=self.feature_dims[i],
                        r=adapter_config.get('context_reduction_factor', 8)
                    )
                
                if adapter:
                    # Replace the original attention module with our custom wrapper
                    layer.attention = MCBAWrapper(original_attention_block, adapter)

    def forward(self, x):
        target_size = x.shape[-2:]
        
        backbone_output = self.backbone(pixel_values=x, output_hidden_states=True)
        features = backbone_output.hidden_states
        
        decoded_features = self.decoder_head(features)
        logits = self.classifier(decoded_features)
        
        return F.interpolate(logits, size=target_size, mode='bilinear', align_corners=False)

class SegFormerHead(nn.Module):
    """The standard SegFormer Head."""
    def __init__(self, in_channels: List[int], decoder_dim: int):
        super().__init__()
        self.in_channels = in_channels
        
        self.linear_c = nn.ModuleList([
            nn.Conv2d(in_ch, decoder_dim, kernel_size=1) for in_ch in in_channels
        ])

        self.linear_fuse = nn.Sequential(
            nn.Conv2d(len(in_channels) * decoder_dim, decoder_dim, kernel_size=1, bias=False),
            nn.BatchNorm2d(decoder_dim),
            nn.ReLU(inplace=True)
        )

    def forward(self, features: List[torch.Tensor]):
        target_size = features[0].shape[-2:]
        
        processed_features = []
        for i, x in enumerate(features):
            x = self.linear_c[i](x)
            x = F.interpolate(x, size=target_size, mode='bilinear', align_corners=False)
            processed_features.append(x)
        
        x_fused = torch.cat(processed_features, dim=1)
        
        return self.linear_fuse(x_fused)
