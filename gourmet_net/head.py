
import torch
import torch.nn as nn
import torch.nn.functional as F

class QueryDecoder(nn.Module):
    """
    A more functional, Transformer-based query decoder.
    This version uses a standard nn.TransformerDecoderLayer for query-feature interaction.
    """
    def __init__(self, in_channels, num_classes, num_queries=100, num_decoder_layers=6, nhead=8):
        super().__init__()
        self.num_queries = num_queries
        self.num_classes = num_classes
        self.in_channels = in_channels

        # Learnable queries and positional embeddings
        self.query_embed = nn.Embedding(num_queries, in_channels)
        
        # Transformer Decoder Layers
        decoder_layer = nn.TransformerDecoderLayer(
            d_model=in_channels, 
            nhead=nhead, 
            dim_feedforward=in_channels * 4,
            batch_first=True
        )
        self.decoder_layers = nn.ModuleList([decoder_layer for _ in range(num_decoder_layers)])

        # Prediction heads
        self.class_head = nn.Linear(in_channels, num_classes + 1) # +1 for no-object class
        self.mask_head = nn.Sequential(
            nn.Conv2d(in_channels, in_channels, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(in_channels, in_channels, kernel_size=1)
        )

    def forward(self, features):
        # features is a list of feature maps from the neck
        # Use the highest resolution feature for this implementation
        memory = features[0]
        B, C, H, W = memory.shape

        # Prepare inputs for Transformer Decoder
        memory_flat = memory.flatten(2).permute(0, 2, 1) # (B, H*W, C)
        query_embed = self.query_embed.weight.unsqueeze(0).repeat(B, 1, 1) # (B, N_queries, C)

        # Pass through decoder layers
        tgt = query_embed
        for layer in self.decoder_layers:
            tgt = layer(tgt, memory_flat)

        # --- Make Predictions ---
        # Class predictions
        class_predictions = self.class_head(tgt)

        # Mask predictions
        # The mask head predicts a mask for each query by using the feature map
        mask_embed = self.mask_head(memory)
        # Combine query embeddings with mask embeddings
        # This is a simplified version of the mask prediction in Mask2Former
        mask_predictions = torch.einsum("bqc,bchw->bqhw", tgt, mask_embed)

        return {'pred_logits': class_predictions, 'pred_masks': mask_predictions}

class EdgeHead(nn.Module):
    """
    A simple convolutional head to predict edges from high-resolution features.
    """
    def __init__(self, in_channels, out_channels=1):
        super().__init__()
        self.conv_block = nn.Sequential(
            nn.Conv2d(in_channels, in_channels // 2, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(in_channels // 2, out_channels, kernel_size=1)
        )

    def forward(self, feature):
        return self.conv_block(feature)

class GourmetHead(nn.Module):
    """
    The dual-head decoder of GourmetNet.
    """
    def __init__(self, config):
        super().__init__()
        neck_channels = config.get('neck_channels', 256)
        num_classes = config.get('num_classes', 104)
        num_queries = config.get('num_queries', 100)
        num_decoder_layers = config.get('num_decoder_layers', 6)

        print(f"Building GourmetHead with neck_channels: {neck_channels}, num_classes: {num_classes}")

        self.query_decoder = QueryDecoder(neck_channels, num_classes, num_queries, num_decoder_layers)
        self.edge_head = EdgeHead(neck_channels)

    def forward(self, features):
        main_predictions = self.query_decoder(features)
        edge_predictions = self.edge_head(features[0])
        main_predictions['pred_edges'] = edge_predictions
        return main_predictions

def build_head(config):
    return GourmetHead(config)

if __name__ == '__main__':
    print("--- Testing Head Builder (Improved) ---")
    dummy_config = {
        'neck_channels': 128,
        'num_classes': 104,
        'num_queries': 50,
        'num_decoder_layers': 2 # Use fewer layers for faster testing
    }

    try:
        head = build_head(dummy_config)
        
        dummy_features = [
            torch.randn(2, 128, 32, 32), # A more realistic high-res feature size
            torch.randn(2, 128, 16, 16),
        ]

        predictions = head(dummy_features)

        assert 'pred_logits' in predictions
        assert 'pred_masks' in predictions
        assert 'pred_edges' in predictions
        assert predictions['pred_logits'].shape == (2, 50, 105)
        assert predictions['pred_masks'].shape == (2, 50, 32, 32)
        assert predictions['pred_edges'].shape == (2, 1, 32, 32)

        print("\nHead test PASSED: Improved module is callable and maintains shapes.")

    except Exception as e:
        import traceback
        print(f"\nHead test FAILED: {e}")
        traceback.print_exc()
