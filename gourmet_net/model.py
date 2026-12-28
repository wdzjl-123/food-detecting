
import torch
import torch.nn as nn
import torch.nn.functional as F

# Imports from our modular components
from .backbone import build_backbone
from .neck import build_neck
from .head import build_head
# from .loss import GourmetLoss # Will be implemented later

class GourmetNet(nn.Module):
    """
    GourmetNet: A State-of-the-Art Food Segmentation Model.

    This model integrates a powerful backbone with a specialized neck and head
    designed to tackle the unique challenges of food segmentation.
    """
    def __init__(self, config):
        """
        Initializes the GourmetNet model.

        Args:
            config (dict): A configuration dictionary containing model parameters.
        """
        super().__init__()
        print("Initializing GourmetNet...")

        # 1. Build Backbone
        self.backbone = build_backbone(config.get('backbone', {}))
        backbone_channels = [info['num_chs'] for info in self.backbone.feature_info]

        # 2. Build Neck
        neck_config = config.get('neck', {})
        neck_config['in_channels_list'] = backbone_channels
        self.neck = build_neck(neck_config)

        # 3. Build Head
        head_config = config.get('head', {})
        head_config['neck_channels'] = neck_config.get('out_channels', 256)
        self.head = build_head(head_config)

        # 4. Build Loss (to be implemented)
        # self.loss_fn = GourmetLoss(config.get('loss', {}))

        print("\nGourmetNet model assembled successfully.")

    def forward(self, images, targets=None):
        """
        Forward pass of the GourmetNet model.
        """
        # --- Feature Extraction ---
        features = self.backbone(images)

        # --- Feature Fusion (Neck) ---
        fused_features = self.neck(features)

        # --- Prediction (Head) ---
        predictions = self.head(fused_features)

        # --- Loss Calculation or Inference ---
        # For now, we just return the raw predictions
        # The loss calculation logic will be added later.
        return predictions

    def postprocess(self, predictions):
        """
        Post-processes the model output for inference.
        """
        # Placeholder for post-processing logic
        # e.g., upsample masks, apply sigmoid/softmax, filter by score
        return predictions

if __name__ == '__main__':
    print("--- Testing GourmetNet End-to-End Structure ---")
    
    # A more realistic, nested config for the full model
    full_config = {
        'backbone': {
            'backbone_name': 'darknet53', # Using a smaller backbone for faster testing
            'pretrained': False,
            'out_indices': (1, 2, 3, 4), # darknet53 has 5 stages
        },
        'neck': {
            'out_channels': 128,
            'num_bifpn_layers': 2,
        },
        'head': {
            'num_classes': 104,
            'num_queries': 50,
        }
    }

    try:
        model = GourmetNet(config=full_config)
        model.eval()
        
        dummy_input = torch.randn(2, 3, 256, 256)
        print(f"\nTesting forward pass with dummy input of shape: {dummy_input.shape}")
        
        with torch.no_grad():
            predictions = model(dummy_input)
        
        print("\n--- Output Shapes ---")
        for key, value in predictions.items():
            print(f"- {key}: {value.shape}")

        # Basic shape assertions
        assert 'pred_logits' in predictions
        assert 'pred_masks' in predictions
        assert 'pred_edges' in predictions
        assert predictions['pred_logits'].shape[0] == 2
        assert predictions['pred_masks'].shape[0] == 2
        assert predictions['pred_edges'].shape[0] == 2

        print("\nTest PASSED: Model assembled and end-to-end forward pass is successful.")
        
    except Exception as e:
        import traceback
        print(f"\nTest FAILED: {e}")
        traceback.print_exc()
