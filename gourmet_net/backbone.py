
import timm
import torch.nn as nn

def build_backbone(config):
    """
    Builds the backbone model using the timm library.

    Args:
        config (dict): A configuration dictionary containing:
                       - backbone_name (str): The name of the model in timm (e.g., 'convnext_large').
                       - pretrained (bool): Whether to load pretrained weights.
                       - out_indices (tuple): A tuple of layer indices from which to extract features.

    Returns:
        (nn.Module): The backbone model with feature extraction capabilities.
    """
    # Default to a powerful backbone if not specified
    backbone_name = config.get('backbone_name', 'convnext_large.fb_in22k')
    pretrained = config.get('pretrained', True)
    # We need features from multiple stages for the FPN-like neck
    out_indices = config.get('out_indices', (0, 1, 2, 3))

    print(f"Building backbone: {backbone_name}")
    
    backbone = timm.create_model(
        backbone_name,
        pretrained=pretrained,
        features_only=True, # This is crucial to get intermediate features
        out_indices=out_indices
    )

    # Add a property to the model to easily get the feature dimensions
    backbone.feature_info = backbone.feature_info.get_dicts()
    print(f"  - Feature dimensions: {[info['num_chs'] for info in backbone.feature_info]}")
    print(f"  - Feature reductions: {[info['reduction'] for info in backbone.feature_info]}")

    return backbone

if __name__ == '__main__':
    print("--- Testing Backbone Builder ---")
    
    # --- Test Case 1: ConvNeXt Large ---
    print("\n1. Testing with ConvNeXt Large")
    dummy_config_convnext = {
        'backbone_name': 'convnext_large.fb_in22k',
        'pretrained': False, # Set to False for testing to avoid downloading weights
        'out_indices': (0, 1, 2, 3)
    }
    try:
        backbone_convnext = build_backbone(dummy_config_convnext)
        assert len(backbone_convnext.feature_info) == 4
        assert backbone_convnext.feature_info[0]['num_chs'] == 192
        print("ConvNeXt test PASSED.")
    except Exception as e:
        print(f"ConvNeXt test FAILED: {e}")

    # --- Test Case 2: Swin Transformer Base ---
    print("\n2. Testing with Swin Transformer Base")
    dummy_config_swin = {
        'backbone_name': 'swin_base_patch4_window7_224.ms_in22k',
        'pretrained': False,
        'out_indices': (0, 1, 2, 3)
    }
    try:
        backbone_swin = build_backbone(dummy_config_swin)
        assert len(backbone_swin.feature_info) == 4
        assert backbone_swin.feature_info[0]['num_chs'] == 128
        print("Swin Transformer test PASSED.")
    except Exception as e:
        print(f"Swin Transformer test FAILED: {e}")
