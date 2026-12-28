import sys

import timm
import torch

try:
    model = timm.create_model("swin_large_patch4_window7_224", pretrained=False, features_only=True, img_size=512)
    print("Model created successfully with img_size=512.")
    print("Input size: " + str(model.default_cfg["input_size"]))
    # Test a forward pass to be sure
    dummy_input = torch.randn(1, 3, 512, 512)
    features = model(dummy_input)
    print("Forward pass successful. Features shapes: " + str([f.shape for f in features]))
except Exception as e:
    print("Error creating model or during forward pass: " + str(e))
    sys.exit(1)
