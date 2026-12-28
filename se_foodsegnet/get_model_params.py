
import torch
import yaml
import sys
import os

# Add the parent directory to the Python path to allow importing .model
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
sys.path.insert(0, os.path.abspath(os.path.dirname(__file__)))

from se_foodsegnet.model import SE_FoodSegNet

def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

if __name__ == "__main__":
    config_path = "/home/ps/深度学习/ultralytics/se_foodsegnet/config.yaml"
    
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)

    # Instantiate the model
    # Note: SE_FoodSegNet expects 'num_classes' and 'img_size' directly in config,
    # and 'se_foodsegnet_params' for its architecture.
    # The 'sota' section is still present in config.yaml but not directly used by SE_FoodSegNet's __init__
    # for its new modules, but it's fine as long as it doesn't cause errors.
    
    # Ensure num_classes is in the top level of config for SE_FoodSegNet's __init__
    # (It is in the provided config.yaml)

    model = SE_FoodSegNet(config)
    
    num_params = count_parameters(model)
    print(f"Total trainable parameters in SE_FoodSegNet: {num_params}")
