import os
import torch
import cv2
import numpy as np
from tqdm import tqdm
import shutil

# --- Import our models and transforms ---
from .model import GourmetNetV2
from .model_baseline import GourmetNetV2_Baseline
from .dataset import get_val_transforms

def get_color_map(num_classes=104):
    """
    Generates a consistent color map for visualizing segmentation masks.
    """
    np.random.seed(42)  # Use a fixed seed for consistent colors
    colors = np.random.randint(0, 255, size=(num_classes, 3), dtype=np.uint8)
    colors[0] = [0, 0, 0]  # Ensure background (class 0) is black
    return colors

def predict(config):
    """
    Main function to run inference on a directory of images.
    Takes a configuration dictionary.
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model_path = config['model_path']
    model_type = config['model_type']
    input_dir = config['input_dir']
    output_dir = config['output_dir']
    img_size = config['img_size']
    num_classes = config['num_classes']

    print(f"\n--- Starting prediction for model: {model_type} ---")
    print(f"Model Path: {model_path}")
    print(f"Input Dir: {input_dir}")
    print(f"Output Dir: {output_dir}")

    # 1. Create a dummy model config
    model_config = {
        'num_classes': num_classes,
        'text_embeddings_path': 'gourmetnet_v2_ppm/class_embeddings.pt',
        'img_size': img_size,
        'backbone': {'backbone_name': 'swin_base_patch4_window7_224'},
        'ppm': {'out_channels': 512},
        'fpn_out_channels': 256,
    }

    # 2. Load the appropriate model
    if model_type == 'fusion':
        model = GourmetNetV2(model_config)
    elif model_type == 'baseline':
        model = GourmetNetV2_Baseline(model_config)
    else:
        raise ValueError("Invalid model_type. Choose 'fusion' or 'baseline'.")

    # Load the trained weights
    if not os.path.exists(model_path):
        print(f"ERROR: Model weights not found at {model_path}. Skipping this prediction.")
        return
        
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.to(device)
    model.eval()

    # 3. Prepare directories and data transformations
    if os.path.exists(output_dir):
        shutil.rmtree(output_dir) # Clean up old results
    os.makedirs(output_dir)
    
    try:
        image_files = [f for f in os.listdir(input_dir) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
    except FileNotFoundError:
        print(f"ERROR: Input directory not found at {input_dir}. Skipping this prediction.")
        return
        
    transform = get_val_transforms(img_size=img_size)
    color_map = get_color_map(num_classes)

    print(f"Found {len(image_files)} images. Starting inference...")

    # 4. Loop through images, predict, and save visualization
    for image_name in tqdm(image_files, desc=f"Predicting ({model_type})"):
        image_path = os.path.join(input_dir, image_name)
        
        original_image = cv2.imread(image_path)
        if original_image is None:
            print(f"Warning: Could not read image {image_path}. Skipping.")
            continue
        
        original_image_rgb = cv2.cvtColor(original_image, cv2.COLOR_BGR2RGB)
        
        transformed = transform(image=original_image_rgb)
        image_tensor = transformed['image'].unsqueeze(0).to(device)

        with torch.no_grad():
            logits = model(image_tensor)
        
        pred_mask = torch.argmax(logits, dim=1).squeeze(0).cpu().numpy()
        
        pred_mask_resized = cv2.resize(
            pred_mask.astype(np.uint8), 
            (original_image.shape[1], original_image.shape[0]), 
            interpolation=cv2.INTER_NEAREST
        )

        colored_mask = color_map[pred_mask_resized]
        overlay = cv2.addWeighted(original_image, 0.6, colored_mask, 0.4, 0)
        
        output_path = os.path.join(output_dir, image_name)
        cv2.imwrite(output_path, overlay)

    print(f"✨ Prediction for {model_type} complete. Visualizations saved to {output_dir}")


def main():
    """
    Defines configurations and runs predictions for both models.
    """
    # --- Main Configuration ---
    # Please verify this is the correct path to your test images
    test_image_dir = "/home/ps/深度学习/ultralytics/datasets/FoodSeg103_prepared/test/images/"
    
    # Configuration for the model WITH text fusion
    fusion_config = {
        'model_path': 'gourmetnet_v2_best.pth',
        'model_type': 'fusion',
        'input_dir': test_image_dir,
        'output_dir': './prediction_results/with_fusion',
        'img_size': 448,
        'num_classes': 104,
    }

    # Configuration for the model WITHOUT text fusion (baseline)
    baseline_config = {
        'model_path': 'gourmetnet_v2_baseline_best.pth',
        'model_type': 'baseline',
        'input_dir': test_image_dir,
        'output_dir': './prediction_results/without_fusion',
        'img_size': 448,
        'num_classes': 104,
    }
    
    # Run predictions for both models
    predict(fusion_config)
    predict(baseline_config)
    
    print("All predictions finished!")

if __name__ == '__main__':
    main()