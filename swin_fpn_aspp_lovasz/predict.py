import torch
import cv2
import numpy as np
import os
import yaml
from PIL import Image
import albumentations as A
from albumentations.pytorch import ToTensorV2
from tqdm import tqdm

from .model import SwinBiFPNASPP
from .dataset import get_val_transforms

def get_color_map(n_classes=104, seed=1):
    np.random.seed(seed)
    # Generate a diverse colormap
    return np.random.randint(64, 255, size=(n_classes, 3), dtype=np.uint8)

def predict_batch():
    print("--- Starting Prediction on 20 Images ---")
    # --- Configuration ---
    try:
        with open('data.yaml', 'r') as f:
            data_config = yaml.safe_load(f)
    except FileNotFoundError:
        print("ERROR: data.yaml not found. Please run from the project root.")
        return

    model_config = {
        'num_classes': 104,
        'img_size': 512,
        'backbone': {
            'backbone_name': 'swin_large_patch4_window7_224',
            'pretrained': False,
        },
        'sota': {
            'aspp_out_channels': 256,
            'ppm_out_channels': 512,
            'fusion_out_channels': 512,
        },
        'fpn_out_channels': 256,
    }

    weights_path = 'swin_bifpn_aspp_lovasz_best.pth'
    output_dir = 'swin_bifpn_aspp_lovasz/prediction_outputs'
    num_images_to_predict = 20

    # --- Get list of sample images ---
    test_img_dir = os.path.join(data_config['path'], data_config['test'])
    try:
        sample_image_names = sorted(os.listdir(test_img_dir))[:num_images_to_predict]
        print(f"Found {len(sample_image_names)} images to predict on.")
    except FileNotFoundError:
        print(f"ERROR: Test image directory not found at {test_img_dir}")
        return

    # --- Load Model ---
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = SwinBiFPNASPP(model_config).to(device)
    if not os.path.exists(weights_path):
        print(f"ERROR: Model weights not found at {weights_path}")
        return
    model.load_state_dict(torch.load(weights_path, map_location=device))
    model.eval()
    print(f"Model loaded from {weights_path} and moved to {device}.")

    # --- Loop and Predict ---
    color_map = get_color_map()
    for image_name in tqdm(sample_image_names, desc="Predicting Images"):
        image_path = os.path.join(test_img_dir, image_name)
        output_path = os.path.join(output_dir, f"pred_{image_name}")

        try:
            original_image = np.array(Image.open(image_path).convert("RGB"))
        except Exception as e:
            print(f"\nSkipping {image_name}, could not open: {e}")
            continue

        transform = get_val_transforms(img_size=model_config['img_size'])
        transformed = transform(image=original_image)
        image_tensor = transformed['image'].unsqueeze(0).to(device)

        with torch.no_grad():
            seg_logits, _, _ = model(image_tensor)
            pred_mask = torch.argmax(seg_logits, dim=1).squeeze(0).cpu().numpy()

        h, w = pred_mask.shape
        vis_image = cv2.resize(original_image, (w, h))
        
        colored_mask = np.zeros((h, w, 3), dtype=np.uint8)
        for i in range(1, model_config['num_classes']): # Ignore background
            colored_mask[pred_mask == i] = color_map[i]

        overlay = cv2.addWeighted(vis_image, 0.6, colored_mask, 0.4, 0)
        cv2.imwrite(output_path, cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR))

    print(f"\n✨ {len(sample_image_names)} prediction images saved to {output_dir}/\n")

if __name__ == '__main__':
    predict_batch()
