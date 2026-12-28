import torch
import cv2
import numpy as np
import os
import yaml
from PIL import Image
import albumentations as A
from albumentations.pytorch import ToTensorV2
from tqdm import tqdm
from datetime import datetime
import torch.nn.functional as F
import random

from .model import SwinBiFPNASPP
from .dataset import get_val_transforms

def get_distinguishable_colors(n_classes=104, seed=2):
    """Generates a list of visually distinguishable colors in RGB format using HSV color space."""
    np.random.seed(seed)
    hues = np.linspace(0, 1, n_classes, endpoint=False)
    np.random.shuffle(hues)
    saturations = np.random.uniform(0.7, 0.9, n_classes)
    values = np.random.uniform(0.8, 1.0, n_classes)
    
    import matplotlib.colors as mcolors
    colors_rgb = mcolors.hsv_to_rgb(np.stack([hues, saturations, values], axis=1))
    return (colors_rgb * 255).astype(np.uint8)

def visualize_comparison(original_img, gt_mask, pred_mask, color_map, num_classes):
    """Creates a 2x2 grid for academic-style comparison."""
    h, w, _ = original_img.shape
    
    # 1. Ground Truth Mask
    gt_colored = np.zeros_like(original_img)
    for i in range(1, num_classes): gt_colored[gt_mask == i] = color_map[i]

    # 2. Prediction Mask
    pred_colored = np.zeros_like(original_img)
    for i in range(1, num_classes): pred_colored[pred_mask == i] = color_map[i]

    # 3. Overlay with Contours
    overlay = cv2.addWeighted(original_img, 0.6, pred_colored, 0.4, 0)
    for i in range(1, num_classes):
        class_mask = (pred_mask == i).astype(np.uint8)
        contours, _ = cv2.findContours(class_mask, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(overlay, contours, -1, (255, 255, 255), 1)

    def add_label(image, text):
        img_copy = image.copy()
        cv2.putText(img_copy, text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(img_copy, text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2, cv2.LINE_AA)
        return img_copy

    original_labeled = add_label(original_img, "Original")
    gt_labeled = add_label(gt_colored, "Ground Truth")
    pred_labeled = add_label(pred_colored, "Prediction")
    overlay_labeled = add_label(overlay, "Overlay")

    # Assemble the 2x2 grid
    top_row = np.hstack((original_labeled, gt_labeled))
    bottom_row = np.hstack((pred_labeled, overlay_labeled))
    grid = np.vstack((top_row, bottom_row))
    
    return grid

def predict_academic():
    print("--- Starting Academic-Style Prediction ---")
    with open('data.yaml', 'r') as f: data_config = yaml.safe_load(f)

    model_config = {
        'num_classes': 104,
        'img_size': 512,
        'backbone': {'backbone_name': 'swin_large_patch4_window7_224', 'pretrained': False},
        'sota': {'aspp_out_channels': 256, 'ppm_out_channels': 512, 'fusion_out_channels': 512},
        'fpn_out_channels': 256,
    }

    weights_path = 'swin_bifpn_aspp_lovasz_best.pth'
    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    output_dir = os.path.join('swin_bifpn_aspp_lovasz', 'prediction_outputs_academic', f"run_{timestamp}")
    os.makedirs(output_dir, exist_ok=True)
    num_images_to_predict = 20

    test_img_dir = os.path.join(data_config['path'], data_config['test'])
    test_mask_dir = test_img_dir.replace('images', 'masks')
    
    all_image_names = os.listdir(test_img_dir)
    num_to_sample = min(num_images_to_predict, len(all_image_names))
    sample_image_names = random.sample(all_image_names, num_to_sample)
    print(f"Randomly selected {len(sample_image_names)} images to predict on.")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = SwinBiFPNASPP(model_config).to(device)
    if not os.path.exists(weights_path): 
        print(f"ERROR: Weights not found at {weights_path}"); return
    model.load_state_dict(torch.load(weights_path, map_location=device))
    model.eval()
    print(f"Model loaded from {weights_path}.")

    color_map = get_distinguishable_colors()
    transform = get_val_transforms(img_size=model_config['img_size'])

    for image_name in tqdm(sample_image_names, desc="Generating Academic Visualizations"):
        image_path = os.path.join(test_img_dir, image_name)
        mask_path = os.path.join(test_mask_dir, image_name.replace('.jpg', '.png'))
        output_path = os.path.join(output_dir, f"vis_{image_name}")

        original_image = np.array(Image.open(image_path).convert("RGB"))
        gt_mask = np.array(Image.open(mask_path).convert("L"))
        
        transformed = transform(image=original_image)
        image_tensor = transformed['image'].unsqueeze(0).to(device)

        with torch.no_grad():
            seg_logits, _, _ = model(image_tensor)
            seg_logits_resized = F.interpolate(seg_logits, size=gt_mask.shape, mode='bilinear', align_corners=False)
            pred_mask = torch.argmax(seg_logits_resized, dim=1).squeeze(0).cpu().numpy()

        vis_image = cv2.resize(original_image, (gt_mask.shape[1], gt_mask.shape[0]))

        grid = visualize_comparison(vis_image, gt_mask, pred_mask, color_map, model_config['num_classes'])
        cv2.imwrite(output_path, cv2.cvtColor(grid, cv2.COLOR_RGB2BGR))

    print(f"\n✨ {len(sample_image_names)} academic visualizations saved to {output_dir}/")

if __name__ == '__main__':
    predict_academic()