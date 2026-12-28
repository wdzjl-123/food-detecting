import argparse
import os
import random
from datetime import datetime

import cv2
import numpy as np
import torch
import torch.nn.functional as F
import yaml
from PIL import Image
from tqdm import tqdm

from .dataset import get_val_transforms
from .model import ChampionModelCSDAF


def get_distinguishable_colors(n_classes=104, seed=2):
    np.random.seed(seed)
    hues = np.linspace(0, 1, n_classes, endpoint=False)
    np.random.shuffle(hues)
    saturations = np.random.uniform(0.7, 0.9, n_classes)
    values = np.random.uniform(0.8, 1.0, n_classes)

    import matplotlib.colors as mcolors

    colors_rgb = mcolors.hsv_to_rgb(np.stack([hues, saturations, values], axis=1))
    return (colors_rgb * 255).astype(np.uint8)


def colorize_mask(mask, color_map, num_classes):
    h, w = mask.shape
    colored = np.zeros((h, w, 3), dtype=np.uint8)
    for i in range(1, num_classes):
        colored[mask == i] = color_map[i]
    return colored


def add_label(image, text):
    labeled = image.copy()
    cv2.putText(labeled, text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 0), 4, cv2.LINE_AA)
    cv2.putText(labeled, text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2, cv2.LINE_AA)
    return labeled


def visualize_comparison(original_img, gt_mask, pred_mask, color_map, num_classes):
    gt_colored = colorize_mask(gt_mask, color_map, num_classes)
    pred_colored = colorize_mask(pred_mask, color_map, num_classes)
    overlay = cv2.addWeighted(original_img, 0.6, pred_colored, 0.4, 0)

    for i in range(1, num_classes):
        class_mask = (pred_mask == i).astype(np.uint8)
        contours, _ = cv2.findContours(class_mask, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(overlay, contours, -1, (255, 255, 255), 1)

    original_labeled = add_label(original_img, "Original")
    gt_labeled = add_label(gt_colored, "Ground Truth")
    pred_labeled = add_label(pred_colored, "Prediction")
    overlay_labeled = add_label(overlay, "Overlay")

    top_row = np.hstack((original_labeled, gt_labeled))
    bottom_row = np.hstack((pred_labeled, overlay_labeled))
    return np.vstack((top_row, bottom_row))


def main():
    parser = argparse.ArgumentParser(description="Generate academic-style CSDAF prediction visualizations.")
    parser.add_argument("--weights-path", default=None)
    parser.add_argument("--ablation-mode", choices=["full", "no_csdaf", "spatial_only", "channel_only"], default="full")
    parser.add_argument("--split", choices=["val", "test"], default="test")
    parser.add_argument("--num-images", type=int, default=8)
    parser.add_argument("--img-size", type=int, default=512)
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--backbone-name", default="swin_large_patch4_window7_224")
    args = parser.parse_args()

    with open("data.yaml") as f:
        data_config = yaml.safe_load(f)

    if args.weights_path:
        weights_path = args.weights_path
    elif args.ablation_mode == "full":
        weights_path = "champion_csdaf_best.pth"
    else:
        weights_path = f"champion_csdaf_{args.ablation_mode}.pth"

    if args.output_dir is None:
        timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        output_dir = os.path.join(
            "champion_model_csdaf", "prediction_outputs_academic", f"{args.ablation_mode}_{timestamp}"
        )
    else:
        output_dir = args.output_dir
    os.makedirs(output_dir, exist_ok=True)

    model_config = {
        "num_classes": 104,
        "img_size": args.img_size,
        "ablation_mode": args.ablation_mode,
        "backbone": {"backbone_name": args.backbone_name, "pretrained": False},
    }

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = ChampionModelCSDAF(model_config).to(device)
    if not os.path.exists(weights_path):
        raise FileNotFoundError(f"Model weights not found at {weights_path}")
    model.load_state_dict(torch.load(weights_path, map_location=device))
    model.eval()

    image_dir = os.path.join(data_config["path"], data_config[args.split])
    mask_dir = image_dir.replace("images", "masks")
    image_names = sorted(os.listdir(image_dir))
    rng = random.Random(args.seed)
    sample_count = min(args.num_images, len(image_names))
    selected_names = rng.sample(image_names, sample_count)

    transform = get_val_transforms(img_size=args.img_size)
    color_map = get_distinguishable_colors(model_config["num_classes"])

    for image_name in tqdm(selected_names, desc=f"Visualizing {args.ablation_mode}"):
        image_path = os.path.join(image_dir, image_name)
        mask_path = os.path.join(mask_dir, os.path.splitext(image_name)[0] + ".png")

        original_image = np.array(Image.open(image_path).convert("RGB"))
        gt_mask = np.array(Image.open(mask_path).convert("L"))

        transformed = transform(image=original_image)
        image_tensor = transformed["image"].unsqueeze(0).to(device)

        with torch.no_grad():
            seg_logits, _, _ = model(image_tensor)
            seg_logits = F.interpolate(seg_logits, size=gt_mask.shape, mode="bilinear", align_corners=False)
            pred_mask = torch.argmax(seg_logits, dim=1).squeeze(0).cpu().numpy()

        vis_image = cv2.resize(original_image, (gt_mask.shape[1], gt_mask.shape[0]))
        grid = visualize_comparison(vis_image, gt_mask, pred_mask, color_map, model_config["num_classes"])
        output_path = os.path.join(output_dir, f"vis_{os.path.splitext(image_name)[0]}.png")
        cv2.imwrite(output_path, cv2.cvtColor(grid, cv2.COLOR_RGB2BGR))

    print(f"Saved {sample_count} visualizations to {output_dir}")


if __name__ == "__main__":
    main()
