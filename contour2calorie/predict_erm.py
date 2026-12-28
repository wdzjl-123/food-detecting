# contour2calorie/predict_erm.py
import os
import torch
import numpy as np
import cv2
from PIL import Image
import albumentations as A
from albumentations.pytorch import ToTensorV2
from tqdm import tqdm
import argparse
import datetime
import random

# 将项目根目录添加到Python路径中
import sys
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

# 从ERM训练脚本中导入正确的模型
from snake_food_segmentation.models.unet_edge_refinement import EfficientUNetEdgeRefinement
# 从之前的训练脚本中导入掩码到轮廓的转换函数
from contour2calorie.train_efficient_unet import masks_to_contours

# --- 配置 ---
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
NUM_POINTS = 128
ENCODER_NAME = 'efficientnet_b3'
# --- 默认路径 ---
DEFAULT_BASE_DATA_DIR = os.path.join(project_root, "datasets/FoodSeg103_prepared/")
DEFAULT_TEST_IMG_DIR = os.path.join(DEFAULT_BASE_DATA_DIR, "test/images/")
DEFAULT_TEST_MASK_DIR = os.path.join(DEFAULT_BASE_DATA_DIR, "test/masks/")
DEFAULT_OUTPUT_DIR = os.path.join(project_root, "prediction_results")


# --- 图像变换 ---
val_transform = A.Compose([
    A.Resize(256, 256),
    A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ToTensorV2(),
])

def draw_contour_on_image(image_np, contour_np, color, thickness=2):
    """在图像上绘制轮廓"""
    image_np = np.ascontiguousarray(image_np, dtype=np.uint8)
    points = contour_np.astype(np.int32)
    cv2.polylines(image_np, [points], isClosed=True, color=color, thickness=thickness)
    return image_np

def predict(args):
    print("--- Starting Prediction with ERM Model ---")
    # --- 加载模型 ---
    print(f"Loading model from: {args.model_path}")
    # 使用正确的ERM模型类
    model = EfficientUNetEdgeRefinement(encoder_name=ENCODER_NAME).to(DEVICE)
    try:
        model.load_state_dict(torch.load(args.model_path, map_location=DEVICE))
    except FileNotFoundError:
        print(f"Error: Model file not found at {args.model_path}")
        print("Please make sure the trained model exists or specify its path with --model-path.")
        return
    model.eval()
    print("Model loaded successfully.")

    # --- 创建带时间戳的唯一输出子目录 ---
    timestamp = datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    unique_output_dir = os.path.join(args.output_dir, timestamp)
    os.makedirs(unique_output_dir, exist_ok=True)
    print(f"Output will be saved to: {unique_output_dir}")

    # --- 获取并抽样图像列表 ---
    try:
        all_image_files = [f for f in os.listdir(args.input_dir) if f.endswith(('.png', '.jpg', '.jpeg'))]
        if not all_image_files:
            print(f"Error: No images found in {args.input_dir}")
            return
        
        if len(all_image_files) > args.num_images:
            image_files = random.sample(all_image_files, args.num_images)
            print(f"Randomly selected {args.num_images} images from {len(all_image_files)} total images.")
        else:
            image_files = all_image_files
            print(f"Processing all {len(image_files)} images found.")

    except FileNotFoundError:
        print(f"Error: Input directory not found at {args.input_dir}")
        print("Please check if the dataset path is correct or specify it with --input-dir.")
        return

    # --- 循环预测 ---
    for img_name in tqdm(image_files, desc="Predicting"):
        img_path = os.path.join(args.input_dir, img_name)
        
        img_pil = Image.open(img_path).convert("RGB")
        img_np = np.array(img_pil)
        
        augmented = val_transform(image=img_np)
        image_tensor = augmented['image'].unsqueeze(0).to(DEVICE)

        with torch.no_grad():
            # ERM模型只返回logits
            logits_pred = model(image_tensor)
        
        # 将logits转换为二进制掩码，然后提取轮廓
        pred_mask = (torch.sigmoid(logits_pred) > 0.5).float()
        pred_contour_tensor = masks_to_contours(pred_mask, NUM_POINTS)
        pred_contour = pred_contour_tensor.squeeze(0).cpu().numpy()

        img_to_draw = cv2.resize(img_np, (256, 256))
        # 用红色绘制预测的轮廓
        img_to_draw = draw_contour_on_image(img_to_draw, pred_contour, color=(0, 0, 255))

        # 如果提供了真值掩码，则绘制绿色的真值轮廓用于比较
        if args.mask_dir:
            mask_path = os.path.join(args.mask_dir, os.path.splitext(img_name)[0] + '.png')
            if os.path.exists(mask_path):
                mask_pil = Image.open(mask_path).convert("L")
                mask_np = np.array(mask_pil.resize((256, 256)))
                mask_np[mask_np > 0] = 1
                mask_tensor = torch.from_numpy(mask_np).unsqueeze(0).unsqueeze(0).to(DEVICE)
                
                gt_contour_tensor = masks_to_contours(mask_tensor, NUM_POINTS)
                gt_contour = gt_contour_tensor.squeeze(0).cpu().numpy()
                # 用绿色绘制真值轮廓
                img_to_draw = draw_contour_on_image(img_to_draw, gt_contour, color=(0, 255, 0))

        save_path = os.path.join(unique_output_dir, f"pred_erm_{img_name}")
        img_to_draw_bgr = cv2.cvtColor(img_to_draw, cv2.COLOR_RGB2BGR)
        cv2.imwrite(save_path, img_to_draw_bgr)

    print("\n--- Prediction Finished ---")
    print(f"Check the results in '{unique_output_dir}' directory.")
    print("Red contour = Predicted, Green contour = Ground Truth (if available).")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run prediction with EfficientUNet-ERM model.")
    parser.add_argument("--model-path", type=str, default="efficientnet_b3_unet_erm_best.pth", 
                        help="Path to the trained ERM model weights.")
    parser.add_argument("--input-dir", type=str, default=DEFAULT_TEST_IMG_DIR, 
                        help="Directory containing input images.")
    parser.add_argument("--output-dir", type=str, default=DEFAULT_OUTPUT_DIR, 
                        help="Base directory to save prediction results.")
    parser.add_argument("--mask-dir", type=str, default=DEFAULT_TEST_MASK_DIR, 
                        help="(Optional) Directory containing ground truth masks for comparison.")
    parser.add_argument("--num-images", type=int, default=15, 
                        help="Number of random images to process from the input directory.")
    
    args = parser.parse_args()
    
    predict(args)
