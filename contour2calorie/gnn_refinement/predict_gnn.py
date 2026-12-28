# contour2calorie/gnn_refinement/predict_gnn.py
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
import sys

# --- Path Setup ---
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

# --- Module Imports ---
from train_gnn import UNetWithGNNRefiner
from contour2calorie.train_efficient_unet import masks_to_contours

# --- Image Transformations ---
transform = A.Compose([
    A.Resize(256, 256),
    A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ToTensorV2(),
])

def draw_contour_on_image(image_np, contour_np, color, thickness=2):
    """在图像上绘制轮廓"""
    # 确保图像是可写的
    image_np = np.ascontiguousarray(image_np, dtype=np.uint8)
    points = contour_np.astype(np.int32)
    cv2.polylines(image_np, [points], isClosed=True, color=color, thickness=thickness)
    return image_np

def predict(args):
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"--- Starting Prediction using GNN-Refined Model on {DEVICE} ---")

    # --- 加载模型 ---
    print(f"Loading model from: {args.model_path}")
    # 注意：UNet的checkpoint路径在这里不是必须的，因为完整的模型状态已经被保存在我们的GNN checkpoint里了
    # 但为了代码结构一致性，我们传入一个None或虚拟路径
    model = UNetWithGNNRefiner(unet_checkpoint_path=args.unet_checkpoint).to(DEVICE)
    model.load_state_dict(torch.load(args.model_path, map_location=DEVICE))
    model.eval()
    print("Model loaded successfully.")

    # --- 创建带时间戳的唯一输出子目录 ---
    timestamp = datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    output_dir = os.path.join(os.path.dirname(__file__), "predictions", timestamp)
    os.makedirs(output_dir, exist_ok=True)
    print(f"Output will be saved to: {output_dir}")

    # --- 获取图像列表 ---
    try:
        image_files = [f for f in os.listdir(args.input_dir) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
        if not image_files:
            print(f"Error: No images found in {args.input_dir}")
            return
    except FileNotFoundError:
        print(f"Error: Input directory not found at {args.input_dir}")
        return

    # --- 循环预测 ---
    for img_name in tqdm(image_files, desc="Predicting"):
        img_path = os.path.join(args.input_dir, img_name)
        
        img_pil = Image.open(img_path).convert("RGB")
        img_np_original = np.array(img_pil)
        
        # 图像预处理
        augmented = transform(image=img_np_original)
        image_tensor = augmented['image'].unsqueeze(0).to(DEVICE)

        with torch.no_grad():
            # 模型预测
            pred_logits, refined_contours = model(image_tensor)
        
        # --- 结果可视化 ---
        # 将预测结果转换回CPU上的numpy数组
        pred_contour_refined = refined_contours.squeeze(0).cpu().numpy()
        
        # 从U-Net的logits中也提取一个轮廓用于对比
        unet_mask = (torch.sigmoid(pred_logits) > 0.5).float()
        pred_contour_unet = masks_to_contours(unet_mask, model.num_points).squeeze(0).cpu().numpy()

        # 在调整尺寸后的图像上绘制轮廓
        img_to_draw = cv2.resize(img_np_original, (256, 256))
        
        # 绘制U-Net的轮廓 (绿色)
        img_to_draw = draw_contour_on_image(img_to_draw, pred_contour_unet, color=(0, 255, 0), thickness=2)
        # 绘制GNN精炼后的轮廓 (红色)
        img_to_draw = draw_contour_on_image(img_to_draw, pred_contour_refined, color=(0, 0, 255), thickness=2)

        # 保存结果
        save_path = os.path.join(output_dir, f"pred_{img_name}")
        # 将RGB图像转回BGR以供OpenCV保存
        img_to_draw_bgr = cv2.cvtColor(img_to_draw, cv2.COLOR_RGB2BGR)
        cv2.imwrite(save_path, img_to_draw_bgr)

    print("\n--- Prediction Finished ---")
    print(f"Check the results in '{output_dir}' directory.")
    print("Green contour = UNet Output, Red contour = GNN Refined Output.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run prediction with the GNN-Refined UNet model.")
    parser.add_argument('--model_path', type=str, 
                        default='contour2calorie/gnn_refinement/gnn_refined_model_best.pth', 
                        help="Path to the trained GNN-refined model weights.")
    parser.add_argument('--input_dir', type=str, 
                        default='/home/wdzjl/ultralytics/datasets/FoodSeg103_prepared/test/images/', 
                        help="Directory containing input images.")
    # 这个参数是UNetWithGNNRefiner类初始化所必需的，但由于我们加载的是完整模型的state_dict，
    # 所以它的值是什么并不重要，我们只需要提供一个占位符。
    parser.add_argument('--unet_checkpoint', type=str, 
                        default='/home/wdzjl/ultralytics/contour2calorie/snake_iters_1_scale_5.0.pth', 
                        help="Path to the original UNet checkpoint (required for model init).")
    
    args = parser.parse_args()
    
    predict(args)
