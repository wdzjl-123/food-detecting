# contour2calorie/main.py
import os
import sys
import cv2

# 将项目根目录添加到Python路径中，以解决模块导入问题
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

import torch
import numpy as np
from tqdm import tqdm
import albumentations as A
from albumentations.pytorch import ToTensorV2
import random
from datetime import datetime
from ultralytics import YOLO

# 导入我们自己的模块
from . import config
from .nutrition_handler import NutritionHandler
from .models import EfficientContourRefiner
from .utils import get_image_id_from_path, create_initial_contour_from_bbox, draw_results

def get_image_paths(input_dir, num_images):
    """
    从源数据目录中获取一个随机的图片路径列表。
    """
    all_rgb_images = []
    print(f"正在从 '{input_dir}' 中搜索图片...")
    for root, dirs, files in os.walk(input_dir):
        for file in files:
            if file == 'rgb.png':
                all_rgb_images.append(os.path.join(root, file))
    
    if not all_rgb_images:
        raise FileNotFoundError(f"在 '{input_dir}' 或其子目录中找不到任何 'rgb.png' 文件。")
        
    print(f"总共找到 {len(all_rgb_images)} 张图片。")
    
    if num_images is not None and num_images < len(all_rgb_images):
        print(f"将随机选择 {num_images} 张进行处理。")
        return random.sample(all_rgb_images, num_images)
    else:
        print("将处理所有找到的图片。")
        return all_rgb_images

def process_image(image_path, yolo_model, contour_model, nutrition_handler, output_dir):
    """
    对单张图片执行完整的 Contour2Calorie 分析流程。
    """
    # --- 1. 加载图像 ---
    image_bgr = cv2.imread(image_path)
    if image_bgr is None:
        print(f"警告: 无法读取图片 {image_path}，已跳过。")
        return
    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)

    # --- 2. 模块一: YOLOv8 目标检测 ---
    yolo_results = yolo_model(image_rgb, verbose=False)
    
    if len(yolo_results[0].boxes) == 0:
        print(f"警告: 在 {os.path.basename(image_path)} 中未检测到任何物体，已跳过。")
        return
        
    boxes = yolo_results[0].boxes.xyxy.cpu().numpy()
    areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    largest_bbox = boxes[np.argmax(areas)]

    # --- 3. 获取菜品ID并查询营养信息 ---
    dish_id = get_image_id_from_path(image_path)
    nutrition_info = nutrition_handler.get_nutrition_info(dish_id)
    if nutrition_info is None:
        print(f"警告: 找不到 {dish_id} 的营养信息，已跳过。")
        return
    nutrition_info['dish_id'] = dish_id

    # --- 4. 模块二: 轮廓优化 ---
    transform = A.Compose([
        A.Resize(height=256, width=256),
        A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ToTensorV2(),
    ])
    transformed = transform(image=image_rgb)
    image_tensor = transformed['image'].unsqueeze(0).to(config.DEVICE)
    
    features = contour_model.get_features(image_tensor)
    
    initial_contour = create_initial_contour_from_bbox(largest_bbox, config.NUM_POINTS)
    
    h_orig, w_orig, _ = image_rgb.shape
    h_unet, w_unet = 256, 256
    scaled_initial_contour = initial_contour.clone()
    scaled_initial_contour[..., 0] *= (w_unet / w_orig)
    scaled_initial_contour[..., 1] *= (h_unet / h_orig)

    final_scaled_contour = contour_model.refine_contour(scaled_initial_contour, features)
    
    final_contour = final_scaled_contour.clone()
    final_contour[..., 0] *= (w_orig / w_unet)
    final_contour[..., 1] *= (h_orig / h_unet)

    # --- 5. 可视化结果 ---
    result_image = draw_results(image_rgb, largest_bbox, final_contour, nutrition_info, config)
    
    # --- 6. 保存结果 ---
    output_filename = f"analyzed_{os.path.basename(os.path.dirname(image_path))}.png"
    output_path = os.path.join(output_dir, output_filename)
    
    result_image_bgr = cv2.cvtColor(result_image, cv2.COLOR_RGB2BGR)
    cv2.imwrite(output_path, result_image_bgr)


def main():
    """
    Contour2Calorie 框架主函数。
    """
    print("--- 开始运行 Contour2Calorie 框架 (V2: 检测后优化) ---")

    # --- 初始化 ---
    print("1. 初始化营养处理器...")
    try:
        nutrition_handler = NutritionHandler(config.METADATA_DIR)
    except FileNotFoundError as e:
        print(f"错误: {e}")
        return

    print("2. 初始化模型...")
    yolo_model = YOLO(config.YOLO_MODEL_PATH)
    
    contour_model = EfficientContourRefiner(
        num_points=config.NUM_POINTS, 
        iterations=config.SNAKE_ITERATIONS,
        device=config.DEVICE
    )
    contour_model.load_snake_weights(config.SNAKE_MODEL_PATH)
    contour_model.eval()

    # --- 获取输入图片列表 ---
    try:
        image_paths = get_image_paths(config.IMAGERY_DIR, num_images=5)
    except FileNotFoundError as e:
        print(f"错误: {e}")
        return
        
    print(f"3. 准备处理 {len(image_paths)} 张图片...")

    # --- 创建带时间戳的输出子目录 ---
    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    output_subdir = os.path.join(config.OUTPUT_DIR, timestamp)
    os.makedirs(output_subdir, exist_ok=True)

    # --- 主循环 ---
    for image_path in tqdm(image_paths, desc="处理图片"):
        process_image(image_path, yolo_model, contour_model, nutrition_handler, output_subdir)

    print("\n--- 所有图片处理完毕 ---")
    print(f"结果已保存到: {output_subdir}")


if __name__ == '__main__':
    main()
