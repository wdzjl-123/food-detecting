# contour2calorie/config.py
import torch

# --- 路径配置 ---
# 数据集原始路径
DATASET_DIR = "/home/wdzjl/ultralytics/datasets/nutrition5k/nutrition5k_dataset"
IMAGERY_DIR = f"{DATASET_DIR}/imagery/realsense_overhead"

# Contour2Calorie 项目路径
PROJECT_DIR = "/home/wdzjl/ultralytics/contour2calorie"
INPUT_DIR = f"{PROJECT_DIR}/input_images"
OUTPUT_DIR = f"{PROJECT_DIR}/output_results"

# --- 模型配置 ---
# YOLOv8 预训练模型
YOLO_MODEL_PATH = "yolov8s.pt"
# 蛇形卷积模型的路径 (我们之前训练好的)
SNAKE_MODEL_PATH = "/home/wdzjl/ultralytics/unet_snake_food_seg_best.pth"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# --- 框架参数 ---
# 蛇形卷积迭代次数
SNAKE_ITERATIONS = 3
# 轮廓上的采样点数
NUM_POINTS = 128

# --- 可视化配置 ---
# 在输出图像上标注的字体大小
FONT_SCALE = 0.8
# 字体粗细
FONT_THICKNESS = 2
# 叠加掩码的透明度
OVERLAY_ALPHA = 0.5
