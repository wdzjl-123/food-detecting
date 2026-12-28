# contour2calorie/predict_attention_unet.py
import os

# 将项目根目录添加到Python路径中
import sys

import albumentations as A
import cv2
import numpy as np
import torch
from albumentations.pytorch import ToTensorV2
from PIL import Image
from tqdm import tqdm

project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

# 从模型定义文件中导入模型
from snake_food_segmentation.models.efficient_unet_attention import EfficientUNetAttention

# =================================================================================
# 1. 配置
# =================================================================================
# 测试图像的路径
INPUT_IMAGE_DIR = os.path.join(project_root, "test/images/")
# 模型权重的路径
MODEL_PATH = os.path.join(project_root, "efficientnet_b3_unet_attention_best.pth")
# 预测结果的保存路径
OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "predict_attention_unet_results/")

# 模型和图像参数
ENCODER_NAME = "efficientnet_b3"
IMAGE_SIZE = 256
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


# =================================================================================
# 2. 预测函数
# =================================================================================
def predict_and_save(model, image_path, transform, device, output_dir):
    """对单张图片进行预测并保存结果."""
    # 读取和预处理图像
    original_image = Image.open(image_path).convert("RGB")
    image_np = np.array(original_image)

    augmented = transform(image=image_np)
    image_tensor = augmented["image"].unsqueeze(0).to(device)

    model.eval()
    with torch.no_grad():
        # 模型预测
        logits_pred = model(image_tensor)
        # 将输出转换为概率，然后二值化为0或1的掩码
        prob_mask = torch.sigmoid(logits_pred)
        binary_mask = (prob_mask > 0.5).float().squeeze().cpu().numpy()

    # 创建一个彩色的掩码用于可视化 (这次用蓝色来区分)
    color_mask = np.zeros((binary_mask.shape[0], binary_mask.shape[1], 3), dtype=np.uint8)
    color_mask[binary_mask == 1] = [255, 0, 0]  # 将掩码区域设置为蓝色

    # 将原始图像和彩色掩码叠加
    original_image_resized = cv2.resize(image_np, (IMAGE_SIZE, IMAGE_SIZE))
    overlay_image = cv2.addWeighted(original_image_resized, 0.6, color_mask, 0.4, 0)

    # 保存结果
    base_filename = os.path.splitext(os.path.basename(image_path))[0]

    # 保存二值化掩码
    mask_filename = os.path.join(output_dir, f"{base_filename}_mask.png")
    cv2.imwrite(mask_filename, (binary_mask * 255).astype(np.uint8))

    # 保存叠加后的图像
    overlay_filename = os.path.join(output_dir, f"{base_filename}_overlay.png")
    cv2.imwrite(overlay_filename, cv2.cvtColor(overlay_image, cv2.COLOR_RGB2BGR))


# =================================================================================
# 3. 主函数
# =================================================================================
def main():
    print("--- Starting Prediction with EfficientUNetAttention ---")
    print(f"Using device: {DEVICE}")
    print(f"Loading model from: {MODEL_PATH}")
    print(f"Reading images from: {INPUT_IMAGE_DIR}")
    print(f"Saving results to: {OUTPUT_DIR}")

    # 检查路径是否存在
    if not os.path.exists(MODEL_PATH):
        print(f"错误: 模型文件未找到 at '{MODEL_PATH}'")
        return
    if not os.path.isdir(INPUT_IMAGE_DIR):
        print(f"错误: 输入图像目录未找到 at '{INPUT_IMAGE_DIR}'")
        return

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # 定义与训练时相同的图像变换
    transform = A.Compose(
        [
            A.Resize(IMAGE_SIZE, IMAGE_SIZE),
            A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ToTensorV2(),
        ]
    )

    # 加载模型
    model = EfficientUNetAttention(encoder_name=ENCODER_NAME).to(DEVICE)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=torch.device(DEVICE)))

    # 获取所有图像文件
    image_files = [f for f in os.listdir(INPUT_IMAGE_DIR) if f.endswith((".png", ".jpg", ".jpeg"))]

    if not image_files:
        print("在输入目录中没有找到图像文件。")
        return

    # 循环处理每张图片
    for filename in tqdm(image_files, desc="Processing images"):
        image_path = os.path.join(INPUT_IMAGE_DIR, filename)
        predict_and_save(model, image_path, transform, DEVICE, OUTPUT_DIR)

    print("\n--- Prediction Finished ---")
    print(f"All results have been saved to '{OUTPUT_DIR}'")


if __name__ == "__main__":
    main()
