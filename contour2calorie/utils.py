# contour2calorie/utils.py
import cv2
import numpy as np
import torch
import os

def get_image_id_from_path(image_path):
    """
    修正: 从图片文件路径中提取菜品ID。
    ID现在是父目录的名称。
    例如: '.../dish_1561662216/rgb.png' -> 'dish_1561662216'
    """
    # os.path.dirname(image_path) 获取完整路径的目录部分
    # os.path.basename(...) 获取该目录部分的最后一段，即父目录名
    dish_id = os.path.basename(os.path.dirname(image_path))
    return dish_id

def create_initial_contour_from_bbox(bbox, num_points):
    """
    根据YOLOv8输出的边界框(bbox)，创建一个初始的矩形轮廓。
    bbox: [x_min, y_min, x_max, y_max]
    """
    x_min, y_min, x_max, y_max = bbox
    
    # 在矩形四条边上均匀采样点
    points = []
    # 上边
    points.extend([[x, y_min] for x in np.linspace(x_min, x_max, num_points // 4)])
    # 右边
    points.extend([[x_max, y] for y in np.linspace(y_min, y_max, num_points // 4)])
    # 下边
    points.extend([[x, y_max] for x in np.linspace(x_max, x_min, num_points // 4)])
    # 左边
    points.extend([[x_min, y] for y in np.linspace(y_max, y_min, num_points // 4)])
    
    contour = np.array(points, dtype=np.float32)
    
    # 返回一个批次为1的Tensor
    return torch.from_numpy(contour).unsqueeze(0)

def draw_results(image_np, initial_bbox, final_contour, config):
    """
    在图像上绘制最终结果，包括YOLO边界框和优化轮廓。
    """
    output_image = image_np.copy()
    
    # --- 绘制初始边界框 (红色) ---
    x_min, y_min, x_max, y_max = [int(c) for c in initial_bbox]
    cv2.rectangle(output_image, (x_min, y_min), (x_max, y_max), (255, 0, 0), 2)
    
    # --- 绘制最终轮廓 (绿色) ---
    contour_points = final_contour.squeeze().cpu().numpy().astype(np.int32)
    cv2.polylines(output_image, [contour_points], isClosed=True, color=(0, 255, 0), thickness=2)

    # --- 计算轮廓面积 ---
    area = cv2.contourArea(contour_points)

    # --- 准备文本信息 ---
    text_lines = [
        "--- Contour Analysis ---",
        f"  - YOLO BBox (Red)",
        f"  - Refined Contour (Green)",
        f"  - Contour Area: {area:.0f} pixels"
    ]

    # --- 绘制文本框 ---
    box_x, box_y = 10, 20
    line_height = int(config.FONT_SCALE * 30)
    
    text_sizes = [cv2.getTextSize(line, cv2.FONT_HERSHEY_SIMPLEX, config.FONT_SCALE, config.FONT_THICKNESS)[0] for line in text_lines]
    box_w = max(size[0] for size in text_sizes) + 20
    box_h = len(text_lines) * line_height + 10
    
    sub_img = output_image[box_y:box_y+box_h, box_x:box_x+box_w]
    white_rect = np.ones(sub_img.shape, dtype=np.uint8) * 255
    res = cv2.addWeighted(sub_img, 1 - config.OVERLAY_ALPHA, white_rect, config.OVERLAY_ALPHA, 1.0)
    output_image[box_y:box_y+box_h, box_x:box_x+box_w] = res

    for i, line in enumerate(text_lines):
        y_pos = box_y + (i + 1) * line_height - 5
        cv2.putText(output_image, line, (box_x + 10, y_pos), 
                    cv2.FONT_HERSHEY_SIMPLEX, 
                    config.FONT_SCALE, 
                    (0, 0, 0), 
                    config.FONT_THICKNESS, 
                    cv2.LINE_AA)

    return output_image


def masks_to_contours(masks: torch.Tensor, num_points: int = 128) -> torch.Tensor:
    """
    从二进制掩码中为批次中的每个掩码提取均匀采样的轮廓。
    这个函数是从 snake_food_segmentation/utils.py 移植过来的，
    用于支持 EfficientUNetSnake 模型。
    """
    batch_contours = []
    # 将 (B, 1, H, W) 的张量转换为 (B, H, W) 的NumPy数组列表
    masks_np = masks.squeeze(1).cpu().numpy().astype(np.uint8)

    for mask_np in masks_np:
        # 找到所有外部轮廓
        contours, _ = cv2.findContours(mask_np, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)

        if not contours:
            # 如果找不到轮廓，创建一个由零组成的占位符轮廓
            contour = np.zeros((num_points, 2), dtype=np.float32)
        else:
            # 选择最长的轮廓作为主轮廓
            contour = max(contours, key=len).squeeze(1).astype(np.float32)

            # 确保轮廓至少有两个点才能进行插值
            if len(contour) < 2:
                contour = np.array([contour[0]] * num_points, dtype=np.float32)
            else:
                # --- 沿轮廓进行均匀重采样 ---
                # 计算轮廓段的累积弧长
                segment_lengths = np.sqrt(np.sum(np.diff(contour, axis=0, append=contour[0:1])**2, axis=1))
                arc_len = np.sum(segment_lengths)

                # 处理退化轮廓（例如，所有点都相同）
                if arc_len < 1e-6:
                    contour = np.array([contour[0]] * num_points, dtype=np.float32)
                else:
                    # 在总弧长上创建均匀间隔的采样点
                    sampled_dists = np.linspace(0, arc_len, num_points, endpoint=False)
                    
                    # 计算累积长度以找到每个采样点所在的段
                    cumulative_lengths = np.cumsum(segment_lengths)
                    cumulative_lengths = np.insert(cumulative_lengths, 0, 0)
                    
                    # 找到每个采样距离对应的轮廓段索引
                    segment_indices = np.searchsorted(cumulative_lengths, sampled_dists, side='right') - 1

                    new_points = np.zeros((num_points, 2), dtype=np.float32)
                    for i, dist in enumerate(sampled_dists):
                        idx = segment_indices[i]
                        start_point = contour[idx]
                        end_point = contour[(idx + 1) % len(contour)]
                        
                        segment_len = segment_lengths[idx]
                        # 避免除以零
                        if segment_len < 1e-6:
                            t = 0.0
                        else:
                            # 计算插值比率
                            t = (dist - cumulative_lengths[idx]) / segment_len
                        
                        # 线性插值
                        new_points[i] = start_point * (1.0 - t) + end_point * t
                    
                    contour = new_points

        batch_contours.append(torch.from_numpy(contour))

    # 将轮廓列表堆叠成一个张量并移动到原始设备
    return torch.stack(batch_contours).to(masks.device)
