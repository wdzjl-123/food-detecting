# finetune_yolo.py
from ultralytics import YOLO

# 目标：
# 1. 验证YOLOv8的微调流程是否能正常工作。
# 2. 生成一个我们自己训练的模型权重（best.pt），用于后续集成。
#
# 我们使用 coco8-seg 数据集，因为它小、标准且能被ultralytics自动下载。
# 这让我们能快速完成训练，聚焦于验证流程本身，而不是数据准备。

def main():
    """
    使用 coco8-seg 数据集对 yolov8s-seg.pt 模型进行微调。
    """
    print("--- 开始YOLOv8分割模型的微调流程 ---")

    # 1. 加载预训练的YOLOv8分割模型
    # 我们选择 's' (small) 模型，因为它在速度和精度之间有很好的平衡。
    model = YOLO('yolov8s-seg.pt')
    print("成功加载预训练模型: yolov8s-seg.pt")

    # 2. 开始训练
    # data='coco8-seg.yaml': ultralytics会自动下载和准备这个数据集。
    # epochs=10: 我们只训练10个周期，因为目的是快速验证流程。
    # imgsz=640: 使用标准的图像尺寸。
    # project='runs/finetune': 将所有输出保存在一个特定的项目文件夹中。
    # name='yolov8s_coco8_expert': 为这次训练运行����定一个清晰的名称。
    print("开始在 coco8-seg 数据集上进行训练...")
    results = model.train(
        data='coco8-seg.yaml',
        epochs=10,
        imgsz=640,
        project='runs/finetune',
        name='yolov8s_coco8_expert',
        exist_ok=True # 如果目录已存在，则覆盖
    )
    
    print("\n--- 微调完成 ---")
    print(f"训练结果已保存。")
    # ultralytics会自动打印出最佳模型的保存路径，通常是：
    # runs/finetune/yolov8s_coco8_expert/weights/best.pt
    print("请检查上述路径以获取最佳模型权重。")

if __name__ == '__main__':
    main()
