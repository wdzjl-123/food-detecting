import os
import pandas as pd
from PIL import Image
import io
from tqdm import tqdm
from sklearn.model_selection import train_test_split  # 需要安装 scikit-learn


def convert_foodseg_to_yolo_format(base_dir, test_split_ratio=0.2):
    """
    Converts the FoodSeg103 dataset from Parquet format to train, validation, and test sets.

    Args:
        base_dir (str): The base directory where the script is run.
        test_split_ratio (float): The proportion of the original validation set to be used as the new test set.
    """
    source_data_dir = os.path.join(base_dir, 'datasets', 'FoodSeg103', 'data')
    output_dir = os.path.join(base_dir, 'datasets', 'FoodSeg103_prepared')

    if not os.path.exists(source_data_dir):
        print(f"错误：源数据目录不存在: {source_data_dir}")
        return

    print(f"源数据目录: {source_data_dir}")
    print(f"输出目录: {output_dir}")
    print(f"测试集划分比例: {test_split_ratio:.2f}")

    # --- 1. 处理训练集 (保持不变) ---
    print("\n--- 正在处理 'train' 数据 ---")
    output_train_img_dir = os.path.join(output_dir, 'train', 'images')
    output_train_mask_dir = os.path.join(output_dir, 'train', 'masks')
    os.makedirs(output_train_img_dir, exist_ok=True)
    os.makedirs(output_train_mask_dir, exist_ok=True)

    train_parquet_files = [f for f in os.listdir(source_data_dir) if f.startswith('train') and f.endswith('.parquet')]
    if train_parquet_files:
        train_df = pd.concat([pd.read_parquet(os.path.join(source_data_dir, f)) for f in train_parquet_files])
        train_df = train_df.reset_index(drop=True)

        for index, row in tqdm(train_df.iterrows(), total=train_df.shape[0], desc="转换 train 文件"):
            image = Image.open(io.BytesIO(row['image']['bytes'])).convert("RGB")
            mask = Image.open(io.BytesIO(row['label']['bytes']))
            file_id = f"train_{index:05d}"
            image.save(os.path.join(output_train_img_dir, file_id + '.jpg'))
            mask.save(os.path.join(output_train_mask_dir, file_id + '.png'))
    else:
        print("警告: 未找到 'train' 的 Parquet 文件。")

    # --- 2. 处理原始验证集，并将其划分为新的验证集和测试集 ---
    print("\n--- 正在处理和划分 'validation' 数据 ---")
    val_parquet_files = [f for f in os.listdir(source_data_dir) if
                         f.startswith('validation') and f.endswith('.parquet')]

    if val_parquet_files:
        # 加载所有原始验证数据
        original_val_df = pd.concat([pd.read_parquet(os.path.join(source_data_dir, f)) for f in val_parquet_files])

        # 使用 scikit-learn 进行随机划分
        # random_state 确保每次划分的结果都一样，保证实验的可复现性
        new_val_df, test_df = train_test_split(original_val_df, test_size=test_split_ratio, random_state=42)

        # 重置划分后的 DataFrame 索引
        new_val_df = new_val_df.reset_index(drop=True)
        test_df = test_df.reset_index(drop=True)

        print(f"原始验证集数量: {len(original_val_df)}")
        print(f"新的验证集数量: {len(new_val_df)}")
        print(f"新的测试集数量: {len(test_df)}")

        # 创建新的验证集和测试集目录
        output_val_img_dir = os.path.join(output_dir, 'validation', 'images')
        output_val_mask_dir = os.path.join(output_dir, 'validation', 'masks')
        output_test_img_dir = os.path.join(output_dir, 'test', 'images')
        output_test_mask_dir = os.path.join(output_dir, 'test', 'masks')

        os.makedirs(output_val_img_dir, exist_ok=True)
        os.makedirs(output_val_mask_dir, exist_ok=True)
        os.makedirs(output_test_img_dir, exist_ok=True)
        os.makedirs(output_test_mask_dir, exist_ok=True)

        # 保存新的验证集
        for index, row in tqdm(new_val_df.iterrows(), total=new_val_df.shape[0], desc="转换 validation 文件"):
            image = Image.open(io.BytesIO(row['image']['bytes'])).convert("RGB")
            mask = Image.open(io.BytesIO(row['label']['bytes']))
            file_id = f"val_{index:05d}"
            image.save(os.path.join(output_val_img_dir, file_id + '.jpg'))
            mask.save(os.path.join(output_val_mask_dir, file_id + '.png'))

        # 保存新的测试集
        for index, row in tqdm(test_df.iterrows(), total=test_df.shape[0], desc="转换 test 文件"):
            image = Image.open(io.BytesIO(row['image']['bytes'])).convert("RGB")
            mask = Image.open(io.BytesIO(row['label']['bytes']))
            file_id = f"test_{index:05d}"
            image.save(os.path.join(output_test_img_dir, file_id + '.jpg'))
            mask.save(os.path.join(output_test_mask_dir, file_id + '.png'))

    else:
        print("警告: 未找到 'validation' 的 Parquet 文件。")

    print("\n转换和划分完成！")
    print(f"处理后的数据已保存到: {output_dir}")


if __name__ == '__main__':
    # 在运行前，确保已安装 scikit-learn: pip install scikit-learn
    base_directory = '/home/wdzjl/ultralytics'
    # 将原始验证集的 20% 划分为测试集，80% 保留为新的验证集
    convert_foodseg_to_yolo_format(base_directory, test_split_ratio=0.2)