# contour2calorie/check_dataset_integrity.py
import os
from PIL import Image
from tqdm import tqdm

# --- 配置 ---
# 请确保这个路径与您 train_efficient_unet.py 脚本中的路径一致
DATA_DIR = "/home/wdzjl/ultralytics/datasets/FoodSeg103_prepared/" 

# 定义要检查的数据集分割
sets_to_check = {
    "Training Set": {
        "images": os.path.join(DATA_DIR, "train/images/"),
        "masks": os.path.join(DATA_DIR, "train/masks/")
    },
    "Validation Set": {
        "images": os.path.join(DATA_DIR, "validation/images/"),
        "masks": os.path.join(DATA_DIR, "validation/masks/")
    }
}

def check_integrity(image_dir, mask_dir, set_name):
    """
    检查单个数据集分割（如训练集）的完整性。
    """
    print(f"\n--- Checking Integrity of {set_name} ---")
    
    # 检查目录是否存在
    if not os.path.isdir(image_dir) or not os.path.isdir(mask_dir):
        print(f"❌ Error: Directory not found for {set_name}.")
        print(f"  - Image Dir Checked: {image_dir}")
        print(f"  - Mask Dir Checked: {mask_dir}")
        return False

    # 1. 获取所有图片和掩码的基名（不含扩展名）
    try:
        image_basenames = {os.path.splitext(f)[0] for f in os.listdir(image_dir)}
        mask_basenames = {os.path.splitext(f)[0] for f in os.listdir(mask_dir)}
    except FileNotFoundError as e:
        print(f"❌ Error reading directory: {e}")
        return False

    print(f"Found {len(image_basenames)} images and {len(mask_basenames)} masks.")

    # 2. 检查文件配对情况
    missing_masks = image_basenames - mask_basenames
    missing_images = mask_basenames - image_basenames
    
    is_paired = True
    if missing_masks:
        print(f"🟡 Warning: Found {len(missing_masks)} images with no corresponding mask.")
        for basename in list(missing_masks)[:5]: # 只显示前5个例子
            print(f"  - Missing mask for image: {basename}.jpg")
        is_paired = False
        
    if missing_images:
        print(f"🟡 Warning: Found {len(missing_images)} masks with no corresponding image.")
        for basename in list(missing_images)[:5]: # 只显示前5个例子
            print(f"  - Missing image for mask: {basename}.png")
        is_paired = False

    if is_paired:
        print("✅ All images and masks are perfectly paired.")

    # 3. 检查文件损坏情况
    corrupted_files = []
    common_basenames = image_basenames.intersection(mask_basenames)
    
    print(f"Checking {len(common_basenames)} paired files for corruption...")
    for basename in tqdm(common_basenames, desc=f"Verifying {set_name} files"):
        img_path = os.path.join(image_dir, basename + '.jpg')
        mask_path = os.path.join(mask_dir, basename + '.png')
        
        # 检查图片
        try:
            with Image.open(img_path) as img:
                img.verify() # 验证文件头和数据流
        except Exception as e:
            corrupted_files.append(img_path)
            # print(f"Corrupted image {img_path}: {e}")

        # 检查掩码
        try:
            with Image.open(mask_path) as mask:
                mask.verify()
        except Exception as e:
            corrupted_files.append(mask_path)
            # print(f"Corrupted mask {mask_path}: {e}")

    if corrupted_files:
        print(f"🔴 Error: Found {len(corrupted_files)} corrupted files.")
        for file_path in corrupted_files[:10]: # 只显示前10个例子
            print(f"  - Corrupted file: {file_path}")
        return False
    else:
        print("✅ All paired files seem to be valid and not corrupted.")
        return True


def main():
    print("=============================================")
    print("    Dataset Integrity Check Tool")
    print("=============================================")
    
    all_ok = True
    for set_name, paths in sets_to_check.items():
        if not check_integrity(paths["images"], paths["masks"], set_name):
            all_ok = False
            
    print("\n--- Final Summary ---")
    if all_ok:
        print("✅ Congratulations! Your dataset appears to be complete and in good health.")
    else:
        print("‼️ Your dataset has some issues. Please review the warnings/errors above.")

if __name__ == '__main__':
    main()
