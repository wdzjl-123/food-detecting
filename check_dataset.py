import os
import cv2
from tqdm import tqdm

def find_mismatched_files(image_dir, mask_dir):
    """
    Iterates through an image directory and checks if each corresponding mask
    has the same height and width.
    """
    print(f"\n--- Checking directory: {image_dir} ---")
    
    image_files = sorted([f for f in os.listdir(image_dir) if f.endswith(('.jpg', '.png'))])
    
    mismatched_found = False
    
    for image_name in tqdm(image_files, desc="Verifying file dimensions"):
        image_path = os.path.join(image_dir, image_name)
        
        # Construct the expected mask path
        mask_name = image_name.replace('.jpg', '.png')
        mask_path = os.path.join(mask_dir, mask_name)

        # 1. Check if mask file exists
        if not os.path.exists(mask_path):
            print(f"\n[ERROR] Mask file not found for image: {image_path}")
            print(f"          Expected mask at: {mask_path}")
            mismatched_found = True
            continue # Move to the next file

        # 2. Load image and mask
        image = cv2.imread(image_path)
        mask = cv2.imread(mask_path, cv2.IMREAD_UNCHANGED)

        # 3. Check if loading was successful
        if image is None:
            print(f"\n[ERROR] Failed to load image: {image_path}")
            mismatched_found = True
            continue
        
        if mask is None:
            print(f"\n[ERROR] Failed to load mask (it might be corrupted or empty): {mask_path}")
            mismatched_found = True
            continue

        # 4. THE FINAL CHECK: Compare dimensions
        img_h, img_w = image.shape[:2]
        mask_h, mask_w = mask.shape[:2]

        if img_h != mask_h or img_w != mask_w:
            print("\n" + "="*50)
            print("🚨🚨🚨 MISMATCH FOUND! 🚨🚨🚨")
            print(f"  Image File: {image_name} | Shape: ({img_h}, {img_w})")
            print(f"  Mask File:  {mask_name} | Shape: ({mask_h}, {mask_w})")
            print("="*50 + "\n")
            mismatched_found = True
            # Optional: uncomment the line below to stop after the first error
            # break 
            
    if not mismatched_found:
        print("✅ Congratulations! All files in this set have matching dimensions.")
    else:
        print("❌ Finished checking. Mismatches were found as listed above.")


if __name__ == '__main__':
    # --- CONFIGURE THESE PATHS ---
    BASE_DATA_PATH = 'datasets/FoodSeg103_final_split'
    
    TRAIN_IMG_DIR = os.path.join(BASE_DATA_PATH, 'train/images')
    TRAIN_MASK_DIR = os.path.join(BASE_DATA_PATH, 'train/masks')
    
    VAL_IMG_DIR = os.path.join(BASE_DATA_PATH, 'val/images')
    VAL_MASK_DIR = os.path.join(BASE_DATA_PATH, 'val/masks')
    # -----------------------------

    # 检查训练集
    find_mismatched_files(TRAIN_IMG_DIR, TRAIN_MASK_DIR)
    
    # 检查验证集
    find_mismatched_files(VAL_IMG_DIR, VAL_MASK_DIR)
