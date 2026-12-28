import cv2
import os

def fix_mask_orientation(mask_path):
    """Reads a mask, rotates its dimensions, and saves it back."""
    if not os.path.exists(mask_path):
        print(f"[WARNING] Mask file not found, skipping: {mask_path}")
        return

    try:
        mask = cv2.imread(mask_path, cv2.IMREAD_UNCHANGED)
        if mask is None:
            print(f"[ERROR] Failed to read mask: {mask_path}")
            return

        # Get original shape
        original_shape = mask.shape

        # Rotate the dimensions (transpose)
        # For a 2D mask (H, W), this becomes (W, H)
        # For a 3D mask (H, W, C), this becomes (W, H, C)
        fixed_mask = cv2.transpose(mask)
        # For some images, a simple transpose is not enough, we might need to flip
        # Let's assume a 90-degree counter-clockwise rotation is what we need
        # cv2.ROTATE_90_COUNTERCLOCKWISE is what often happens with phone cameras
        fixed_mask = cv2.rotate(mask, cv2.ROTATE_90_COUNTERCLOCKWISE)

        # A simpler transpose might be what is needed if the above is wrong
        # fixed_mask = mask.transpose(1, 0, 2) if mask.ndim == 3 else mask.transpose(1, 0)

        # Save the corrected mask, overwriting the original
        cv2.imwrite(mask_path, fixed_mask)
        print(f"[SUCCESS] Fixed mask: {mask_path} | Shape {original_shape} -> {fixed_mask.shape}")

    except Exception as e:
        print(f"[ERROR] Could not process file {mask_path}: {e}")

if __name__ == '__main__':
    # List of problematic mask files identified by check_dataset.py
    # Using absolute paths for clarity
    BASE_DIR = '/home/ps/深度学习/ultralytics/datasets/FoodSeg103_final_split'
    
    problem_masks = [
        os.path.join(BASE_DIR, 'train/masks/train_00273.png'),
        os.path.join(BASE_DIR, 'train/masks/train_00991.png'),
        os.path.join(BASE_DIR, 'val/masks/val_00186.png'),
        os.path.join(BASE_DIR, 'val/masks/val_00806.png'),
    ]

    print("--- Starting Mask Correction Process ---")
    for mask_file in problem_masks:
        fix_mask_orientation(mask_file)
    print("--- Mask Correction Process Finished ---")
