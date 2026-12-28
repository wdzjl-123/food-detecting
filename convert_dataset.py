

import pandas as pd
from PIL import Image
import numpy as np
import os
from tqdm import tqdm

def parquet_to_yolo_seg(parquet_path, output_dir):
    """
    Converts a Parquet file with image and mask data to YOLOv8 segmentation format.

    Args:
        parquet_path (str): Path to the input Parquet file.
        output_dir (str): Directory to save the output images and labels.
    """
    df = pd.read_parquet(parquet_path)

    images_dir = os.path.join(output_dir, 'images')
    labels_dir = os.path.join(output_dir, 'labels')
    os.makedirs(images_dir, exist_ok=True)
    os.makedirs(labels_dir, exist_ok=True)

    for index, row in tqdm(df.iterrows(), total=df.shape[0]):
        image_bytes = row['image']['bytes']
        mask_bytes = row['mask']['bytes']
        
        # Create a unique filename
        filename = f"{os.path.splitext(os.path.basename(parquet_path))[0]}_{index}"

        # Save image
        image = Image.open(io.BytesIO(image_bytes))
        image_path = os.path.join(images_dir, f"{filename}.png")
        image.save(image_path)

        # Save mask and convert to YOLO segmentation format
        mask = Image.open(io.BytesIO(mask_bytes))
        mask_array = np.array(mask)
        
        label_path = os.path.join(labels_dir, f"{filename}.txt")
        with open(label_path, 'w') as f:
            # Find unique classes in the mask (excluding background 0)
            unique_classes = np.unique(mask_array)
            unique_classes = unique_classes[unique_classes != 0]

            for class_id in unique_classes:
                # Create a binary mask for the current class
                class_mask = (mask_array == class_id).astype(np.uint8)
                
                # Find contours
                contours, _ = cv2.findContours(class_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                
                if not contours:
                    continue

                # Assuming the largest contour is the object
                contour = max(contours, key=cv2.contourArea)
                
                # Normalize contour points
                h, w = mask_array.shape
                normalized_contour = contour.astype(np.float32).reshape(-1, 2)
                normalized_contour[:, 0] /= w
                normalized_contour[:, 1] /= h
                
                # Write to file
                f.write(f"{class_id} ")
                f.write(" ".join([f"{p[0]:.6f} {p[1]:.6f}" for p in normalized_contour]))
                f.write("\n")


if __name__ == '__main__':
    import argparse
    import io
    import cv2

    parser = argparse.ArgumentParser(description="Convert Parquet to YOLOv8 segmentation format.")
    parser.add_argument("input_files", nargs='+', help="Path to the input Parquet file(s).")
    parser.add_argument("output_dir", help="Directory to save the output images and labels.")
    
    args = parser.parse_args()

    for file in args.input_files:
        print(f"Processing {file}...")
        dataset_type = os.path.splitext(os.path.basename(file))[0].split('-')[0] # train or validation
        output_subdir = os.path.join(args.output_dir, dataset_type)
        parquet_to_yolo_seg(file, output_subdir)

    print("Conversion complete.")

