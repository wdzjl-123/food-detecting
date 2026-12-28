import io
import os
import shutil

import pandas as pd
import yaml
from PIL import Image
from sklearn.model_selection import train_test_split
from tqdm import tqdm

# --- Configuration ---
RAW_DATA_BASE_DIR = "/home/ps/深度学习/ultralytics/datasets/FoodSeg103"
RAW_DATA_PARQUET_DIR = os.path.join(RAW_DATA_BASE_DIR, "data")  # Assuming parquet files are in a 'data' subfolder
OUTPUT_BASE_DIR = "/home/ps/深度学习/ultralytics/datasets/FoodSeg103_final_split"

TRAIN_VAL_SPLIT_RATIO = 0.2  # Percentage of original train data to become new validation


# --- Helper function to save image and mask ---
def save_image_mask(df_row, output_img_dir, output_mask_dir, file_prefix, index):
    image = Image.open(io.BytesIO(df_row["image"]["bytes"])).convert("RGB")
    mask = Image.open(io.BytesIO(df_row["label"]["bytes"]))
    file_id = f"{file_prefix}_{index:05d}"
    image.save(os.path.join(output_img_dir, file_id + ".jpg"))
    mask.save(os.path.join(output_mask_dir, file_id + ".png"))


# --- Main processing function ---
def prepare_foodseg_dataset():
    print("--- Starting FoodSeg103 Dataset Preparation and Splitting ---")
    print(f"Raw data source: {RAW_DATA_PARQUET_DIR}")
    print(f"Output directory: {OUTPUT_BASE_DIR}")

    # Clean up previous output if exists
    if os.path.exists(OUTPUT_BASE_DIR):
        print(f"Cleaning up existing output directory: {OUTPUT_BASE_DIR}")
        shutil.rmtree(OUTPUT_BASE_DIR)

    # Create base output directories
    os.makedirs(OUTPUT_BASE_DIR, exist_ok=True)

    # --- 1. Process Original Validation Data (to become new Test Set) ---
    print("\n--- Processing original 'validation' data to become new 'test' set ---")
    test_img_dir = os.path.join(OUTPUT_BASE_DIR, "test", "images")
    test_mask_dir = os.path.join(OUTPUT_BASE_DIR, "test", "masks")
    os.makedirs(test_img_dir, exist_ok=True)
    os.makedirs(test_mask_dir, exist_ok=True)

    val_parquet_files = [
        f for f in os.listdir(RAW_DATA_PARQUET_DIR) if f.startswith("validation") and f.endswith(".parquet")
    ]
    if val_parquet_files:
        original_val_df = pd.concat([pd.read_parquet(os.path.join(RAW_DATA_PARQUET_DIR, f)) for f in val_parquet_files])
        original_val_df = original_val_df.reset_index(drop=True)
        print(f"Found {len(original_val_df)} samples in original validation set.")

        for index, row in tqdm(original_val_df.iterrows(), total=original_val_df.shape[0], desc="Saving test files"):
            save_image_mask(row, test_img_dir, test_mask_dir, "test", index)
    else:
        print("Warning: No 'validation' parquet files found. Test set will be empty.")

    # --- 2. Process Original Train Data (to be split into new Train and new Val) ---
    print("\n--- Processing original 'train' data for splitting ---")
    train_parquet_files = [
        f for f in os.listdir(RAW_DATA_PARQUET_DIR) if f.startswith("train") and f.endswith(".parquet")
    ]

    if train_parquet_files:
        original_train_df = pd.concat(
            [pd.read_parquet(os.path.join(RAW_DATA_PARQUET_DIR, f)) for f in train_parquet_files]
        )
        original_train_df = original_train_df.reset_index(drop=True)
        print(f"Found {len(original_train_df)} samples in original train set.")

        # Split original train into new train and new val
        new_train_df, new_val_df = train_test_split(original_train_df, test_size=TRAIN_VAL_SPLIT_RATIO, random_state=42)

        new_train_df = new_train_df.reset_index(drop=True)
        new_val_df = new_val_df.reset_index(drop=True)

        print(f"New train set size: {len(new_train_df)}")
        print(f"New validation set size: {len(new_val_df)}")

        # Save new train set
        new_train_img_dir = os.path.join(OUTPUT_BASE_DIR, "train", "images")
        new_train_mask_dir = os.path.join(OUTPUT_BASE_DIR, "train", "masks")
        os.makedirs(new_train_img_dir, exist_ok=True)
        os.makedirs(new_train_mask_dir, exist_ok=True)
        for index, row in tqdm(new_train_df.iterrows(), total=new_train_df.shape[0], desc="Saving new train files"):
            save_image_mask(row, new_train_img_dir, new_train_mask_dir, "train", index)

        # Save new validation set
        new_val_img_dir = os.path.join(OUTPUT_BASE_DIR, "val", "images")
        new_val_mask_dir = os.path.join(OUTPUT_BASE_DIR, "val", "masks")
        os.makedirs(new_val_img_dir, exist_ok=True)
        os.makedirs(new_val_mask_dir, exist_ok=True)
        for index, row in tqdm(new_val_df.iterrows(), total=new_val_df.shape[0], desc="Saving new validation files"):
            save_image_mask(row, new_val_img_dir, new_val_mask_dir, "val", index)

    else:
        print("Warning: No 'train' parquet files found. Train and new validation sets will be empty.")

    # --- 3. Generate data.yaml ---
    print("\n--- Generating data.yaml ---")
    data_yaml_content = {
        "path": os.path.relpath(OUTPUT_BASE_DIR, os.getcwd()),  # Relative path to project root
        "train": "train/images",
        "val": "val/images",
        "test": "test/images",
        "names": {i: str(i) for i in range(104)},  # Assuming 104 classes, adjust if needed
    }
    # Assuming data.yaml should be in the project root
    data_yaml_path = os.path.join(os.getcwd(), "data.yaml")
    with open(data_yaml_path, "w") as f:
        yaml.dump(data_yaml_content, f, default_flow_style=False)
    print(f"data.yaml generated at: {data_yaml_path}")

    print("\n--- Dataset preparation and splitting complete! ---")


if __name__ == "__main__":
    prepare_foodseg_dataset()
