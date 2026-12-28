import torch
import yaml
import argparse
import os
from torch.utils.data import DataLoader

# Import from the new MCBA model file
from .model_mcba import SegformerMCBA
# Import from parent directory modules
from ..dataset import SemanticFoodSegDataset, get_val_transforms, collate_fn
# Import the evaluation logic from the original evaluate.py
from swin_fpn_aspp_ppm.evaluate import calculate_metrics, reduce_tensor

def main():
    parser = argparse.ArgumentParser(description="Evaluate a trained MCBA segmentation model on the test set.")
    parser.add_argument('--config', type=str, required=True, help='Path to the evaluation YAML configuration file.')
    parser.add_argument('--weights', type=str, required=True, help='Path to the trained model weights (.pth file).')
    args = parser.parse_args()

    # --- Load Configurations ---
    with open(args.config, 'r') as f:
        config = yaml.safe_load(f)

    # Load data paths from data.yaml (assumed to be in project root)
    data_config_path = config['data_config']
    with open(data_config_path, 'r') as f:
        data_paths = yaml.safe_load(f)

    # --- Setup Device ---
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if torch.cuda.is_available():
        print(f"Using device: {torch.cuda.get_device_name(0)}")
    else:
        print("Using device: CPU")

    # --- Create Test Dataset and DataLoader ---
    print("Loading test set...")
    base_path = os.getcwd() # Assumes script is run from project root
    test_img_dir = os.path.join(base_path, data_paths['path'], data_paths['test'])
    test_mask_dir = test_img_dir.replace('images', 'masks')

    test_dataset = SemanticFoodSegDataset(
        test_img_dir, 
        test_mask_dir, 
        transform=get_val_transforms(config['img_size']), 
        num_classes=config['num_classes']
    )
    test_loader = DataLoader(
        test_dataset, 
        batch_size=config['batch_size_per_gpu'], 
        shuffle=False, 
        num_workers=config['num_workers'],
        collate_fn=collate_fn
    )
    print(f"Loaded test dataset with {len(test_dataset)} images.")

    # --- Initialize Model ---
    print("Initializing model...")
    model = SegformerMCBA(config).to(device)

    # --- Load Trained Weights ---
    print(f"Loading trained weights from {args.weights}...")
    state_dict = torch.load(args.weights, map_location='cpu')
    model.load_state_dict(state_dict)
    print("Weights loaded successfully.")

    # --- Run Evaluation ---
    model.eval()
    num_classes = config['num_classes']
    total_miou = 0.0
    total_macc = 0.0
    total_aacc = 0.0
    num_batches = 0

    with torch.no_grad():
        from tqdm import tqdm
        progress_bar = tqdm(test_loader, desc="Evaluating on Test Set")
        for images, masks, _, _ in progress_bar:
            images = images.to(device)
            masks = masks.to(device)

            with torch.cuda.amp.autocast(enabled=torch.cuda.is_available()):
                seg_logits = model(images)
            
            predictions = torch.argmax(seg_logits, dim=1)

            # Calculate metrics for current batch
            batch_miou, batch_macc, batch_aacc = calculate_metrics(predictions, masks, num_classes)

            # Accumulate metrics
            total_miou += batch_miou
            total_macc += batch_macc
            total_aacc += batch_aacc
            num_batches += 1

    # Average metrics
    avg_miou = total_miou / num_batches if num_batches > 0 else 0.0
    avg_macc = total_macc / num_batches if num_batches > 0 else 0.0
    avg_aacc = total_aacc / num_batches if num_batches > 0 else 0.0

    print("\n--- Test Set Evaluation Results (MCBA) ---")
    print(f"Overall Pixel Accuracy (aAcc): {avg_aacc:.4f}")
    print(f"Mean Class Accuracy (mAcc):   {avg_macc:.4f}")
    print(f"Mean IoU (mIoU):              {avg_miou:.4f}")
    print("------------------------------------------")

if __name__ == '__main__':
    main()
