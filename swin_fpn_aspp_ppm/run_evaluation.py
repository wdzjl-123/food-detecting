import torch
import yaml
import argparse
import os
from torch.utils.data import DataLoader

# Import necessary components from other files in the module
from .model import SwinFPNASPPPPM
from .dataset import SemanticFoodSegDataset, get_val_transforms, collate_fn
from .evaluate import evaluate as perform_evaluation # Rename to avoid conflict

def main():
    parser = argparse.ArgumentParser(description="Evaluate a trained segmentation model on the test set.")
    parser.add_argument('--config', type=str, required=True, help='Path to the evaluation YAML configuration file.')
    parser.add_argument('--weights', type=str, required=True, help='Path to the trained model weights (.pth file).')
    args = parser.parse_args()

    # --- Load Configurations ---
    with open(args.config, 'r') as f:
        config = yaml.safe_load(f)

    with open(config['data_config'], 'r') as f:
        data_paths = yaml.safe_load(f)

    # --- Setup Device ---
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if torch.cuda.is_available():
        print(f"Using device: {torch.cuda.get_device_name(0)}")
    else:
        print("Using device: CPU")

    # --- Create Test Dataset and DataLoader ---
    print("Loading test set...")
    test_img_dir = os.path.join(data_paths['path'], data_paths['test'])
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
    model = SwinFPNASPPPPM(config).to(device)

    # --- Load Trained Weights ---
    print(f"Loading trained weights from {args.weights}...")
    state_dict = torch.load(args.weights, map_location='cpu')
    model.load_state_dict(state_dict)
    print("Weights loaded successfully.")

    # --- Run Evaluation ---
    from .evaluate import calculate_metrics
    from tqdm import tqdm

    model.eval()
    num_classes = config['num_classes']
    total_intersection = torch.zeros(num_classes, device=device)
    total_union = torch.zeros(num_classes, device=device)
    total_target_count = torch.zeros(num_classes, device=device)
    total_correct_pixels = 0
    total_pixels = 0

    with torch.no_grad():
        for images, masks, _, _ in tqdm(test_loader, desc="Evaluating on Test Set"):
            images = images.to(device)
            masks = masks.to(device)

            with torch.cuda.amp.autocast(enabled=torch.cuda.is_available()):
                seg_logits, _, _ = model(images)
            
            predictions = torch.argmax(seg_logits, dim=1)

            # Update totals
            for cls in range(num_classes):
                total_intersection[cls] += ((predictions == cls) & (masks == cls)).sum()
                total_union[cls] += ((predictions == cls) | (masks == cls)).sum()
                total_target_count[cls] += (masks == cls).sum()
            
            total_correct_pixels += (predictions == masks).sum()
            total_pixels += masks.numel()

    # Calculate final metrics
    iou_per_class = total_intersection / total_union
    acc_per_class = total_intersection / total_target_count

    # Handle potential NaN (for classes not in test set)
    miou = torch.nanmean(iou_per_class).item()
    macc = torch.nanmean(acc_per_class).item()
    aacc = (total_correct_pixels / total_pixels).item()

    print("\n--- Test Set Evaluation Results ---")
    print(f"Overall Pixel Accuracy (aAcc): {aacc:.4f}")
    print(f"Mean Class Accuracy (mAcc):   {macc:.4f}")
    print(f"Mean IoU (mIoU):              {miou:.4f}")
    print("-----------------------------------")
    # for i, iou in enumerate(iou_per_class):
    #     if not torch.isnan(iou):
    #         print(f"  Class {i:03d} IoU: {iou:.4f}")

if __name__ == '__main__':
    main()