import torch
import torch.distributed as dist
from tqdm import tqdm
import torchmetrics
import os 
import yaml 
import logging 

# Import model and dataset components
from .model import SwinBiFPNDAA 
from .dataset import SemanticFoodSegDataset, get_val_transforms, collate_fn 
from torch.utils.data import DataLoader 
import torch.nn.functional as F

@torch.no_grad()
def evaluate(model, dataloader, device, num_classes):
    """
    Evaluates the model on the validation/test set with Test-Time Augmentation (TTA).
    Returns the mean IoU, mean Accuracy, and overall Accuracy.
    """
    model.eval()
    
    jaccard = torchmetrics.JaccardIndex(
        task="multiclass", 
        num_classes=num_classes, 
        ignore_index=0 # Usually background is ignored in mIoU calculation
    ).to(device)
    accuracy_macro = torchmetrics.Accuracy(
        task="multiclass", 
        num_classes=num_classes, 
        ignore_index=0, 
        average='macro'
    ).to(device)
    accuracy_micro = torchmetrics.Accuracy(
        task="multiclass", 
        num_classes=num_classes, 
        ignore_index=0, 
        average='micro'
    ).to(device)
    
    progress_bar = tqdm(dataloader, desc="Evaluating with TTA", disable=False) 
    for images, masks, _ in progress_bar:
        images = images.to(device)
        masks = masks.to(device)
        
        # --- TTA Logic ---
        # 1. Original prediction
        seg_logits_original, _, _ = model(images)
        
        # 2. Flipped prediction
        images_flipped = torch.flip(images, dims=[3])
        seg_logits_flipped, _, _ = model(images_flipped)
        
        # 3. Flip back the prediction from the flipped image
        seg_logits_flipped_restored = torch.flip(seg_logits_flipped, dims=[3])
        
        # 4. Average the original and restored-flipped predictions
        final_seg_logits = (seg_logits_original + seg_logits_flipped_restored) / 2.0
        
        # Update metrics with the averaged prediction
        jaccard.update(final_seg_logits, masks)
        accuracy_macro.update(final_seg_logits, masks)
        accuracy_micro.update(final_seg_logits, masks)

    miou = jaccard.compute()
    macc = accuracy_macro.compute()
    aacc = accuracy_micro.compute()
    
    jaccard.reset()
    accuracy_macro.reset()
    accuracy_micro.reset()
    
    return miou, macc, aacc

if __name__ == '__main__':
    # --- Setup Logging ---
    logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

    # --- Configuration ---
    # Load data.yaml
    with open('data.yaml', 'r') as f:
        data_config = yaml.safe_load(f)

    # Define model configuration (should match train.py's model config)
    model_config = {
        'num_classes': 104, # Should match your dataset
        'img_size': 512, # Should match your training resolution
        'backbone': {
            'backbone_name': 'swin_large_patch4_window7_224',
            'pretrained': False, 
            'out_indices': (0, 1, 2, 3),
        },
        'sota': {
            'aspp_out_channels': 256,
            'ppm_out_channels': 512,
            'fusion_out_channels': 512,
        },
        'fpn_out_channels': 256,
    }

    # Path to the trained model weights
    weights_path = 'swin_bifpn_daa_best.pth' # Adjust if your saved model has a different name

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logging.info(f"Using device: {device}")

    # --- Instantiate Model ---
    model = SwinBiFPNDAA(model_config).to(device)
    
    # Load trained weights
    if os.path.exists(weights_path):
        logging.info(f"Loading model weights from {weights_path}")
        model.load_state_dict(torch.load(weights_path, map_location=device))
    else:
        logging.error(f"Error: Model weights not found at {weights_path}. Please train the model first.")
        exit()

    # --- Prepare Test DataLoader ---
    test_img_dir = os.path.join(data_config['path'], data_config['test'])
    test_mask_dir = test_img_dir.replace('images', 'masks') 

    test_transform = get_val_transforms(img_size=model_config['img_size']) 
    test_dataset = SemanticFoodSegDataset(
        test_img_dir, test_mask_dir, 
        transform=test_transform,
        num_classes=model_config['num_classes']
    )
    test_loader = DataLoader(
        test_dataset, 
        batch_size=16, # Increased for 2x96GB GPUs
        shuffle=False, 
        num_workers=4, # Adjust based on your system
        pin_memory=True, 
        collate_fn=collate_fn
    )

    # --- Run Evaluation ---
    logging.info("\n--- Running Evaluation on Test Set ---")
    miou, macc, aacc = evaluate(model, test_loader, device, model_config['num_classes'])

    logging.info(f"\n--- Evaluation Results ---")
    logging.info(f"Test mIoU: {miou.item():.4f}")
    logging.info(f"Test mAcc: {macc.item():.4f}")
    logging.info(f"Test aAcc: {aacc.item():.4f}")
