import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm import tqdm
import torchmetrics
import os 
import yaml 
import logging 
import numpy as np
from PIL import Image

# Import model and dataset components
from .model import SwinFPNASPPPPM_SemanticFusion # Updated model name
from .dataset import SemanticFoodSegDataset, get_val_transforms, collate_fn 
from torch.utils.data import DataLoader 

# Helper function for DDP metric reduction
def reduce_tensor(tensor):
    rt = tensor.clone()
    if torch.distributed.is_initialized():
        torch.distributed.all_reduce(rt, op=torch.distributed.ReduceOp.SUM)
        rt /= torch.distributed.get_world_size()
    return rt

@torch.no_grad()
def evaluate(model, dataloader, device, num_classes, output_dir=None):
    """
    Evaluates the model on the validation/test set.
    Returns the mean IoU, mean Accuracy, and overall Accuracy.
    Optionally saves prediction masks to output_dir.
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
    
    if output_dir and not os.path.exists(output_dir):
        os.makedirs(output_dir)

    progress_bar = tqdm(dataloader, desc="Evaluating", disable=False) 
    for i, (images, masks, boundaries, original_filenames) in enumerate(progress_bar): 
        images = images.to(device)
        masks = masks.to(device)
        
        # Model forward pass
        seg_logits, _, _ = model(images) # Assuming model returns seg_logits, boundary_logits, aux_logits
        
        # Update metrics
        jaccard.update(seg_logits, masks)
        accuracy_macro.update(seg_logits, masks)
        accuracy_micro.update(seg_logits, masks)

        # --- Save Predictions (if output_dir is provided) ---
        if output_dir:
            predicted_masks = torch.argmax(seg_logits, dim=1).cpu().numpy() # Get predicted class IDs
            for j, pred_mask in enumerate(predicted_masks):
                # Convert to PIL Image (assuming single channel mask)
                # You might need to map class IDs to colors if you want colored masks
                mask_img = Image.fromarray(pred_mask.astype(np.uint8))
                # Construct filename (e.g., original_image_name_pred.png)
                base_name = os.path.splitext(original_filenames[j])[0]
                save_filename = os.path.join(output_dir, f"{base_name}_pred.png")
                mask_img.save(save_filename)

    miou = reduce_tensor(jaccard.compute()).item()
    macc = reduce_tensor(accuracy_macro.compute()).item()
    aacc = reduce_tensor(accuracy_micro.compute()).item()
    
    jaccard.reset()
    accuracy_macro.reset()
    accuracy_micro.reset()
    
    return miou, macc, aacc

if __name__ == '__main__':
    # --- Setup Logging ---
    logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

    # --- Configuration ---
    with open('data.yaml', 'r') as f:
        data_config = yaml.safe_load(f)

    # Model config should match training config
    model_config = {
        'num_classes': 104,
        'img_size': 512,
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

    weights_path = './finetune_best.pth' # Updated path to match train_finetune.py output
    output_prediction_dir = './prediction_results_semantic_fusion' # New output directory

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logging.info(f"Using device: {device}")

    # --- Instantiate Model ---
    model = SwinFPNASPPPPM_SemanticFusion(model_config).to(device) # Corrected model instantiation
    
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
        batch_size=16, # Batch size for evaluation
        shuffle=False, 
        num_workers=0, # Set to 0 for stability
        pin_memory=True, 
        collate_fn=collate_fn
    )

    # --- Run Evaluation and Save Predictions ---
    logging.info("\n--- Running Evaluation and Saving Predictions on Test Set ---")
    miou, macc, aacc = evaluate(model, test_loader, device, model_config['num_classes'], output_dir=output_prediction_dir)

    logging.info(f"\n--- Evaluation Results ---")
    logging.info(f"Test mIoU: {miou:.4f}")
    logging.info(f"Test mAcc: {macc:.4f}")
    logging.info(f"Test aAcc: {aacc:.4f}")