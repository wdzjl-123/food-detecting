import torch
import torch.distributed as dist
from tqdm import tqdm
import torchmetrics
import os 
import yaml 
import logging 
from PIL import Image
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors

# Import model and dataset components
from .model import XHeadModel 
from .dataset import SemanticFoodSegDataset, get_val_transforms, collate_fn 
from torch.utils.data import DataLoader 
import torch.nn.functional as F

# --- Helper for Visualization ---
def colorize_mask(mask, num_classes, cmap_name='tab20'):
    """
    Converts a segmentation mask to a color image.
    Args:
        mask (np.ndarray): Segmentation mask (H, W) with class IDs.
        num_classes (int): Total number of classes.
        cmap_name (str): Colormap name from matplotlib.
    Returns:
        PIL.Image: Colorized mask.
    """
    if num_classes > 20: # tab20 has 20 distinct colors
        cmap = plt.get_cmap('tab20')
        # Extend colormap if more classes than tab20
        colors = [cmap(i % 20) for i in range(num_classes)]
    else:
        cmap = plt.get_cmap(cmap_name, num_classes)
        colors = [cmap(i) for i in range(num_classes)]
    
    # Convert to 0-255 RGB
    colors_rgb = (np.array(colors)[:, :3] * 255).astype(np.uint8)

    colored_mask = np.zeros((mask.shape[0], mask.shape[1], 3), dtype=np.uint8)
    for class_id in range(num_classes):
        colored_mask[mask == class_id] = colors_rgb[class_id]
    
    return Image.fromarray(colored_mask)

def save_heatmap(data, filename, cmap='viridis', vmin=None, vmax=None):
    """
    Saves a 2D numpy array as a colormapped heatmap image.
    """
    plt.imshow(data, cmap=cmap, vmin=vmin, vmax=vmax)
    plt.colorbar()
    plt.axis('off')
    plt.savefig(filename, bbox_inches='tight', pad_inches=0)
    plt.close()

@torch.no_grad()
def evaluate(model, dataloader, device, num_classes):
    """
    Evaluates the model on the validation/test set and collects visualization data.
    """
    model.eval() 
    
    jaccard = torchmetrics.JaccardIndex(
        task="multiclass", 
        num_classes=num_classes, 
        ignore_index=255 # Use 255 as ignore_index as per dataset.py
    ).to(device)
    accuracy_macro = torchmetrics.Accuracy(
        task="multiclass", 
        num_classes=num_classes, 
        ignore_index=255, 
        average='macro'
    ).to(device)
    accuracy_micro = torchmetrics.Accuracy(
        task="multiclass", 
        num_classes=num_classes, 
        ignore_index=255, 
        average='micro'
    ).to(device)
    
    visualization_data = []

    progress_bar = tqdm(dataloader, desc="Evaluating", disable=False) 
    for images, masks, boundaries, img_paths in progress_bar:
        images = images.to(device)
        masks = masks.to(device)
        
        # Single forward pass for evaluation and visualization data collection
        seg_logits, boundary_logits, aux_logits, explain = model(images)
        
        # For metrics, use seg_logits directly (no TTA for simplicity in this version)
        jaccard.update(seg_logits, masks)
        accuracy_macro.update(seg_logits, masks)
        accuracy_micro.update(seg_logits, masks)

        # Process outputs for visualization
        pred_masks = torch.argmax(seg_logits, dim=1).cpu().numpy() # (B, H, W)
        boundary_conf = torch.sigmoid(boundary_logits).cpu().numpy() # (B, 1, H, W)
        trigate_weights = explain["trigate_weights"].cpu().numpy() # (B, 3, H, W)

        for i in range(images.shape[0]):
            # Denormalize image for saving
            mean = np.array([0.485, 0.456, 0.406]).reshape(1, 3, 1, 1)
            std = np.array([0.229, 0.224, 0.225]).reshape(1, 3, 1, 1)
            original_image_np = (images[i].cpu().numpy() * std[0,:,:,:] + mean[0,:,:,:]).transpose(1, 2, 0) # CHW to HWC
            original_image_np = (original_image_np * 255).astype(np.uint8)
            original_image_pil = Image.fromarray(original_image_np)

            visualization_data.append({
                'image_path': img_paths[i],
                'original_image': original_image_pil,
                'gt_mask': masks[i].cpu().numpy(),
                'pred_mask': pred_masks[i],
                'boundary_conf': boundary_conf[i, 0],
                'trigate_weights': trigate_weights[i],
            })

    miou = jaccard.compute()
    macc = accuracy_macro.compute()
    aacc = accuracy_micro.compute()
    
    jaccard.reset()
    accuracy_macro.reset()
    accuracy_micro.reset()
    
    return miou, macc, aacc, visualization_data

if __name__ == '__main__':
    # --- Setup Logging ---
    logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

    # --- Configuration ---
    with open('data.yaml', 'r') as f:
        data_config = yaml.safe_load(f)

    model_config = {
        'num_classes': 104,
        'img_size': 512,
        'backbone': {
            'backbone_name': 'swin_tiny_patch4_window7_224', # Use tiny for quick test
            'pretrained': False, 
            'out_indices': (0, 1, 2, 3),
        },
        'fpn_out': 192,
        'ssp_out': 256,
        'tgc_out': 256,
        'fuse_out': 256,
        'head_mid': 256,
        'proto_k': 2,
        'sync_bn': False,
    }

    weights_path = 'x_head_best.pth' # Assuming this is where the trained X-Head model is saved

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logging.info(f"Using device: {device}")

    # --- Instantiate Model ---
    model = XHeadModel(num_classes=model_config['num_classes'],
                       backbone_name=model_config['backbone']['backbone_name'],
                       pretrained=model_config['backbone']['pretrained'],
                       fpn_out=model_config['fpn_out'],
                       ssp_out=model_config['ssp_out'],
                       tgc_out=model_config['tgc_out'],
                       fuse_out=model_config['fuse_out'],
                       head_mid=model_config['head_mid'],
                       proto_k=model_config['proto_k'],
                       sync_bn=model_config['sync_bn']
    ).to(device)
    
    # Load trained weights
    if os.path.exists(weights_path):
        logging.info(f"Loading model weights from {weights_path}")
        model.load_state_dict(torch.load(weights_path, map_location=device))
    else:
        logging.error(f"Error: Model weights not found at {weights_path}. Please train the model first.")
        # exit() # Do not exit, allow visualization of untrained model if desired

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
        batch_size=1, # Use batch_size=1 for easier visualization of individual samples
        shuffle=False, 
        num_workers=0, # Set to 0 for easier debugging of visualization
        pin_memory=True, 
        collate_fn=collate_fn
    )

    # --- Run Evaluation and Collect Visualization Data ---
    logging.info("\n--- Running Evaluation on Test Set and Collecting Visualization Data ---")
    miou, macc, aacc, visualization_data = evaluate(model, test_loader, device, model_config['num_classes'])

    logging.info(f"\n--- Evaluation Results ---")
    logging.info(f"Test mIoU: {miou.item():.4f}")
    logging.info(f"Test mAcc: {macc.item():.4f}")
    logging.info(f"Test aAcc: {aacc.item():.4f}")

    # --- Save Visualizations ---
    output_dir = "x_head_visualization_results"
    os.makedirs(output_dir, exist_ok=True)
    logging.info(f"\nSaving visualizations to {output_dir}/")

    for i, data in enumerate(visualization_data):
        img_name = os.path.basename(data['image_path']).replace('.jpg', '')
        
        # Original Image
        data['original_image'].save(os.path.join(output_dir, f'{img_name}_original.png'))

        # Ground Truth Mask
        gt_colored = colorize_mask(data['gt_mask'], model_config['num_classes'])
        gt_colored.save(os.path.join(output_dir, f'{img_name}_gt_mask.png'))

        # Predicted Mask
        pred_colored = colorize_mask(data['pred_mask'], model_config['num_classes'])
        pred_colored.save(os.path.join(output_dir, f'{img_name}_pred_mask.png'))

        # Boundary Confidence Map
        save_heatmap(data['boundary_conf'], os.path.join(output_dir, f'{img_name}_boundary_conf.png'), cmap='gray', vmin=0, vmax=1)

        # TriGate Weights (Low, Mid, Global)
        trigate_weights = data['trigate_weights'] # (3, H, W)
        # Normalize each channel for visualization if needed
        for j, source_name in enumerate(['low', 'mid', 'global']):
            save_heatmap(trigate_weights[j], os.path.join(output_dir, f'{img_name}_trigate_{source_name}_weight.png'), cmap='viridis', vmin=0, vmax=1)

        if i >= 9: # Save first 10 images for quick inspection
            break
    logging.info("Visualizations saved.")