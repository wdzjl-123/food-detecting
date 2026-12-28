import torch
import torch.distributed as dist
from tqdm import tqdm
import torchmetrics
import os 
import yaml 
import logging 

# Import model and dataset components
from .model import GourmetNetV2 
from .dataset import SemanticFoodSegDataset, get_val_transforms, collate_fn 
from torch.utils.data import DataLoader 

@torch.no_grad()
def evaluate(model, dataloader, device, num_classes):
    """
    Evaluates the model on the validation/test set.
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
    
    progress_bar = tqdm(dataloader, desc="Evaluating", disable=False) 
    for images, masks in progress_bar:
        images = images.to(device)
        masks = masks.to(device)
        
        predictions = model(images)
        
        jaccard.update(predictions, masks)
        accuracy_macro.update(predictions, masks)
        accuracy_micro.update(predictions, masks)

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
        'num_classes': 104, 
        'img_size': 448, 
        'backbone': {
            'backbone_name': 'swin_base_patch4_window7_224',
            'pretrained': False, 
            'out_indices': (0, 1, 2, 3),
        },
        'ppm': {
            'out_channels': 512,
        },
        'fpn_out_channels': 256,
    }

    # Path to the trained model weights
    weights_path = 'gourmetnet_v2_best.pth' 

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logging.info(f"Using device: {device}")

    # --- Instantiate Model ---
    model = GourmetNetV2(model_config).to(device)
    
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
        batch_size=16, 
        shuffle=False, 
        num_workers=4, 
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
