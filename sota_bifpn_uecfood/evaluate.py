import torch
from tqdm import tqdm
import torchmetrics
import os 
import yaml 
import logging 

from .model import SwinTrueBiFPN
from .dataset import SemanticFoodSegDataset, get_val_transforms, collate_fn 
from torch.utils.data import DataLoader 
import torch.nn.functional as F

@torch.no_grad()
def evaluate(model, dataloader, device, num_classes):
    model.eval()
    
    jaccard = torchmetrics.JaccardIndex(
        task="multiclass", 
        num_classes=num_classes, 
        ignore_index=0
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
    for images, masks, _ in progress_bar:
        images = images.to(device)
        masks = masks.to(device)
        
        seg_logits, _, _ = model(images)
        
        jaccard.update(seg_logits, masks)
        accuracy_macro.update(seg_logits, masks)
        accuracy_micro.update(seg_logits, masks)

    miou = jaccard.compute()
    macc = accuracy_macro.compute()
    aacc = accuracy_micro.compute()
    
    jaccard.reset()
    accuracy_macro.reset()
    accuracy_micro.reset()
    
    return miou, macc, aacc

if __name__ == '__main__':
    logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

    config = {
        'num_classes': 103,
        'bifpn_repeats': 4,
        'img_size': 512,
        'backbone': {
            'backbone_name': 'swin_large_patch4_window7_224',
            'pretrained': False,
            'out_indices': (0, 1, 2, 3),
        },
    }

    weights_path = 'sota_bifpn_uecfood_best.pth'
    dataset_root = '/home/ps/深度学习/ultralytics/datasets/UECFOODPIXCOMPLETE/data/UECFoodPIXCOMPLETE'

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logging.info(f"Using device: {device}")

    model = SwinTrueBiFPN(config).to(device)
    
    if os.path.exists(weights_path):
        logging.info(f"Loading model weights from {weights_path}")
        model.load_state_dict(torch.load(weights_path, map_location=device))
    else:
        logging.error(f"Error: Model weights not found at {weights_path}.")
        exit()

    test_img_dir = os.path.join(dataset_root, 'test', 'img')
    test_mask_dir = os.path.join(dataset_root, 'test', 'mask')

    test_transform = get_val_transforms(img_size=config['img_size'])
    test_dataset = SemanticFoodSegDataset(
        test_img_dir, test_mask_dir, 
        transform=test_transform,
        num_classes=config['num_classes']
    )
    test_loader = DataLoader(
        test_dataset, 
        batch_size=16,
        shuffle=False, 
        num_workers=4,
        pin_memory=True, 
        collate_fn=collate_fn
    )

    logging.info(f"\n--- Running Evaluation on Test Set: {os.path.basename(dataset_root)} ---")
    miou, macc, aacc = evaluate(model, test_loader, device, config['num_classes'])

    logging.info(f"\n--- Final Evaluation Results (BiFPN on UECFood) ---")
    logging.info(f"Test mIoU: {miou.item():.4f}")
    logging.info(f"Test mAcc: {macc.item():.4f}")
    logging.info(f"Test aAcc: {aacc.item():.4f}")
