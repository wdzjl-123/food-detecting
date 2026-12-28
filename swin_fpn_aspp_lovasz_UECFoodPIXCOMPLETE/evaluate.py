import torch
import os
import yaml
import logging
from tqdm import tqdm
import torchmetrics
from PIL import Image
import numpy as np
import cv2
import torch.nn.functional as F

from .model import SwinBiFPNASPP
from .dataset import SemanticFoodSegDataset, get_val_transforms, collate_fn
from torch.utils.data import DataLoader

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
    
    progress_bar = tqdm(dataloader, desc="Evaluating with 4-view TTA", disable=False)
    for images, masks, _ in progress_bar:
        images = images.to(device)
        masks = masks.to(device)
        b, h, w = masks.shape
        
        views = {
            'original': images,
            'hflip': torch.flip(images, dims=[3]),
            'vflip': torch.flip(images, dims=[2]),
            'hvflip': torch.flip(images, dims=[2, 3])
        }
        
        final_probas = torch.zeros((b, num_classes, h, w)).to(device)

        for view_name, view_img in views.items():
            seg_logits, _, _ = model(view_img)
            seg_logits_resized = F.interpolate(seg_logits, size=(h, w), mode='bilinear', align_corners=False)
            
            if 'hflip' in view_name:
                seg_logits_resized = torch.flip(seg_logits_resized, dims=[3])
            if 'vflip' in view_name:
                seg_logits_resized = torch.flip(seg_logits_resized, dims=[2])
            
            final_probas += F.softmax(seg_logits_resized, dim=1)

        final_probas /= 4.0
        
        jaccard.update(final_probas, masks)
        accuracy_macro.update(final_probas, masks)
        accuracy_micro.update(final_probas, masks)

    miou = jaccard.compute()
    macc = accuracy_macro.compute()
    aacc = accuracy_micro.compute()
    
    jaccard.reset()
    accuracy_macro.reset()
    accuracy_micro.reset()
    
    return miou, macc, aacc

if __name__ == '__main__':
    logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

    model_config = {
        'num_classes': 103,
        'img_size': 512,
        'backbone': {'backbone_name': 'swin_large_patch4_window7_224', 'pretrained': False},
        'sota': {'aspp_out_channels': 256, 'ppm_out_channels': 512, 'fusion_out_channels': 512},
        'fpn_out_channels': 256,
    }

    weights_path = 'UECFoodPIXCOMPLETE_best.pth'
    dataset_root = '/home/ps/深度学习/ultralytics/datasets/UECFOODPIXCOMPLETE/data/UECFoodPIXCOMPLETE'

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logging.info(f"Using device: {device}")

    model = SwinBiFPNASPP(model_config).to(device)
    
    if not os.path.exists(weights_path):
        logging.error(f"FATAL: Model weights not found at {weights_path}. Please ensure the model has been trained and the file exists.")
        exit()
    logging.info(f"Loading model weights from {weights_path}")
    model.load_state_dict(torch.load(weights_path, map_location=device))
    
    test_img_dir = os.path.join(dataset_root, 'test', 'img')
    test_mask_dir = os.path.join(dataset_root, 'test', 'mask')

    if not os.path.exists(test_img_dir):
        logging.error(f"FATAL: Test image directory not found at {test_img_dir}")
        exit()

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

    logging.info(f"\n--- Running Evaluation on Test Set: {os.path.basename(dataset_root)} ---")
    miou, macc, aacc = evaluate(model, test_loader, device, model_config['num_classes'])

    logging.info(f"\n--- Final Evaluation Results --- ")
    logging.info(f"Test mIoU: {miou.item():.4f}")
    logging.info(f"Test mAcc: {macc.item():.4f}")
    logging.info(f"Test aAcc: {aacc.item():.4f}")