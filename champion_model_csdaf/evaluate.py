import torch
import argparse
import torch.distributed as dist
from tqdm import tqdm
import torchmetrics
import os 
import yaml 
import logging 

# Correctly import the new model
from .model import ChampionModelCSDAF 
from .dataset import SemanticFoodSegDataset, get_val_transforms, collate_fn 
from torch.utils.data import DataLoader 
import torch.nn.functional as F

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
        
        # The new model returns 3 values, but the second is None (no boundary head)
        seg_logits, _, aux_logits = model(images)
        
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
    parser = argparse.ArgumentParser(description="Evaluate ChampionModelCSDAF and its ablations.")
    parser.add_argument("--weights-path", default=None)
    parser.add_argument("--ablation-mode", choices=["full", "no_csdaf", "spatial_only", "channel_only"], default="full")
    parser.add_argument("--split", choices=["val", "test"], default="test")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--img-size", type=int, default=512)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--backbone-name", default="swin_large_patch4_window7_224")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

    with open('data.yaml', 'r') as f:
        data_config = yaml.safe_load(f)

    model_config = {
        'num_classes': 104,
        'img_size': args.img_size,
        'ablation_mode': args.ablation_mode,
        'backbone': {'backbone_name': args.backbone_name, 'pretrained': False},
        'sota': {'aspp_out_channels': 256, 'ppm_out_channels': 512, 'fusion_out_channels': 512},
        'fpn_out_channels': 256,
    }

    if args.weights_path:
        weights_path = args.weights_path
    elif args.ablation_mode == "full":
        weights_path = 'champion_csdaf_best.pth'
    else:
        weights_path = f'champion_csdaf_{args.ablation_mode}.pth'

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logging.info(f"Using device: {device}")

    # Correctly instantiate the new model
    model = ChampionModelCSDAF(model_config).to(device)
    
    if os.path.exists(weights_path):
        logging.info(f"Loading model weights from {weights_path}")
        model.load_state_dict(torch.load(weights_path, map_location=device))
    else:
        logging.error(f"Error: Model weights not found at {weights_path}.")
        exit()

    split_img_dir = os.path.join(data_config['path'], data_config[args.split])
    split_mask_dir = split_img_dir.replace('images', 'masks') 

    split_transform = get_val_transforms(img_size=model_config['img_size'])
    split_dataset = SemanticFoodSegDataset(
        split_img_dir, split_mask_dir, 
        transform=split_transform,
        num_classes=model_config['num_classes']
    )
    split_loader = DataLoader(
        split_dataset, 
        batch_size=args.batch_size,
        shuffle=False, 
        num_workers=args.num_workers,
        pin_memory=True, 
        collate_fn=collate_fn
    )

    logging.info(f"\n--- Running Evaluation on {args.split.upper()} Set ---")
    miou, macc, aacc = evaluate(model, split_loader, device, model_config['num_classes'])

    logging.info(f"\n--- Final Evaluation Results ---")
    logging.info(f"{args.split.upper()} mIoU: {miou.item():.4f}")
    logging.info(f"{args.split.upper()} mAcc: {macc.item():.4f}")
    logging.info(f"{args.split.upper()} aAcc: {aacc.item():.4f}")
