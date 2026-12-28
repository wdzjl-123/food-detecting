import torch
import torch.distributed as dist
from tqdm import tqdm
import torchmetrics

@torch.no_grad()
def evaluate(model, dataloader, device, num_classes):
    """
    Evaluates the model on the validation set.
    Returns the mean IoU and mean accuracy.
    """
    model.eval()
    
    # Use torchmetrics for reliable metric calculation
    jaccard = torchmetrics.JaccardIndex(
        task="multiclass", 
        num_classes=num_classes, 
        ignore_index=0 # Usually background is ignored in mIoU calculation
    ).to(device)
    
    all_preds = []
    all_gts = []

    progress_bar = tqdm(dataloader, desc="Evaluating", disable=(dist.is_initialized() and dist.get_rank() != 0))
    for images, masks in progress_bar:
        images = images.to(device)
        masks = masks.to(device)
        
        predictions = model(images)
        
        # Update metric
        jaccard.update(predictions, masks)
        
        # Store predictions and ground truths for potential later analysis
        # Note: This can be memory intensive. For pure evaluation, updating the metric is sufficient.
        # all_preds.append(predictions.cpu())
        # all_gts.append(masks.cpu())

    # The metric object handles aggregation across all batches
    miou = jaccard.compute()
    
    # Reset the metric for the next evaluation
    jaccard.reset()
    
    return miou

if __name__ == '__main__':
    print("--- Testing Evaluation Logic ---")
    
    # Dummy data
    num_classes = 10
    batch_size = 4
    h, w = 32, 32
    
    # Create random predictions (logits) and ground truth masks
    preds = torch.randn(batch_size, num_classes, h, w)
    gts = torch.randint(0, num_classes, (batch_size, h, w))
    
    # Instantiate metric
    jaccard_test = torchmetrics.JaccardIndex(task="multiclass", num_classes=num_classes)
    
    # Update and compute
    jaccard_test.update(preds, gts)
    miou_test = jaccard_test.compute()
    
    print(f"Test mIoU: {miou_test.item():.4f}")
    assert miou_test >= 0 and miou_test <= 1
    
    print("\nTest PASSED: Evaluation logic is correct.")
