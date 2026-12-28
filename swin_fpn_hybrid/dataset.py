import os

import albumentations as A
import cv2
import numpy as np
import torch
import torch.distributed as dist
from albumentations.pytorch import ToTensorV2
from PIL import Image
from torch.utils.data import Dataset


class SemanticFoodSegDataset(Dataset):
    """A Dataset class for the FoodSeg103 dataset, adapted for SEMANTIC segmentation. This version returns a single
    multi-class mask instead of individual instance masks.
    """

    def __init__(self, image_dir, mask_dir, transform=None, num_classes=104):
        self.image_dir = image_dir
        self.mask_dir = mask_dir
        self.transform = transform
        self.ids = sorted([os.path.splitext(file)[0] for file in os.listdir(image_dir)])
        self.num_classes = num_classes
        if not dist.is_initialized() or dist.get_rank() == 0:
            print(f"Found {len(self.ids)} images in {image_dir}")

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, i):
        idx = self.ids[i]
        img_path = os.path.join(self.image_dir, idx + ".jpg")
        mask_path = os.path.join(self.mask_dir, idx + ".png")

        image = np.array(Image.open(img_path).convert("RGB"))
        # The mask is loaded as a single channel, multi-class mask.
        mask = np.array(Image.open(mask_path).convert("L"))

        # --- FIX: Ensure image and mask have the same dimensions before augmentation ---
        if image.shape[:2] != mask.shape[:2]:
            mask = cv2.resize(mask, (image.shape[1], image.shape[0]), interpolation=cv2.INTER_NEAREST)
        # -----------------------------------------------------------------------------

        # Ensure mask values are within the expected range [0, num_classes-1]
        mask[mask >= self.num_classes] = 0  # Treat invalid classes as background

        if self.transform:
            augmented = self.transform(image=image, mask=mask)
            image = augmented["image"]
            mask = augmented["mask"]

        # The mask should be of type LongTensor for CrossEntropyLoss
        return image, mask.long()


def get_train_transforms(img_size=512):
    return A.Compose(
        [
            A.Resize(img_size, img_size, interpolation=cv2.INTER_NEAREST),
            A.HorizontalFlip(p=0.5),
            A.VerticalFlip(p=0.5),
            A.RandomRotate90(p=0.5),
            A.ColorJitter(p=0.5),
            A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ToTensorV2(),
        ]
    )


def get_val_transforms(img_size=512):
    return A.Compose(
        [
            A.Resize(img_size, img_size, interpolation=cv2.INTER_NEAREST),
            A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ToTensorV2(),
        ]
    )


def collate_fn(batch):
    """Simple collate function for semantic segmentation."""
    images, masks = zip(*batch)
    return torch.stack(images, 0), torch.stack(masks, 0)


if __name__ == "__main__":
    print("--- Testing SemanticFoodSegDataset ---")
    DATASET_PATH = "/home/ps/深度学习/ultralytics/datasets/FoodSeg103_prepared"
    IMG_SIZE = 256
    BATCH_SIZE = 4
    NUM_CLASSES = 104

    try:
        dataset = SemanticFoodSegDataset(
            image_dir=os.path.join(DATASET_PATH, "train", "images"),
            mask_dir=os.path.join(DATASET_PATH, "train", "masks"),
            transform=get_train_transforms(IMG_SIZE),
            num_classes=NUM_CLASSES,
        )

        loader = torch.utils.data.DataLoader(dataset, batch_size=BATCH_SIZE, collate_fn=collate_fn)

        images, masks = next(iter(loader))

        print(f"Images batch shape: {images.shape}")
        print(f"Masks batch shape: {masks.shape}")

        assert images.shape == (BATCH_SIZE, 3, IMG_SIZE, IMG_SIZE)
        assert masks.shape == (BATCH_SIZE, IMG_SIZE, IMG_SIZE)
        assert masks.dtype == torch.int64

        print(f"\nMask values range: {masks.min()} to {masks.max()}")
        assert masks.max() < NUM_CLASSES

        print("\nDataset and DataLoader test PASSED.")

    except Exception as e:
        import traceback

        print(f"\nTest FAILED: {e}")
        traceback.print_exc()
