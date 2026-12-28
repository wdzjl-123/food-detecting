import os

import albumentations as A
import cv2
import numpy as np
import torch
import torch.distributed as dist
from albumentations.pytorch import ToTensorV2
from PIL import Image
from torch.utils.data import Dataset


def generate_boundary(mask, kernel_size=(3, 3)):
    """Generates a boundary mask from a semantic segmentation mask. The boundary is the region between the dilated mask
    and the original mask.
    """
    # Treat all non-background classes as a single object to find the outer boundary
    binary_mask = (mask > 0).astype(np.uint8)

    kernel = np.ones(kernel_size, np.uint8)
    dilated_mask = cv2.dilate(binary_mask, kernel, iterations=1)

    boundary = dilated_mask - binary_mask
    return boundary.astype(np.float32)


class SemanticFoodSegDataset(Dataset):
    """A Dataset class for the FoodSeg103 dataset, adapted for SEMANTIC segmentation. This version returns a single
    multi-class mask, and also a generated boundary mask.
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
        mask = np.array(Image.open(mask_path).convert("L"))

        if image.shape[:2] != mask.shape[:2]:
            mask = cv2.resize(mask, (image.shape[1], image.shape[0]), interpolation=cv2.INTER_NEAREST)

        mask[mask >= self.num_classes] = 0

        # Generate boundary from the semantic mask
        boundary = generate_boundary(mask)

        if self.transform:
            # Apply augmentations to image, mask, and boundary together
            augmented = self.transform(image=image, masks=[mask, boundary])
            image = augmented["image"]
            mask = augmented["masks"][0]
            boundary = augmented["masks"][1]

        # Return image, segmentation mask (long), boundary mask (float), and original filename
        return image, mask.long(), boundary, idx


def get_train_transforms(img_size=640):
    return A.Compose(
        [
            A.Resize(img_size, img_size, interpolation=cv2.INTER_NEAREST),
            A.HorizontalFlip(p=0.5),
            A.VerticalFlip(p=0.5),
            A.RandomRotate90(p=0.5),
            # Using strong geometric augmentations
            A.ElasticTransform(p=0.3, alpha=120, sigma=120 * 0.05, border_mode=cv2.BORDER_CONSTANT),
            A.GridDistortion(p=0.3, border_mode=cv2.BORDER_CONSTANT),
            A.Affine(
                scale=(0.8, 1.2),
                translate_percent=(0.0625, 0.0625),
                rotate=(-15, 15),
                p=0.5,
                border_mode=cv2.BORDER_CONSTANT,
            ),
            # Using strong occlusion simulation
            A.CoarseDropout(
                max_holes=8,
                max_height=img_size // 10,
                max_width=img_size // 10,
                min_holes=1,
                min_height=img_size // 20,
                min_width=img_size // 20,
                p=0.3,
            ),
            # Color augmentations
            A.RandomGamma(p=0.5),
            A.ColorJitter(p=0.5),
            A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ToTensorV2(),
        ]
    )


def get_val_transforms(img_size=640):
    return A.Compose(
        [
            A.Resize(img_size, img_size, interpolation=cv2.INTER_NEAREST),
            A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ToTensorV2(),
        ]
    )


def collate_fn(batch):
    """Collate function that handles image, mask, boundary, and original_filename."""
    images, masks, boundaries, original_filenames = zip(*batch)
    return torch.stack(images, 0), torch.stack(masks, 0), torch.stack(boundaries, 0), list(original_filenames)


if __name__ == "__main__":
    print("--- Testing SemanticFoodSegDataset with Boundary Generation ---")
    # Mock dist for local testing
    if not dist.is_initialized():
        dist.init_process_group(backend="gloo", init_method="file:///tmp/somefile", rank=0, world_size=1)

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

        images, masks, boundaries, original_filenames = next(iter(loader))

        print(f"Images batch shape: {images.shape}")
        print(f"Masks batch shape: {masks.shape}")
        print(f"Boundaries batch shape: {boundaries.shape}")
        print(f"Original filenames: {original_filenames}")

        assert images.shape == (BATCH_SIZE, 3, IMG_SIZE, IMG_SIZE)
        assert masks.shape == (BATCH_SIZE, IMG_SIZE, IMG_SIZE)
        assert boundaries.shape == (BATCH_SIZE, IMG_SIZE, IMG_SIZE)
        assert masks.dtype == torch.int64
        assert boundaries.dtype == torch.float32

        print(f"\nMask values range: {masks.min()} to {masks.max()}")
        assert masks.max() < NUM_CLASSES

        print(f"\nBoundary values: {torch.unique(boundaries)}")
        assert boundaries.min() >= 0.0 and boundaries.max() <= 1.0

        print("\nDataset and DataLoader test PASSED.")

    except Exception as e:
        import traceback

        print(f"\nTest FAILED: {e}")
        traceback.print_exc()
