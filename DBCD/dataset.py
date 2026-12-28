import os

import cv2
import numpy as np
import torch
import torchvision.transforms.functional as TF
from PIL import Image
from sklearn.model_selection import KFold
from torch.utils.data import DataLoader, Dataset, SubsetRandomSampler
from torchvision import transforms  # Added this line

# ====================================================================
# 1. Dataset Class for FoodSeg103
# ====================================================================


class FoodSeg103Dataset(Dataset):
    """FoodSeg103 dataset. Reads an image, its corresponding mask, and generates a boundary/edge map on the fly. The
    edge is created by finding contours of the mask and dilating them.
    """

    def __init__(self, image_dir, mask_dir, transform=None, edge_width=3):
        self.image_dir = image_dir
        self.mask_dir = mask_dir
        self.transform = transform
        self.edge_width = edge_width
        self.images = sorted([f for f in os.listdir(image_dir) if f.endswith(".jpg")])
        print(f"Found {len(self.images)} images in {image_dir}")

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        img_name = self.images[idx]
        img_path = os.path.join(self.image_dir, img_name)
        mask_path = os.path.join(self.mask_dir, img_name.replace(".jpg", ".png"))

        try:
            image = Image.open(img_path).convert("RGB")
            mask = Image.open(mask_path)
        except FileNotFoundError as e:
            print(f"Error loading data for index {idx}, name {img_name}: {e}")
            # Return a dummy sample or raise an error
            return (
                torch.randn(3, 512, 512),
                torch.zeros(512, 512, dtype=torch.long),
                torch.zeros(512, 512, dtype=torch.float),
            )

        mask_np = np.array(mask, dtype=np.uint8)

        # Generate edge map using Canny edge detection on the mask
        # Canny is often more robust than finding contours.
        edge = cv2.Canny(mask_np, 0, 1)  # Thresholds are min and max, 0 and 1 will find all edges.

        # Dilate the edge to make it thicker, which helps during training
        kernel = np.ones((self.edge_width, self.edge_width), np.uint8)
        edge = cv2.dilate(edge, kernel, iterations=1)
        edge = (edge > 0).astype(np.uint8)

        sample = {"image": image, "mask": mask, "edge": Image.fromarray(edge)}

        if self.transform:
            sample = self.transform(sample)

        return sample["image"], sample["mask"], sample["edge"]


# ====================================================================
# 2. Data Augmentation
# ====================================================================


class RandomAugment:
    """A transform class that applies a series of random augmentations. Handles image, mask, and edge map simultaneously
    to ensure consistency.
    """

    def __init__(self, size=(512, 512), h_flip_prob=0.5, v_flip_prob=0.5, scale_range=(0.8, 1.2)):
        self.size = size
        self.h_flip_prob = h_flip_prob
        self.v_flip_prob = v_flip_prob
        self.scale_range = scale_range

    def __call__(self, sample):
        image, mask, edge = sample["image"], sample["mask"], sample["edge"]

        # Random horizontal flip
        if np.random.rand() < self.h_flip_prob:
            image = TF.hflip(image)
            mask = TF.hflip(mask)
            edge = TF.hflip(edge)

        # Random vertical flip
        if np.random.rand() < self.v_flip_prob:
            image = TF.vflip(image)
            mask = TF.vflip(mask)
            edge = TF.vflip(edge)

        # Random scaling
        scale = np.random.uniform(self.scale_range[0], self.scale_range[1])
        new_size = (int(self.size[0] * scale), int(self.size[1] * scale))

        image = TF.resize(image, new_size, interpolation=TF.InterpolationMode.BILINEAR)
        mask = TF.resize(mask, new_size, interpolation=TF.InterpolationMode.NEAREST)
        edge = TF.resize(edge, new_size, interpolation=TF.InterpolationMode.NEAREST)

        # Pad to original size if needed
        image = TF.pad(image, [0, 0, self.size[1] - new_size[1], self.size[0] - new_size[0]], fill=0)
        mask = TF.pad(mask, [0, 0, self.size[1] - new_size[1], self.size[0] - new_size[0]], fill=0)
        edge = TF.pad(edge, [0, 0, self.size[1] - new_size[1], self.size[0] - new_size[0]], fill=0)

        # Final crop to target size
        i, j, h, w = transforms.RandomCrop.get_params(image, output_size=self.size)
        image = TF.crop(image, i, j, h, w)
        mask = TF.crop(mask, i, j, h, w)
        edge = TF.crop(edge, i, j, h, w)

        # Convert to tensor and normalize
        image = TF.to_tensor(image)
        image = TF.normalize(image, mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])

        mask = torch.from_numpy(np.array(mask, dtype=np.int64))
        edge = torch.from_numpy(np.array(edge, dtype=np.float32))  # Already 0 or 1

        sample["image"], sample["mask"], sample["edge"] = image, mask, edge
        return sample


# ====================================================================
# 3. DataLoaders with Cross-validation
# ====================================================================


def get_train_val_loaders(dataset, batch_size=4, num_workers=4, k_folds=5, fold_idx=0):
    """Creates train and validation data loaders using K-Fold cross-validation."""
    if fold_idx >= k_folds:
        raise ValueError(f"Fold index {fold_idx} must be less than k_folds {k_folds}")

    kf = KFold(n_splits=k_folds, shuffle=True, random_state=42)
    splits = list(kf.split(range(len(dataset))))
    train_idx, val_idx = splits[fold_idx]

    train_sampler = SubsetRandomSampler(train_idx)
    val_sampler = SubsetRandomSampler(val_idx)

    train_loader = DataLoader(
        dataset, batch_size=batch_size, sampler=train_sampler, num_workers=num_workers, pin_memory=True
    )
    val_loader = DataLoader(dataset, batch_size=1, sampler=val_sampler, num_workers=num_workers, pin_memory=True)

    print(f"Using K-Fold cross-validation: Fold {fold_idx + 1}/{k_folds}")
    print(f"  - Training samples: {len(train_idx)}")
    print(f"  - Validation samples: {len(val_idx)}")

    return train_loader, val_loader
