import os
import random

import albumentations as A
import cv2
import numpy as np
import torch
from albumentations.pytorch import ToTensorV2
from scipy.ndimage import distance_transform_edt
from torch.utils.data import Dataset


# --- Albumentations Transforms ---
def get_train_transforms(img_size):
    # Defines the augmentation pipeline for the training set.
    return A.Compose(
        [
            A.LongestMaxSize(max_size=img_size, p=1.0),
            A.PadIfNeeded(
                min_height=img_size, min_width=img_size, border_mode=cv2.BORDER_CONSTANT, value=0, mask_value=0, p=1.0
            ),
            A.HorizontalFlip(p=0.5),
            A.VerticalFlip(p=0.5),
            A.RandomRotate90(p=0.5),
            A.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1, p=0.8),
            A.GaussNoise(p=0.2),
            A.GaussianBlur(p=0.3),
            A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ToTensorV2(),
        ]
    )


def get_val_transforms(img_size):
    # Defines the augmentation pipeline for the validation set.
    return A.Compose(
        [
            A.Resize(height=img_size, width=img_size, p=1.0),
            A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ToTensorV2(),
        ]
    )


# --- Boundary Weight Map Generation ---
def create_boundary_weight_map(mask, w0=10, sigma=5):
    boundaries = np.zeros_like(mask, dtype=np.bool_)
    for class_idx in np.unique(mask):
        if class_idx == 0:
            continue
        class_mask = mask == class_idx
        eroded = cv2.erode(class_mask.astype(np.uint8), np.ones((3, 3), np.uint8), iterations=1)
        boundary = class_mask & ~eroded.astype(np.bool_)
        boundaries |= boundary
    if not np.any(boundaries):
        return np.ones_like(mask, dtype=np.float32)
    distances = distance_transform_edt(~boundaries)
    weights = w0 * np.exp(-(distances**2) / (2 * sigma**2)) + 1
    return weights.astype(np.float32)


class SemanticFoodSegDataset(Dataset):
    def __init__(self, img_dir, mask_dir, transform=None, num_classes=104):
        self.img_dir = img_dir
        self.mask_dir = mask_dir
        self.transform = transform
        self.num_classes = num_classes
        self.image_files = sorted([f for f in os.listdir(img_dir) if f.endswith((".jpg", ".png"))])

    def __len__(self):
        return len(self.image_files)

    def __getitem__(self, idx):
        img_name = self.image_files[idx]
        img_path = os.path.join(self.img_dir, img_name)
        mask_path = os.path.join(self.mask_dir, img_name.replace(".jpg", ".png"))

        image = cv2.imread(img_path)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        mask = cv2.imread(mask_path, cv2.IMREAD_UNCHANGED)
        mask = mask.astype(np.int64)

        if self.transform:
            augmented = self.transform(image=image, mask=mask)
            image = augmented["image"]
            mask = augmented["mask"]

        mask_numpy = mask.numpy() if isinstance(mask, torch.Tensor) else mask

        boundary = cv2.Canny(mask_numpy.astype(np.uint8), 0, 1) > 0
        boundary = torch.from_numpy(boundary.astype(np.float32))

        weight_map = create_boundary_weight_map(mask_numpy)
        weight_map = torch.from_numpy(weight_map)

        return image, mask, boundary, weight_map, img_name


# --- Collate Functions ---
def collate_fn(batch):
    images, masks, boundaries, weight_maps, img_names = zip(*batch)
    images = torch.stack(images, 0)
    masks = torch.stack(masks, 0)
    boundaries = torch.stack(boundaries, 0)
    weight_maps = torch.stack(weight_maps, 0)
    return images, masks, boundaries, weight_maps, img_names


def collate_fn_cutmix(batch):
    images, masks, boundaries, weight_maps, img_names = collate_fn(batch)
    if random.random() > 0.5:
        images, masks, boundaries, weight_maps = cutmix_data(images, masks, boundaries, weight_maps, alpha=1.0)
    return images, masks, boundaries, weight_maps, img_names


def cutmix_data(images, masks, boundaries, weight_maps, alpha=1.0):
    batch_size = images.size(0)
    indices = torch.randperm(batch_size)

    shuffled_images = images[indices]
    shuffled_masks = masks[indices]
    shuffled_boundaries = boundaries[indices]
    shuffled_weight_maps = weight_maps[indices]

    lam = np.random.beta(alpha, alpha)

    H, W = images.size(2), images.size(3)
    cx = np.random.randint(W)
    cy = np.random.randint(H)

    cut_w = int(W * np.sqrt(1.0 - lam))
    cut_h = int(H * np.sqrt(1.0 - lam))

    x1 = np.clip(cx - cut_w // 2, 0, W)
    y1 = np.clip(cy - cut_h // 2, 0, H)
    x2 = np.clip(cx + cut_w // 2, 0, W)
    y2 = np.clip(cy + cut_h // 2, 0, H)

    mixed_images = images.clone()
    mixed_masks = masks.clone()
    mixed_boundaries = boundaries.clone()
    mixed_weight_maps = weight_maps.clone()

    mixed_images[:, :, y1:y2, x1:x2] = shuffled_images[:, :, y1:y2, x1:x2]
    mixed_masks[:, y1:y2, x1:x2] = shuffled_masks[:, y1:y2, x1:x2]
    mixed_boundaries[:, y1:y2, x1:x2] = shuffled_boundaries[:, y1:y2, x1:x2]
    mixed_weight_maps[:, y1:y2, x1:x2] = shuffled_weight_maps[:, y1:y2, x1:x2]

    return mixed_images, mixed_masks, mixed_boundaries, mixed_weight_maps
