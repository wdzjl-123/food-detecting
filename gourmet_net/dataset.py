import os

import albumentations as A
import cv2
import numpy as np
import torch
import torch.distributed as dist
from albumentations.pytorch import ToTensorV2
from PIL import Image
from torch.utils.data import DataLoader, Dataset


class FoodSegDataset(Dataset):
    """A Dataset class for the FoodSeg103 dataset, designed for multi-class segmentation. This version extracts
    individual binary masks, bounding boxes, and class labels for each instance.
    """

    def __init__(self, image_dir, mask_dir, transform=None):
        self.image_dir = image_dir
        self.mask_dir = mask_dir
        self.transform = transform
        self.ids = sorted([os.path.splitext(file)[0] for file in os.listdir(image_dir)])
        if not dist.is_initialized() or dist.get_rank() == 0:
            print(f"Found {len(self.ids)} images in {image_dir}")

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, i):
        idx = self.ids[i]
        img_path = os.path.join(self.image_dir, idx + ".jpg")
        mask_path = os.path.join(self.mask_dir, idx + ".png")

        image = np.array(Image.open(img_path).convert("RGB"))
        multi_class_mask = np.array(Image.open(mask_path).convert("L"))

        if image.shape[:2] != multi_class_mask.shape[:2]:
            multi_class_mask = cv2.resize(
                multi_class_mask, (image.shape[1], image.shape[0]), interpolation=cv2.INTER_NEAREST
            )

        obj_ids = np.unique(multi_class_mask)
        obj_ids = obj_ids[obj_ids != 0]

        masks = []
        boxes = []
        for obj_id in obj_ids:
            binary_mask = (multi_class_mask == obj_id).astype(np.uint8)
            masks.append(binary_mask)

            contours, _ = cv2.findContours(binary_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if not contours:
                continue
            all_contours = np.concatenate(contours)
            x, y, w, h = cv2.boundingRect(all_contours)
            boxes.append([x, y, x + w, y + h])

        if self.transform:
            if boxes:
                augmented = self.transform(image=image, masks=masks, bboxes=boxes, class_labels=obj_ids)
                image = augmented["image"]
                masks = augmented["masks"]
                boxes = augmented["bboxes"]
            else:
                augmented = self.transform(image=image, masks=[], bboxes=[], class_labels=[])
                image = augmented["image"]
                masks = []
                boxes = []

        target = {}
        target["labels"] = torch.as_tensor(obj_ids, dtype=torch.int64)
        target["masks"] = torch.as_tensor(np.array(masks), dtype=torch.uint8)
        target["boxes"] = torch.as_tensor(boxes, dtype=torch.float32)

        return image, target


def get_train_transforms(img_size=512):
    return A.Compose(
        [
            A.Resize(img_size, img_size),
            A.Affine(scale=(0.9, 1.1), translate_percent=(0.05, 0.05), rotate=(-35, 35), p=0.7),
            A.HorizontalFlip(p=0.5),
            A.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1, p=0.5),
            A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ToTensorV2(),
        ],
        bbox_params=A.BboxParams(format="pascal_voc", label_fields=["class_labels"], min_visibility=0.1),
    )


def get_val_transforms(img_size=512):
    return A.Compose(
        [
            A.Resize(img_size, img_size),
            A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ToTensorV2(),
        ],
        bbox_params=A.BboxParams(format="pascal_voc", label_fields=["class_labels"]),
    )


def collate_fn(batch):
    images = torch.stack([item[0] for item in batch])
    targets = [item[1] for item in batch]
    return images, targets


def create_dataloader(data_dir, split, transform, batch_size, shuffle=True, num_workers=4):
    image_dir = os.path.join(data_dir, split, "images")
    mask_dir = os.path.join(data_dir, split, "masks")
    dataset = FoodSegDataset(image_dir, mask_dir, transform=transform)
    return DataLoader(
        dataset, batch_size=batch_size, shuffle=shuffle, num_workers=num_workers, pin_memory=True, collate_fn=collate_fn
    )


if __name__ == "__main__":
    print("--- Testing FoodSegDataset and DataLoader (with BBoxes) ---")
    DATASET_PATH = "/home/ps/深度学习/ultralytics/datasets/FoodSeg103_prepared"
    BATCH_SIZE = 2

    try:
        train_loader = create_dataloader(DATASET_PATH, "train", get_train_transforms(), BATCH_SIZE)
        images, targets = next(iter(train_loader))

        print(f"Images batch shape: {images.shape}")
        assert images.shape[0] == BATCH_SIZE

        print(f"Targets is a list of length: {len(targets)}")
        assert len(targets) == BATCH_SIZE

        first_target = targets[0]
        print(f"First target keys: {first_target.keys()}")
        assert "labels" in first_target
        assert "masks" in first_target
        assert "boxes" in first_target

        num_objects = len(first_target["labels"])
        print(f"First image has {num_objects} objects.")
        assert first_target["masks"].shape[0] == num_objects
        assert first_target["boxes"].shape[0] == num_objects

        print("\nDataset and DataLoader test PASSED.")

    except Exception as e:
        import traceback

        print(f"\nTest FAILED: {e}")
        traceback.print_exc()
