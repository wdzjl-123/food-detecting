# dataset.py
import os
import cv2
import numpy as np
from torch.utils.data import Dataset
from PIL import Image

class FoodDataset(Dataset):
    def __init__(self, images_dir, masks_dir, transform=None):
        self.images_dir = images_dir
        self.masks_dir = masks_dir
        self.transform = transform
        self.ids = [os.path.splitext(file)[0] for file in os.listdir(images_dir)]

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, i):
        idx = self.ids[i]
        img_file = os.path.join(self.images_dir, idx + '.jpg')  # 或者你的图片格式
        mask_file = os.path.join(self.masks_dir, idx + '.png')  # 或者你的掩码格式

        image = Image.open(img_file).convert("RGB")
        mask = Image.open(mask_file).convert("L")

        # Ensure mask and image have the same size before albumentations
        if image.size != mask.size:
            mask = mask.resize(image.size, Image.NEAREST)

        image = np.array(image)
        mask = np.array(mask, dtype=np.float32)

        # 将掩码转换为0和1 (所有非零像素设为1)
        mask[mask > 0] = 1.0

        if self.transform:
            augmented = self.transform(image=image, mask=mask)
            image = augmented['image']
            mask = augmented['mask']

        # Ensure image is float32 for model input
        # ToTensorV2 already normalizes to [0, 1] if input is uint8
        image = image.float() # Ensure float type

        return image, mask
