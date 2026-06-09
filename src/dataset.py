"""
dataset.py
──────────
Dataset utilities for Face Mask Detection.

Dataset format: Pascal VOC XML annotations
Each image has a corresponding .xml file with bounding boxes and labels:
    <annotation>
        <object>
            <name>with_mask</name>
            <bndbox>
                <xmin>100</xmin><ymin>50</ymin>
                <xmax>200</xmax><ymax>150</ymax>
            </bndbox>
        </object>
    </annotation>

Labels:
    0 = background (reserved for Faster R-CNN)
    1 = with_mask
    2 = without_mask
    3 = mask_weared_incorrect
"""

import os
import xml.etree.ElementTree as ET
import numpy as np
import torch
from torch.utils.data import Dataset
from PIL import Image
import albumentations as A
from albumentations.pytorch import ToTensorV2


# ─────────────────────────────────────────────
#  Label mapping
# ─────────────────────────────────────────────

LABEL2IDX = {
    'with_mask':            1,
    'without_mask':         2,
    'mask_weared_incorrect': 3,
}

IDX2LABEL = {v: k for k, v in LABEL2IDX.items()}

LABEL_COLORS = {
    1: (0, 255, 0),    # green  — with mask
    2: (255, 0, 0),    # red    — without mask
    3: (255, 165, 0),  # orange — incorrect
}


# ─────────────────────────────────────────────
#  XML Parser
# ─────────────────────────────────────────────

def parse_annotation(xml_path):
    """
    Parse a Pascal VOC XML annotation file.
    
    Returns:
        boxes:  list of [xmin, ymin, xmax, ymax] (float)
        labels: list of integer class indices
    """
    tree = ET.parse(xml_path)
    root = tree.getroot()

    boxes  = []
    labels = []

    for obj in root.findall('object'):
        name = obj.find('name').text.strip()
        if name not in LABEL2IDX:
            continue

        bndbox = obj.find('bndbox')
        xmin = float(bndbox.find('xmin').text)
        ymin = float(bndbox.find('ymin').text)
        xmax = float(bndbox.find('xmax').text)
        ymax = float(bndbox.find('ymax').text)

        # Skip degenerate boxes
        if xmax <= xmin or ymax <= ymin:
            continue

        boxes.append([xmin, ymin, xmax, ymax])
        labels.append(LABEL2IDX[name])

    return boxes, labels


# ─────────────────────────────────────────────
#  Augmentations
# ─────────────────────────────────────────────

def get_train_transforms(img_size=512):
    return A.Compose([
        A.Resize(img_size, img_size),
        A.HorizontalFlip(p=0.5),
        A.RandomBrightnessContrast(brightness_limit=0.2, contrast_limit=0.2, p=0.3),
        A.HueSaturationValue(hue_shift_limit=10, sat_shift_limit=20, p=0.2),
        A.GaussNoise(var_limit=(5.0, 30.0), p=0.2),
        A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ToTensorV2(),
    ], bbox_params=A.BboxParams(
        format='pascal_voc',
        label_fields=['labels'],
        min_visibility=0.3,   # drop boxes that become <30% visible after crop
    ))


def get_val_transforms(img_size=512):
    return A.Compose([
        A.Resize(img_size, img_size),
        A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ToTensorV2(),
    ], bbox_params=A.BboxParams(
        format='pascal_voc',
        label_fields=['labels'],
    ))


# ─────────────────────────────────────────────
#  Dataset
# ─────────────────────────────────────────────

class FaceMaskDataset(Dataset):
    """
    PyTorch Dataset for Face Mask Detection.
    
    Expects data directory structured as:
        data/
            images/   *.png
            annotations/  *.xml
    
    Each __getitem__ returns:
        image:  FloatTensor (3, H, W)
        target: dict with keys:
                  boxes  — FloatTensor (N, 4) in [xmin,ymin,xmax,ymax]
                  labels — LongTensor  (N,)
                  image_id — tensor scalar
    """

    def __init__(self, image_ids, img_dir, ann_dir, transforms=None):
        self.image_ids  = image_ids
        self.img_dir    = img_dir
        self.ann_dir    = ann_dir
        self.transforms = transforms

    def __len__(self):
        return len(self.image_ids)

    def __getitem__(self, idx):
        img_id   = self.image_ids[idx]
        img_path = os.path.join(self.img_dir, img_id)
        xml_path = os.path.join(self.ann_dir,
                                img_id.replace('.png', '.xml')
                                      .replace('.jpg', '.xml'))

        # Load image
        image = np.array(Image.open(img_path).convert('RGB'))

        # Parse annotation
        boxes, labels = parse_annotation(xml_path)

        if len(boxes) == 0:
            boxes  = np.zeros((0, 4), dtype=np.float32)
            labels = []
        else:
            boxes = np.array(boxes, dtype=np.float32)

        # Augment
        if self.transforms and len(boxes) > 0:
            augmented = self.transforms(
                image=image,
                bboxes=boxes.tolist(),
                labels=labels,
            )
            image  = augmented['image']
            boxes  = np.array(augmented['bboxes'],  dtype=np.float32) if augmented['bboxes']  else np.zeros((0, 4), dtype=np.float32)
            labels = list(augmented['labels'])
        elif self.transforms:
            augmented = self.transforms(image=image, bboxes=[], labels=[])
            image = augmented['image']

        # Build target dict (Faster R-CNN format)
        target = {
            'boxes':    torch.as_tensor(boxes,  dtype=torch.float32),
            'labels':   torch.as_tensor(labels, dtype=torch.int64),
            'image_id': torch.tensor([idx]),
        }

        return image, target


def collate_fn(batch):
    """
    Custom collate for object detection.
    Images can be different sizes, targets are lists of dicts.
    """
    return tuple(zip(*batch))


# ─────────────────────────────────────────────
#  Data preparation helper
# ─────────────────────────────────────────────

def prepare_splits(img_dir, ann_dir, val_split=0.15, seed=42):
    """
    Scan image directory, match with annotations, split into train/val.
    Returns train_ids, val_ids lists.
    """
    import random

    # Only keep images that have a matching annotation file
    all_imgs = sorted([
        f for f in os.listdir(img_dir)
        if f.endswith(('.png', '.jpg', '.jpeg'))
    ])

    valid_ids = []
    for img_name in all_imgs:
        xml_name = img_name.rsplit('.', 1)[0] + '.xml'
        if os.path.exists(os.path.join(ann_dir, xml_name)):
            valid_ids.append(img_name)

    print(f"Found {len(valid_ids)} images with annotations")

    rng = random.Random(seed)
    rng.shuffle(valid_ids)

    n_val    = int(len(valid_ids) * val_split)
    val_ids  = valid_ids[:n_val]
    train_ids = valid_ids[n_val:]

    print(f"Train: {len(train_ids)} | Val: {len(val_ids)}")
    return train_ids, val_ids
