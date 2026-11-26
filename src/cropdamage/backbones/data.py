import math
import random
from pathlib import Path

import numpy as np
import torch
import torchvision.transforms.functional as TF
from PIL import Image
from torch import nn
from torch.utils.data import Dataset

from ..data.cohort import CLASSES, read_label, read_cohort

BACKBONES = {
    "resnet50": dict(timm="resnet50.tv2_in1k", patch=None),
    "convnextv2_tiny": dict(timm="convnextv2_tiny.fcmae_ft_in22k_in1k", patch=None),
    "efficientnetv2_s": dict(timm="tf_efficientnetv2_s.in21k_ft_in1k", patch=None),
    "dinov2_vitb14": dict(timm="vit_base_patch14_dinov2.lvd142m", patch=14),
}
LOW_EXTENT = (10, 20)


def input_size(backbone, width, height):
    patch = BACKBONES[backbone]["patch"] if backbone in BACKBONES else None
    if not patch:
        return width, height
    return math.ceil(width / patch) * patch, math.ceil(height / patch) * patch


def cohort_with_extent(raw, assignments):
    rows, audit = read_cohort(raw, assignments, ("train", "val"))
    for row in rows:
        row["extent"] = int(read_label(raw, row["filename"]).get("extent") or 0)
    audit["extent_rule"] = "Publisher manual extent field copied as an integer and used only for stratified evaluation"
    return rows, audit


AUGMENT = ("none", "flip", "full")


class FieldImages(Dataset):
    def __init__(self, rows, raw, width, height, mean, std, augment="none"):
        if augment not in AUGMENT:
            raise ValueError(f"Unknown augmentation level {augment}")
        self.rows, self.raw, self.width, self.height = rows, Path(raw), width, height
        self.mean, self.std, self.augment = mean, std, augment

    def __len__(self):
        return len(self.rows)

    def crop(self, image):
        scale = math.sqrt(random.uniform(0.6, 1.0))
        width, height = round(image.width * scale), round(image.height * scale)
        left, top = random.randint(0, image.width - width), random.randint(0, image.height - height)
        return image.crop((left, top, left + width, top + height))

    def __getitem__(self, index):
        with Image.open(self.raw / "images" / self.rows[index]["filename"]) as source:
            source.draft("RGB", (self.width, self.height))
            image = source.convert("RGB")
        full = self.augment == "full"
        if full:
            image = self.crop(image)
        factor = min(self.width / image.width, self.height / image.height)
        size = (max(1, round(image.width * factor)), max(1, round(image.height * factor)))
        tensor = TF.to_tensor(image.resize(size, Image.Resampling.BILINEAR))
        if full:
            tensor = TF.adjust_brightness(tensor, random.uniform(0.85, 1.15))
            tensor = TF.adjust_contrast(tensor, random.uniform(0.85, 1.15))
        tensor = TF.normalize(tensor, self.mean, self.std)
        if full:
            tensor = TF.rotate(tensor, random.uniform(-10, 10), fill=0.0)
        if self.augment != "none" and random.random() < 0.5:
            tensor = tensor.flip(-1)
        left, top = (self.width - size[0]) // 2, (self.height - size[1]) // 2
        tensor = nn.functional.pad(tensor, (left, self.width - size[0] - left, top, self.height - size[1] - top))
        return tensor, self.rows[index]["label"]


def worker_init(worker_id):
    seed = torch.initial_seed() % 2 ** 32
    random.seed(seed)
    np.random.seed(seed)


def stratified_recall(rows, probabilities):
    predicted = np.asarray(probabilities).argmax(1)
    result = {}
    for name in ("drought", "weed"):
        label = CLASSES.index(name)
        for band, test in (("low", lambda e: e in LOW_EXTENT), ("high", lambda e: e >= 30)):
            index = [i for i, r in enumerate(rows) if r["label"] == label and test(r["extent"])]
            result[f"{name}_{band}_extent_recall"] = float((predicted[index] == label).mean()) if index else float("nan")
            result[f"{name}_{band}_extent_samples"] = len(index)
    return result
