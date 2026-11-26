from pathlib import Path

import numpy as np
import torch
import torchvision.transforms.functional as TF
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision.models import resnet50

from ..data.cohort import CLASSES

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
TRANSFORM_RULE = ("RGB conversion then bilinear resize of the longest side to the target size keeping aspect ratio then "
                  "ImageNet normalization then symmetric zero padding which equals channel mean padding before normalization")


class FullImage:
    def __init__(self, size):
        self.size = size

    def __call__(self, image):
        width, height = image.size
        factor = self.size / max(width, height)
        new_width = max(1, min(self.size, round(width * factor)))
        new_height = max(1, min(self.size, round(height * factor)))
        resized = image.resize((new_width, new_height), resample=Image.Resampling.BILINEAR)
        tensor = TF.normalize(TF.to_tensor(resized), IMAGENET_MEAN, IMAGENET_STD)
        left, top = (self.size - new_width) // 2, (self.size - new_height) // 2
        return nn.functional.pad(tensor, (left, self.size - new_width - left, top, self.size - new_height - top))


class ImageRows(Dataset):
    def __init__(self, rows, raw, size):
        self.rows, self.raw, self.transform = rows, Path(raw), FullImage(size)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        with Image.open(self.raw / "images" / self.rows[index]["filename"]) as image:
            return self.transform(image.convert("RGB"))


def load_backbone(path):
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    if checkpoint["label_mapping"] != {c: i for i, c in enumerate(CLASSES)}:
        raise ValueError("Backbone label mapping differs from CLASSES")
    model = resnet50(weights=None)
    model.fc = nn.Linear(2048, len(CLASSES))
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    model.fc = nn.Identity()
    return model.requires_grad_(False).eval()


@torch.inference_mode()
def extract(rows, raw, backbone, size, device, batch_size=16, workers=4, log_every=100):
    loader = DataLoader(ImageRows(rows, raw, size), batch_size=batch_size, shuffle=False, num_workers=workers)
    backbone = backbone.to(device)
    blocks = []
    for step, images in enumerate(loader):
        with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
            block = backbone(images.to(device)).float().cpu()
        if block.shape != (len(images), 2048) or not torch.isfinite(block).all():
            raise ValueError("Invalid backbone features")
        blocks.append(block)
        if step % log_every == 0:
            print("EXTRACT", min((step + 1) * batch_size, len(rows)), len(rows), flush=True)
    return torch.cat(blocks).numpy()


def save_cache(path, rows, features):
    np.savez(path, features=features.astype(np.float32),
             **{k: np.array([r[k] for r in rows]) for k in ("sample_id", "filename", "split", "farmer_unique_id",
                                                            "target_class", "growth_stage")},
             label=np.array([r["label"] for r in rows], dtype=np.int64))


def load_cache(path, rows):
    cache = np.load(path, allow_pickle=False)
    if not np.array_equal(cache["sample_id"], np.array([r["sample_id"] for r in rows])):
        raise ValueError(f"Feature cache order does not match cohort rows in {path}")
    if not np.array_equal(cache["label"], np.array([r["label"] for r in rows])):
        raise ValueError(f"Feature cache labels do not match cohort rows in {path}")
    return cache["features"]
