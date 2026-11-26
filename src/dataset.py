import csv
from collections import Counter, defaultdict
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms


LABELS = {"healthy": 0, "drought": 1, "weed": 2}
SPLITS = ("train", "val", "test")


def read_samples(csv_path, root):
    with Path(csv_path).open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        required = {"filename", "image_relpath", "farmer_unique_id", "target_class", "split", "crop_name"}
        if not required.issubset(reader.fieldnames or []):
            raise ValueError("Sample CSV is missing required fields")
        rows = list(reader)
    if not rows or len({r["filename"] for r in rows}) != len(rows):
        raise ValueError("Samples must be nonempty and filenames unique")
    farmers = defaultdict(set)
    paths = set()
    for row in rows:
        if row["target_class"] not in LABELS or row["split"] not in SPLITS:
            raise ValueError("Invalid label or split for " + row["filename"])
        if row["crop_name"] != "maize" or not row["farmer_unique_id"].strip():
            raise ValueError("Expected maize with a farmer identifier")
        relative = Path(row["image_relpath"])
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError("Image paths must be relative to the project root")
        image_path = (root / relative).resolve()
        if not image_path.is_relative_to(root.resolve()) or not image_path.is_file():
            raise ValueError("Missing image or image outside project root " + str(relative))
        if image_path in paths:
            raise ValueError("Duplicate image path " + str(relative))
        paths.add(image_path)
        farmers[row["farmer_unique_id"]].add(row["split"])
    if any(len(value) != 1 for value in farmers.values()):
        raise ValueError("A farmer occurs in multiple splits")
    statistics = {}
    for split in SPLITS:
        selected = [r for r in rows if r["split"] == split]
        counts = Counter(r["target_class"] for r in selected)
        if any(counts[label] == 0 for label in LABELS):
            raise ValueError("Each existing split must contain every class")
        statistics[split] = {
            "images": len(selected), "classes": dict(counts),
            "farmers": len({r["farmer_unique_id"] for r in selected}),
            "rows_before_split_selection": len(rows),
            "rows_after_split_selection": len(selected),
            "rows_in_other_existing_splits": len(rows) - len(selected),
        }
    statistics["excluded_samples"] = 0
    statistics["cross_split_farmers"] = 0
    return rows, statistics


class CropDataset(Dataset):
    # A Dataset loads one sample at a time without moving the source images
    def __init__(self, rows, root, transform):
        self.rows = rows
        self.root = Path(root)
        self.transform = transform

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        with Image.open(self.root / row["image_relpath"]) as source:
            image = source.convert("RGB")
            tensor = self.transform(image)
        return tensor, LABELS[row["target_class"]]


def make_loaders(rows, root, weights, config, smoke=False):
    evaluation = weights.transforms()
    training = transforms.Compose([
        transforms.RandomResizedCrop(224, scale=tuple(config["crop_scale"])),
        transforms.RandomHorizontalFlip(p=config["horizontal_flip"]),
        transforms.RandomRotation(config["rotation_degrees"]),
        transforms.ToTensor(),
        transforms.Normalize(mean=evaluation.mean, std=evaluation.std),
    ])
    loaders = {}
    for split in SPLITS:
        if smoke and split == "test":
            continue
        selected = [row for row in rows if row["split"] == split]
        if smoke:
            count = min(len(selected), config["smoke_samples"])
            generator = torch.Generator().manual_seed(config["seed"])
            indices = torch.randperm(len(selected), generator=generator)[:count].tolist()
            selected = [selected[i] for i in indices]
        dataset = CropDataset(selected, root, training if split == "train" else evaluation)
        # Only the training loader shuffles and every sample is retained
        loaders[split] = DataLoader(
            dataset, batch_size=config["batch_size"], shuffle=split == "train",
            num_workers=config["num_workers"], pin_memory=torch.cuda.is_available(),
            drop_last=False, generator=torch.Generator().manual_seed(config["seed"]),
        )
    return loaders
