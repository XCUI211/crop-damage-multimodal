import csv
import hashlib
import random
import time

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from torchvision.models import resnet50, ResNet50_Weights

from src.dataset import CropDataset
from src.evaluate import metrics_from_confusion
from src.preliminary_data import LABELS, METADATA, assert_allowed, save_csv, save_json


CONFIG = {"random_seed": 42, "learning_rate": 1e-3, "weight_decay": 1e-4, "batch_size": 128,
          "max_epochs": 30, "early_stopping_patience": 5, "hidden_dimensions": [512, 128],
          "dropout": 0.3, "feature_batch_size": 64, "num_workers": 0, "cpu_threads": 4}
MODEL_INPUTS = {"matched_image_only": ("image",), "image_weather": ("image", "weather"),
                "image_weather_sar": ("image", "weather", "sar"),
                "image_sar": ("image", "sar"), "weather_sar_only": ("weather", "sar")}


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True)


@torch.inference_mode()
def extract_features(rows_by_split, root, checkpoint_path, output, device, config):
    checkpoint_digest = hashlib.sha256(checkpoint_path.read_bytes()).hexdigest()
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    assert checkpoint["label_mapping"] == LABELS
    model = resnet50(weights=None)
    model.fc = nn.Linear(model.fc.in_features, 3)
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    weights = ResNet50_Weights[checkpoint["weights"].split(".")[-1]]
    # Bypassing the classifier exposes the vector after global average pooling
    model.fc = nn.Identity()
    model.requires_grad_(False)
    model.eval().to(device)
    assert not any(p.requires_grad for p in model.parameters())
    result = {}
    all_names = []
    for split, rows in rows_by_split.items():
        assert_allowed(rows, split)
        all_names.extend(r["filename"] for r in rows)
        loader = DataLoader(CropDataset(rows, root, weights.transforms()), batch_size=config["feature_batch_size"],
                            shuffle=False, num_workers=config["num_workers"], drop_last=False)
        parts = []
        started = time.monotonic()
        for step, (images, _) in enumerate(loader, 1):
            with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
                features = model(images.to(device))
            assert features.ndim == 2 and features.shape[1] == 2048 and torch.isfinite(features).all()
            parts.append(features.float().cpu().numpy())
            if step == 1 or step % 25 == 0 or step == len(loader):
                print(f"FEATURES {split} {step}/{len(loader)} elapsed {time.monotonic() - started:.1f}s", flush=True)
        array = np.concatenate(parts, axis=0)
        assert array.shape == (len(rows), 2048)
        cache = {field: np.asarray([r[field] for r in rows], dtype=str) for field in METADATA}
        np.savez(output / f"image_features_{split}.npz", features=array, **cache)
        metadata = [dict(r, feature_row=i) for i, r in enumerate(rows)]
        save_csv(output / f"image_features_{split}_metadata.csv", METADATA + ["feature_row"], metadata)
        result[split] = array
    assert len(all_names) == len(set(all_names))
    assert hashlib.sha256(checkpoint_path.read_bytes()).hexdigest() == checkpoint_digest
    return result, {"checkpoint_sha256": checkpoint_digest, "checkpoint_epoch": checkpoint["epoch"],
                    "pretrained_weights": str(weights), "feature_preprocessing": str(weights.transforms()),
                    "image_feature_dimension": 2048, "backbone_frozen": True,
                    "feature_extraction_passes_per_image": 1, "feature_dtype": "float32 stored from CUDA mixed precision inference"}


def build_mlp(input_dimension, config):
    first, second = config["hidden_dimensions"]
    return nn.Sequential(nn.Linear(input_dimension, first), nn.ReLU(), nn.Dropout(config["dropout"]),
                         nn.Linear(first, second), nn.ReLU(), nn.Dropout(config["dropout"]), nn.Linear(second, 3))


@torch.inference_mode()
def validate(model, loader, device):
    model.eval()
    probabilities, targets = [], []
    loss_sum = 0.0
    for features, labels in loader:
        logits = model(features.to(device))
        loss_sum += nn.functional.cross_entropy(logits, labels.to(device), reduction="sum").item()
        probabilities.append(logits.softmax(dim=1).cpu())
        targets.append(labels)
    probabilities, targets = torch.cat(probabilities), torch.cat(targets)
    predicted = probabilities.argmax(dim=1)
    matrix = torch.bincount(targets * 3 + predicted, minlength=9).reshape(3, 3)
    metrics = metrics_from_confusion(matrix)
    metrics["loss"] = loss_sum / len(targets)
    return metrics, probabilities, predicted, targets


def train_model(name, arrays, rows, output, device, config):
    set_seed(config["random_seed"])
    loaders = {}
    for split in ("train", "val"):
        assert_allowed(rows[split], split)
        features = np.concatenate([arrays[part][split] for part in MODEL_INPUTS[name]], axis=1)
        labels = torch.tensor([LABELS[r["target_class"]] for r in rows[split]], dtype=torch.long)
        assert features.shape[0] == len(labels) and np.isfinite(features).all()
        loaders[split] = DataLoader(TensorDataset(torch.from_numpy(features), labels), batch_size=config["batch_size"],
                                   shuffle=split == "train", num_workers=0, drop_last=False,
                                   generator=torch.Generator().manual_seed(config["random_seed"]))
    dimension = loaders["train"].dataset.tensors[0].shape[1]
    model = build_mlp(dimension, config).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config["learning_rate"], weight_decay=config["weight_decay"])
    criterion = nn.CrossEntropyLoss()
    best, stale, best_epoch = -1.0, 0, None
    history = []
    for epoch in range(1, config["max_epochs"] + 1):
        model.train()
        loss_sum = 0.0
        for features, labels in loaders["train"]:
            optimizer.zero_grad(set_to_none=True)
            logits = model(features.to(device))
            loss = criterion(logits, labels.to(device))
            assert torch.isfinite(loss)
            loss.backward()
            optimizer.step()
            loss_sum += loss.item() * len(labels)
        metrics, _, _, _ = validate(model, loaders["val"], device)
        entry = {"epoch": epoch, "train_loss": loss_sum / len(rows["train"]), "validation_loss": metrics["loss"],
                 "validation_accuracy": metrics["accuracy"], "validation_macro_f1": metrics["macro_f1"]}
        history.append(entry)
        if metrics["macro_f1"] > best:
            best, stale, best_epoch = metrics["macro_f1"], 0, epoch
            torch.save({"model_state_dict": model.state_dict(), "input_dimension": dimension,
                        "input_modalities": MODEL_INPUTS[name], "label_mapping": LABELS, "config": config,
                        "best_epoch": best_epoch, "best_validation_macro_f1": best}, output / f"best_{name}.pt")
        else:
            stale += 1
        save_csv(output / f"history_{name}.csv", list(entry), history)
        print(f"MLP {name} epoch {epoch} val_macro_f1 {metrics['macro_f1']:.6f} best {best:.6f} patience {stale}", flush=True)
        if stale >= config["early_stopping_patience"]:
            break
    best_checkpoint = torch.load(output / f"best_{name}.pt", map_location=device, weights_only=True)
    model.load_state_dict(best_checkpoint["model_state_dict"])
    metrics, probabilities, predicted, targets = validate(model, loaders["val"], device)
    assert abs(metrics["macro_f1"] - best) < 1e-12
    save_json(output / f"validation_metrics_{name}.json", metrics)
    with (output / f"validation_confusion_matrix_{name}.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["true_class_predicted_columns"] + list(LABELS))
        for label, counts in zip(LABELS, metrics["confusion_matrix"]):
            writer.writerow([label] + counts)
    prediction_rows = []
    for row, truth, prediction, probability in zip(rows["val"], targets.tolist(), predicted.tolist(), probabilities.tolist()):
        prediction_rows.append({"filename": row["filename"], "farmer_unique_id": row["farmer_unique_id"],
                                "split": "val", "true_label": truth, "predicted_label": prediction,
                                **{f"probability_{label}": probability[index] for label, index in LABELS.items()}})
    save_csv(output / f"validation_predictions_{name}.csv", list(prediction_rows[0]), prediction_rows)
    result = {"model": name, "accuracy": metrics["accuracy"], "macro_f1": metrics["macro_f1"]}
    for label, values in metrics["per_class"].items():
        result.update({f"{label}_{metric}": values[metric] for metric in ("precision", "recall", "f1")})
    result.update({"best_epoch": best_epoch, "epochs_run": len(history), "train_samples": len(rows["train"]),
                   "validation_samples": len(rows["val"]), "input_dimension": dimension})
    return result
