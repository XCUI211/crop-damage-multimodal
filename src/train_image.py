import argparse
import csv
import hashlib
import json
import os
import random
import time
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import torch
import torchvision
from torch import nn

from src.dataset import LABELS, read_samples, make_loaders
from src.model import build_model, configure_stage
from src.evaluate import evaluate, save_evaluation, write_json


# These settings define the initial image only experiment
CONFIG = {
    "seed": 42,
    "batch_size": 64,
    "num_workers": 0,
    "cpu_threads": 4,
    "head_epochs": 3,
    "finetune_epochs": 20,
    "head_lr": 1e-3,
    "backbone_lr": 1e-5,
    "classifier_lr": 1e-4,
    "weight_decay": 1e-4,
    "patience": 5,
    "class_weight_ratio_threshold": 2.0,
    "mixed_precision": True,
    "crop_scale": [0.8, 1.0],
    "horizontal_flip": 0.5,
    "rotation_degrees": 5,
    "smoke_samples": 128,
}


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True)


def file_hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def make_loss(statistics, config, device):
    counts = [statistics["train"]["classes"][label] for label in LABELS]
    ratio = max(counts) / min(counts)
    values = [sum(counts) / (len(counts) * count) for count in counts]
    weighted = ratio >= config["class_weight_ratio_threshold"]
    weights = torch.tensor(values, dtype=torch.float32, device=device) if weighted else None
    description = {
        "name": "weighted CrossEntropyLoss" if weighted else "CrossEntropyLoss",
        "training_counts": dict(zip(LABELS, counts)),
        "max_to_min_class_ratio": ratio,
        "weights": dict(zip(LABELS, values)) if weighted else None,
        "rule": "Use training count inverse frequencies N divided by K times class count when max to min ratio reaches the configured threshold",
        "intended_use": "Reduce the majority class contribution to the training objective without resampling or changing splits",
        "epoch_loss": "Sum of weighted sample losses divided by sum of target class weights",
    }
    return nn.CrossEntropyLoss(weight=weights, reduction="sum"), description


def make_optimizer(model, stage, config):
    if stage == "head":
        return torch.optim.AdamW(model.fc.parameters(), lr=config["head_lr"], weight_decay=config["weight_decay"])
    backbone = [p for name, p in model.named_parameters() if not name.startswith("fc.")]
    return torch.optim.AdamW([
        {"params": backbone, "lr": config["backbone_lr"]},
        {"params": model.fc.parameters(), "lr": config["classifier_lr"]},
    ], weight_decay=config["weight_decay"])


def train_epoch(model, loader, criterion, optimizer, scaler, device, amp, stage):
    configure_stage(model, stage)
    numerator = denominator = 0.0
    started = time.monotonic()
    for step, (images, labels) in enumerate(loader, 1):
        images, labels = images.to(device), labels.to(device)
        # Gradients accumulate by default so clear them before each optimizer step
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, enabled=amp):
            logits = model(images)
            loss_sum = criterion(logits, labels)
            normalizer = criterion.weight[labels].sum() if criterion.weight is not None else len(labels)
            loss = loss_sum / normalizer
        if not torch.isfinite(loss):
            raise ValueError("Nonfinite training loss")
        # Scaling protects small gradients during mixed precision backpropagation
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        numerator += loss_sum.item()
        denominator += normalizer.item() if torch.is_tensor(normalizer) else normalizer
        if step == 1 or step % 25 == 0 or step == len(loader):
            print(json.dumps({"stage": stage, "batch": step, "batches": len(loader), "loss": numerator / denominator, "elapsed_seconds": round(time.monotonic() - started, 1)}), flush=True)
    return numerator / denominator


def smoke_batch(model, loaders, criterion, device, amp, config):
    image, label = loaders["train"].dataset[0]
    assert image.shape == (3, 224, 224) and isinstance(label, int)
    images, labels = next(iter(loaders["train"]))
    assert images.shape == (config["batch_size"], 3, 224, 224)
    results = {"image_shape": list(image.shape), "batch_shape": list(images.shape), "stages": {}}
    images, labels = images.to(device), labels.to(device)
    for stage in ("head", "finetune"):
        configure_stage(model, stage)
        optimizer = make_optimizer(model, stage, config)
        scaler = torch.amp.GradScaler(device.type, enabled=amp)
        before = model.fc.weight.detach().clone()
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, enabled=amp):
            logits = model(images)
            normalizer = criterion.weight[labels].sum() if criterion.weight is not None else len(labels)
            loss = criterion(logits, labels) / normalizer
        assert logits.shape == (config["batch_size"], 3)
        assert torch.isfinite(loss)
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
        scaler.step(optimizer)
        scaler.update()
        assert not torch.equal(before, model.fc.weight)
        results["stages"][stage] = {"output_shape": list(logits.shape), "loss": loss.item(), "backward": "passed", "optimizer_step": "passed"}
    model.zero_grad(set_to_none=True)
    return results


def run(args):
    config = dict(CONFIG)
    config["batch_size"] = args.batch_size
    root = args.root.resolve()
    output = root / args.output
    output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(config["cpu_threads"])
    seed_everything(config["seed"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = config["mixed_precision"] and device.type == "cuda"
    sources = [root / "processed" / name for name in ("sample.csv", "split_assignments.csv", "weather_daily.csv", "sar_features.csv")]
    hashes = {str(p.relative_to(root)): file_hash(p) for p in sources}
    rows, statistics = read_samples(sources[0], root)
    with sources[1].open(encoding="utf-8-sig", newline="") as handle:
        split_rows = list(csv.DictReader(handle))
    expected = {r["filename"]: r["split"] for r in rows}
    if len(split_rows) != len(rows) or {r["filename"]: r["split"] for r in split_rows} != expected:
        raise ValueError("Split assignments disagree with sample CSV")
    write_json(output / "dataset_statistics.json", statistics)
    write_json(output / "input_hashes.json", hashes)
    model, weights = build_model()
    model = model.to(device)
    loaders = make_loaders(rows, root, weights, config, smoke=args.smoke)
    criterion, loss_description = make_loss(statistics, config, device)
    record = {
        "config": config, "mode": "smoke" if args.smoke else "full",
        "model": "M1 image only ResNet50", "optimizer": "AdamW",
        "torch_version": str(torch.__version__), "torchvision_version": str(torchvision.__version__),
        "weights": str(weights), "weights_url": weights.url,
        "preprocessing_validation_test": str(weights.transforms()),
        "label_mapping": LABELS, "device": str(device),
        "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
        "mixed_precision_active": amp, "loss": loss_description,
        "selection_metric": "validation macro F1", "test_evaluations": 0,
        "early_stopping": "Patience counts consecutive fine tuning epochs without improvement over the global best validation macro F1",
        "loader_samples": {k: len(v.dataset) for k, v in loaders.items()},
        "smoke_selection": "Seeded subset of existing training and validation splits only" if args.smoke else None,
    }
    write_json(output / "run_config.json", record)
    print(json.dumps(record), flush=True)
    if args.smoke:
        report = smoke_batch(model, loaders, criterion, device, amp, config)
        write_json(output / "smoke_checks.json", report)
        print("SMOKE_BATCH_PASSED " + json.dumps(report), flush=True)
    best = -1.0
    best_epoch = None
    history = []
    global_epoch = 0
    started = time.monotonic()
    for stage, epochs in (("head", config["head_epochs"]), ("finetune", config["finetune_epochs"])):
        if args.smoke:
            epochs = 1
        configure_stage(model, stage)
        optimizer = make_optimizer(model, stage, config)
        scaler = torch.amp.GradScaler(device.type, enabled=amp)
        stale = 0
        for stage_epoch in range(1, epochs + 1):
            global_epoch += 1
            train_loss = train_epoch(model, loaders["train"], criterion, optimizer, scaler, device, amp, stage)
            metrics, predictions = evaluate(model, loaders["val"], criterion, device, amp)
            entry = {"epoch": global_epoch, "stage": stage, "stage_epoch": stage_epoch, "train_loss": train_loss,
                     "val_loss": metrics["loss"], "val_accuracy": metrics["accuracy"], "val_macro_f1": metrics["macro_f1"]}
            for name, values in metrics["per_class"].items():
                entry.update({"val_" + name + "_" + key: value for key, value in values.items()})
            history.append(entry)
            with (output / "training_history.csv").open("w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(handle, fieldnames=list(entry))
                writer.writeheader()
                writer.writerows(history)
            if metrics["macro_f1"] > best:
                best = metrics["macro_f1"]
                best_epoch = global_epoch
                stale = 0
                torch.save({"model_state_dict": model.state_dict(), "epoch": global_epoch, "stage": stage,
                            "best_val_macro_f1": best, "config": config, "label_mapping": LABELS,
                            "weights": str(weights), "input_hashes": hashes,
                            "optimizer_state_dict": optimizer.state_dict()}, output / "best_model.pt")
                save_evaluation(output, "validation", metrics, predictions, loaders["val"].dataset.rows)
            else:
                stale += 1
            print("EPOCH_COMPLETE " + json.dumps(entry), flush=True)
            if stage == "finetune" and stale >= config["patience"]:
                print("EARLY_STOPPING", flush=True)
                break
    checkpoint = torch.load(output / "best_model.pt", map_location=device, weights_only=True)
    model.load_state_dict(checkpoint["model_state_dict"])
    if not args.smoke:
        # The test set is evaluated once after validation has selected the model
        metrics, predictions = evaluate(model, loaders["test"], criterion, device, amp)
        save_evaluation(output, "test", metrics, predictions, loaders["test"].dataset.rows)
        record["test_evaluations"] = 1
    after = {str(p.relative_to(root)): file_hash(p) for p in sources}
    if after != hashes:
        raise RuntimeError("Input CSV changed during the experiment")
    record.update({"epochs_completed": global_epoch, "best_epoch": best_epoch, "best_validation_macro_f1": best,
                   "elapsed_seconds": time.monotonic() - started, "input_files_unchanged": True,
                   "status": "completed", "peak_cuda_memory_bytes": torch.cuda.max_memory_allocated() if device.type == "cuda" else 0})
    write_json(output / "run_config.json", record)
    print("RUN_COMPLETE " + json.dumps(record), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train the image only baseline using existing sample splits")
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--output", type=Path, default=Path("results/image_only"))
    parser.add_argument("--batch-size", type=int, default=CONFIG["batch_size"])
    parser.add_argument("--smoke", action="store_true")
    run(parser.parse_args())
