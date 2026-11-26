import argparse
import platform
import time
from pathlib import Path

import numpy as np
import timm
import torch
from timm.layers import trunc_normal_
from timm.optim import create_optimizer_v2
from timm.utils import ModelEmaV2
from torch import nn
from torch.nn import functional as F

from ..data.cohort import CLASSES
from ..diagnostics.weather_models import inner_split
from ..io import read_json, sha256, write_csv, write_json
from ..metrics import confusion, evaluate, from_confusion
from .data import cohort_with_extent, input_size, stratified_recall
from .finetune import loader, lr_factor, setup
from .models import create

HEALTHY = CLASSES.index("healthy")
EXTENT_BINS = ("none", "10", "20", "30_or_more")
THRESHOLDS = np.round(np.arange(0.2, 0.805, 0.01), 2)


def extent_bin(row):
    # Manual extent mapped to ordinal bins and minus one marks rows whose extent contradicts the manual class
    if row["label"] == HEALTHY:
        return 0 if row["extent"] == 0 else -1
    return {10: 1, 20: 2}.get(row["extent"], 3 if row["extent"] >= 30 else -1)


def soft_targets(bins, sigma):
    centers = torch.arange(len(EXTENT_BINS), device=bins.device, dtype=torch.float32)
    weights = torch.exp(-(centers[None] - bins[:, None].float()) ** 2 / (2 * sigma ** 2))
    return weights / weights.sum(1, keepdim=True)


def linear(features, outputs):
    layer = nn.Linear(features, outputs)
    trunc_normal_(layer.weight, std=0.02)
    nn.init.zeros_(layer.bias)
    return layer


def build(config):
    hierarchical = config["objective"] == "hierarchical"
    model, mean, std = create(config["backbone"], 0 if hierarchical else len(CLASSES), config["drop_path"])
    sizes = dict(damage=1, kind=len(CLASSES) - 1) if hierarchical else dict(extent=len(EXTENT_BINS))
    model.task_heads = nn.ModuleDict({name: linear(model.num_features, size) for name, size in sizes.items()})
    return model, mean, std


def forward(model, images):
    features = model.forward_head(model.forward_features(images), pre_logits=True)
    return model.head(features), {name: head(features) for name, head in model.task_heads.items()}


def class_probabilities(objective, logits, tasks):
    if objective == "extent":
        return logits.float().softmax(1)
    damage = tasks["damage"].float().sigmoid()
    return torch.cat([1 - damage, damage * tasks["kind"].float().softmax(1)], 1)


def objective_loss(config, logits, tasks, labels, bins):
    smoothing = config["label_smoothing"]
    if config["objective"] == "extent":
        known = bins >= 0
        target = soft_targets(bins[known], config["extent_sigma"])
        auxiliary = -(target * tasks["extent"][known].float().log_softmax(1)).sum() / known.sum().clamp(min=1)
        return F.cross_entropy(logits, labels, label_smoothing=smoothing) + config["extent_weight"] * auxiliary
    damaged = labels != HEALTHY
    target = damaged.float() * (1 - smoothing) + smoothing / 2
    binary = F.binary_cross_entropy_with_logits(tasks["damage"].squeeze(1).float(), target)
    kind = F.cross_entropy(tasks["kind"][damaged].float(), labels[damaged] - 1, label_smoothing=smoothing,
                           reduction="sum") / damaged.sum().clamp(min=1)
    return binary + kind


@torch.inference_mode()
def predict(model, data, objective):
    model.eval()
    classes, extents = [], []
    for images, _ in data:
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits, tasks = forward(model, images.cuda(non_blocking=True))
        classes.append(class_probabilities(objective, logits, tasks).cpu())
        if "extent" in tasks:
            extents.append(tasks["extent"].float().softmax(1).cpu())
    return torch.cat(classes).numpy(), torch.cat(extents).numpy() if extents else None


def threshold_labels(probabilities, threshold):
    damage = 1 - probabilities[:, HEALTHY]
    return np.where(damage < threshold, HEALTHY, probabilities[:, 1:].argmax(1) + 1)


def tune_threshold(labels, probabilities):
    scores = [from_confusion(confusion(labels, threshold_labels(probabilities, t)))["macro_f1"] for t in THRESHOLDS]
    return float(THRESHOLDS[int(np.argmax(scores))])


def extent_audit(rows):
    counts = {}
    for row in rows:
        key = f"{CLASSES[row['label']]}_{EXTENT_BINS[row['extent_bin']] if row['extent_bin'] >= 0 else 'excluded'}"
        counts[key] = counts.get(key, 0) + 1
    return counts


def main(args):
    config = read_json(args.config)
    objective = config["objective"]
    if objective not in ("extent", "hierarchical"):
        raise ValueError(f"Unknown objective {objective}")
    setup(config["seed"])
    args.output.mkdir(parents=True, exist_ok=True)
    started, checkpoint = time.time(), args.output / "checkpoint.pt"
    rows, audit = cohort_with_extent(args.raw, args.assignments)
    for row in rows:
        row["extent_bin"] = extent_bin(row)
    train = [r for r in rows if r["split"] == "train"]
    val = [r for r in rows if r["split"] == "val"]
    fit, kept = inner_split(np.array([r["farmer_unique_id"] for r in train]), config["inner_fraction"], config["seed"])
    train, held = [train[i] for i in fit], [train[i] for i in kept]
    audit.update(inner_fit_images=len(train), inner_held_images=len(held), extent_bins_inner_fit=extent_audit(train),
                 inner_rule="Farmers of the training split held out for early stopping and threshold tuning and never trained on",
                 extent_bin_rule="Healthy with extent 0 is bin none and damage with extent 10 or 20 or at least 30 is bins 10 or 20 or 30_or_more and rows whose manual extent contradicts the manual class are excluded from the extent loss only")
    size = input_size(config["backbone"], config["width"], config["height"])
    model, mean, std = build(config)
    model = model.cuda()
    optimizer = create_optimizer_v2(model, opt="adamw", lr=config["lr"], weight_decay=config["weight_decay"],
                                    layer_decay=config["layer_decay"])
    ema = ModelEmaV2(model, decay=config["ema_decay"])
    steps_per_epoch = len(train) // config["batch_size"]
    total, warmup = config["epochs"] * steps_per_epoch, config["warmup_epochs"] * steps_per_epoch
    # Training targets travel as a pair of class label and extent bin through the default collate
    targets = [dict(r, label=(r["label"], r["extent_bin"])) for r in train]
    val_loader = loader(val, args, size, (mean, std), config, "none")
    held_loader = loader(held, args, size, (mean, std), config, "none")
    y_val, y_held = np.array([r["label"] for r in val]), np.array([r["label"] for r in held])
    history, start, best = [], 1, dict(loss=np.inf, epoch=0, state=None)
    if checkpoint.exists():
        state = torch.load(checkpoint, map_location="cpu")
        model.load_state_dict(state["model"])
        ema.module.load_state_dict(state["ema"])
        optimizer.load_state_dict(state["optimizer"])
        history, start, best = state["history"], state["epoch"] + 1, state["best"]
        del state
        print("RESUME", start, flush=True)
    for epoch in range(start, config["epochs"] + 1):
        model.train()
        total_loss, step = 0.0, (epoch - 1) * steps_per_epoch
        for images, (labels, bins) in loader(targets, args, size, (mean, std), config, "full", epoch):
            factor = lr_factor(step, total, warmup)
            for group in optimizer.param_groups:
                group["lr"] = config["lr"] * group.get("lr_scale", 1.0) * factor
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits, tasks = forward(model, images.cuda(non_blocking=True))
                loss = objective_loss(config, logits, tasks, labels.cuda(non_blocking=True), bins.cuda(non_blocking=True))
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            ema.update(model)
            total_loss, step = total_loss + loss.item(), step + 1
        scores = evaluate(y_val, predict(ema.module, val_loader, objective)[0])
        inner = evaluate(y_held, predict(ema.module, held_loader, objective)[0])
        record = dict(epoch=epoch, train_loss=total_loss / steps_per_epoch, lr_factor=factor,
                      val_ema_macro_f1=scores["macro_f1"], val_ema_log_loss=scores["log_loss"],
                      val_ema_accuracy=scores["accuracy"], inner_ema_macro_f1=inner["macro_f1"],
                      inner_ema_log_loss=inner["log_loss"], minutes=round((time.time() - started) / 60, 1))
        if inner["log_loss"] < best["loss"]:
            best = dict(loss=inner["log_loss"], epoch=epoch,
                        state={k: v.detach().cpu().clone() for k, v in ema.module.state_dict().items()})
        history.append(record)
        print("EPOCH", epoch, round(record["train_loss"], 4), round(scores["macro_f1"], 4),
              "inner", round(inner["log_loss"], 4), flush=True)
        torch.save(dict(model=model.state_dict(), ema=ema.module.state_dict(), optimizer=optimizer.state_dict(),
                        history=history, epoch=epoch, best=best), checkpoint)
        write_csv(args.output / "history.csv", history)
        if epoch - best["epoch"] >= config["patience"]:
            print("EARLY_STOP", epoch, "selected", best["epoch"], flush=True)
            break
        if epoch < config["epochs"] and (time.time() - started) / 60 > args.time_budget_minutes:
            print("PAUSED_FOR_RESUBMISSION", epoch, flush=True)
            return
    ema.module.load_state_dict(best["state"])
    probabilities, extents = predict(ema.module, val_loader, objective)
    result = dict(evaluate(y_val, probabilities), **stratified_recall(val, probabilities))
    extra = {}
    if objective == "hierarchical":
        threshold = tune_threshold(y_held, predict(ema.module, held_loader, objective)[0])
        decided = threshold_labels(probabilities, threshold)
        tuned = dict(from_confusion(confusion(y_val, decided)), **stratified_recall(val, np.eye(len(CLASSES))[decided]))
        result.update(damage_threshold=threshold, **{f"tuned_threshold_{k}": v for k, v in tuned.items()})
        extra = [dict(predicted_label_tuned_threshold=int(d)) for d in decided]
    else:
        known = np.array([r["extent_bin"] >= 0 for r in val])
        bins, guessed = np.array([r["extent_bin"] for r in val]), extents.argmax(1)
        result.update(extent_bin_accuracy=float((guessed[known] == bins[known]).mean()),
                      extent_bin_mean_absolute_error=float(np.abs(guessed[known] - bins[known]).mean()),
                      extent_bin_samples=int(known.sum()))
        extra = [dict(extent_bin_true=int(b), extent_bin_predicted=int(g)) for b, g in zip(bins, guessed)]
    reference = max(history, key=lambda h: h["val_ema_macro_f1"])
    result.update(selected_epoch=best["epoch"], epochs_run=len(history), best_epoch_for_reference=reference["epoch"],
                  best_epoch_macro_f1_for_reference=reference["val_ema_macro_f1"])
    write_json(args.output / "metrics.json", result)
    write_csv(args.output / "predictions.csv", [
        dict(sample_id=r["sample_id"], filename=r["filename"], farmer_unique_id=r["farmer_unique_id"],
             growth_stage=r["growth_stage"], extent=r["extent"], true_label=r["label"], predicted_label=int(p.argmax()),
             **{f"probability_{n}": float(v) for n, v in zip(CLASSES, p)}, **e)
        for r, p, e in zip(val, probabilities, extra)])
    torch.save(ema.module.state_dict(), args.output / "final_ema.pt")
    checkpoint.unlink()
    write_json(args.output / "data_audit.json", audit)
    write_json(args.output / "run_config.json", dict(
        config=config, input_size=list(size), mean=list(mean), std=list(std), git_commit=args.git_commit,
        config_sha256=sha256(args.config), assignments_sha256=sha256(args.assignments),
        parameters=sum(p.numel() for p in model.parameters()), python=platform.python_version(),
        torch=torch.__version__, timm=timm.__version__, device=torch.cuda.get_device_name(0),
        model_selection="EMA weights at the lowest inner held out log loss with patience stopping and no validation based selection",
        threshold_rule="Damage threshold chosen by macro F1 on the inner held out farmers and only then applied to validation"
        if objective == "hierarchical" else "Not used"))
    write_json(args.output / "experiment_summary.json", dict(status="completed", test_evaluations=0))
    print("RUN_COMPLETE", round(result["macro_f1"], 4), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name in ("config", "raw", "assignments", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--git-commit", required=True)
    parser.add_argument("--time-budget-minutes", type=float, default=215)
    main(parser.parse_args())
