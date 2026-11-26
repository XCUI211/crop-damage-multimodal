import argparse
import math
import os
import platform
import random
import time
from pathlib import Path

import numpy as np
import timm
import torch
from timm.optim import create_optimizer_v2
from timm.utils import ModelEmaV2
from torch import nn
from torch.utils.data import DataLoader

from ..data.cohort import CLASSES
from ..diagnostics.weather_models import inner_split
from ..io import read_json, sha256, write_csv, write_json
from ..metrics import evaluate
from .data import FieldImages, cohort_with_extent, input_size, stratified_recall, worker_init
from .models import create


def setup(seed):
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True, warn_only=True)


def lr_factor(step, total, warmup):
    if step < warmup:
        return (step + 1) / warmup
    return 0.5 * (1 + math.cos(math.pi * (step - warmup) / max(1, total - warmup)))


@torch.inference_mode()
def predict(model, loader):
    model.eval()
    blocks = []
    for images, _ in loader:
        with torch.autocast("cuda", dtype=torch.bfloat16):
            blocks.append(model(images.cuda(non_blocking=True)).float().softmax(1).cpu())
    return torch.cat(blocks).numpy()


def loader(rows, args, size, norm, config, augment, epoch=0):
    data = FieldImages(rows, args.raw, *size, *norm, augment=augment)
    return DataLoader(data, batch_size=config["batch_size"], shuffle=augment != "none", drop_last=augment != "none",
                      num_workers=config["workers"], worker_init_fn=worker_init, pin_memory=True,
                      generator=torch.Generator().manual_seed(config["seed"] * 1000 + epoch))


def main(args):
    config = read_json(args.config)
    setup(config["seed"])
    args.output.mkdir(parents=True, exist_ok=True)
    started, checkpoint = time.time(), args.output / "checkpoint.pt"
    rows, audit = cohort_with_extent(args.raw, args.assignments)
    train = [r for r in rows if r["split"] == "train"]
    val = [r for r in rows if r["split"] == "val"]
    held = []
    if config.get("inner_fraction"):
        fit, kept = inner_split(np.array([r["farmer_unique_id"] for r in train]), config["inner_fraction"], config["seed"])
        train, held = [train[i] for i in fit], [train[i] for i in kept]
        audit.update(inner_fit_images=len(train), inner_held_images=len(held),
                     inner_rule="Farmers of the training split held out for early stopping and never trained on")
    size = input_size(config["backbone"], config["width"], config["height"])
    model, mean, std = create(config["backbone"], len(CLASSES), config["drop_path"])
    model = model.cuda()
    optimizer = create_optimizer_v2(model, opt="adamw", lr=config["lr"], weight_decay=config["weight_decay"],
                                    layer_decay=config["layer_decay"])
    ema = ModelEmaV2(model, decay=config["ema_decay"])
    criterion = nn.CrossEntropyLoss(label_smoothing=config["label_smoothing"])
    steps_per_epoch = len(train) // config["batch_size"]
    total, warmup = config["epochs"] * steps_per_epoch, config["warmup_epochs"] * steps_per_epoch
    val_loader = loader(val, args, size, (mean, std), config, "none")
    y_val = np.array([r["label"] for r in val])
    held_loader = loader(held, args, size, (mean, std), config, "none") if held else None
    y_held = np.array([r["label"] for r in held])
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
        augment = "flip" if epoch > config["epochs"] - config["fixres_epochs"] else "full"
        model.train()
        total_loss, step = 0.0, (epoch - 1) * steps_per_epoch
        for images, labels in loader(train, args, size, (mean, std), config, augment, epoch):
            factor = lr_factor(step, total, warmup)
            for group in optimizer.param_groups:
                group["lr"] = config["lr"] * group.get("lr_scale", 1.0) * factor
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = criterion(model(images.cuda(non_blocking=True)), labels.cuda(non_blocking=True))
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            ema.update(model)
            total_loss, step = total_loss + loss.item(), step + 1
        scores = evaluate(y_val, predict(ema.module, val_loader))
        record = dict(epoch=epoch, augment=augment, train_loss=total_loss / steps_per_epoch, lr_factor=factor,
                      val_ema_macro_f1=scores["macro_f1"], val_ema_log_loss=scores["log_loss"],
                      val_ema_accuracy=scores["accuracy"], minutes=round((time.time() - started) / 60, 1))
        if held_loader:
            inner = evaluate(y_held, predict(ema.module, held_loader))
            record.update(inner_ema_macro_f1=inner["macro_f1"], inner_ema_log_loss=inner["log_loss"])
            if inner["log_loss"] < best["loss"]:
                best = dict(loss=inner["log_loss"], epoch=epoch,
                            state={k: v.detach().cpu().clone() for k, v in ema.module.state_dict().items()})
        history.append(record)
        print("EPOCH", epoch, augment, round(record["train_loss"], 4), round(scores["macro_f1"], 4),
              "inner", round(record.get("inner_ema_log_loss", 0), 4), flush=True)
        torch.save(dict(model=model.state_dict(), ema=ema.module.state_dict(), optimizer=optimizer.state_dict(),
                        history=history, epoch=epoch, best=best), checkpoint)
        write_csv(args.output / "history.csv", history)
        if held_loader and epoch - best["epoch"] >= config["patience"]:
            print("EARLY_STOP", epoch, "selected", best["epoch"], flush=True)
            break
        if epoch < config["epochs"] and (time.time() - started) / 60 > args.time_budget_minutes:
            print("PAUSED_FOR_RESUBMISSION", epoch, flush=True)
            return
    if held_loader:
        ema.module.load_state_dict(best["state"])
    probabilities = predict(ema.module, val_loader)
    result = dict(evaluate(y_val, probabilities), **stratified_recall(val, probabilities))
    reference = max(history, key=lambda h: h["val_ema_macro_f1"])
    result.update(selected_epoch=best["epoch"] if held_loader else config["epochs"], epochs_run=len(history),
                  best_epoch_for_reference=reference["epoch"],
                  best_epoch_macro_f1_for_reference=reference["val_ema_macro_f1"])
    write_json(args.output / "metrics.json", result)
    write_csv(args.output / "predictions.csv", [
        dict(sample_id=r["sample_id"], filename=r["filename"], farmer_unique_id=r["farmer_unique_id"],
             growth_stage=r["growth_stage"], extent=r["extent"], true_label=r["label"], predicted_label=int(p.argmax()),
             **{f"probability_{n}": float(v) for n, v in zip(CLASSES, p)}) for r, p in zip(val, probabilities)])
    torch.save(ema.module.state_dict(), args.output / "final_ema.pt")
    checkpoint.unlink()
    write_json(args.output / "data_audit.json", audit)
    write_json(args.output / "run_config.json", dict(
        config=config, input_size=list(size), mean=list(mean), std=list(std), git_commit=args.git_commit,
        config_sha256=sha256(args.config), assignments_sha256=sha256(args.assignments),
        parameters=sum(p.numel() for p in model.parameters()), python=platform.python_version(),
        torch=torch.__version__, timm=timm.__version__, device=torch.cuda.get_device_name(0),
        model_selection="EMA weights at the lowest inner held out log loss with patience stopping and no validation based selection"
        if held_loader else "Final EMA weights after the fixed schedule with no validation based epoch selection"))
    write_json(args.output / "experiment_summary.json", dict(status="completed", test_evaluations=0))
    print("RUN_COMPLETE", round(result["macro_f1"], 4), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name in ("config", "raw", "assignments", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--git-commit", required=True)
    parser.add_argument("--time-budget-minutes", type=float, default=215)
    main(parser.parse_args())
