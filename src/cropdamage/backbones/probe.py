import argparse
import platform
import time
from pathlib import Path

import numpy as np
import timm
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader

from ..data.cohort import CLASSES
from ..diagnostics.weather_models import inner_split
from ..io import read_json, sha256, write_csv, write_json
from ..metrics import evaluate
from ..rng import deterministic
from .data import FieldImages, cohort_with_extent, input_size, stratified_recall, worker_init
from .models import create, embed


@torch.inference_mode()
def extract(model, rows, raw, width, height, mean, std, config):
    loader = DataLoader(FieldImages(rows, raw, width, height, mean, std), batch_size=config["batch_size"],
                        num_workers=config["workers"], worker_init_fn=worker_init)
    model = model.cuda().eval()
    blocks = []
    for images, _ in loader:
        with torch.autocast("cuda", dtype=torch.bfloat16):
            blocks.append(embed(model, images.cuda(non_blocking=True)).float().cpu())
    return torch.cat(blocks).numpy()


def linear_head(x_train, y_train, x_val, farmers, config):
    scaler = StandardScaler().fit(x_train)
    x_train, x_val = scaler.transform(x_train), scaler.transform(x_val)
    fit, held = inner_split(farmers, config["inner_fraction"], config["seed"])
    scores = {}
    for c in config["c_grid"]:
        model = LogisticRegression(C=c, max_iter=3000).fit(x_train[fit], y_train[fit])
        scores[c] = log_loss(y_train[held], model.predict_proba(x_train[held]), labels=[0, 1, 2])
    best = min(scores, key=scores.get)
    model = LogisticRegression(C=best, max_iter=3000).fit(x_train, y_train)
    return model.predict_proba(x_val), best, scores


def main(args):
    config = read_json(args.config)
    deterministic()
    args.output.mkdir(parents=True, exist_ok=False)
    rows, audit = cohort_with_extent(args.raw, args.assignments)
    train = [r for r in rows if r["split"] == "train"]
    val = [r for r in rows if r["split"] == "val"]
    y_train = np.array([r["label"] for r in train])
    y_val = np.array([r["label"] for r in val])
    farmers = np.array([r["farmer_unique_id"] for r in train])
    results = []
    for key in config["backbones"]:
        started = time.time()
        width, height = input_size(key, config["width"], config["height"])
        model, mean, std = create(key, historical_path=args.historical_backbone)
        x_train = extract(model, train, args.raw, width, height, mean, std, config)
        x_val = extract(model, val, args.raw, width, height, mean, std, config)
        probabilities, c, scores = linear_head(x_train, y_train, x_val, farmers, config)
        result = dict(backbone=key, timm=getattr(model, "pretrained_cfg", {}).get("hf_hub_id", "historical checkpoint"),
                      width=width, height=height, feature_dim=x_train.shape[1], c=c,
                      inner_log_loss=scores[c], minutes=round((time.time() - started) / 60, 1))
        result.update(evaluate(y_val, probabilities))
        result.update(stratified_recall(val, probabilities))
        results.append(result)
        write_csv(args.output / "probe_results.csv", results)
        predictions = [dict(sample_id=r["sample_id"], filename=r["filename"], farmer_unique_id=r["farmer_unique_id"],
                            growth_stage=r["growth_stage"], extent=r["extent"], true_label=r["label"],
                            predicted_label=int(p.argmax()), **{f"probability_{n}": float(v) for n, v in zip(CLASSES, p)})
                       for r, p in zip(val, probabilities)]
        write_csv(args.output / f"predictions_{key}.csv", predictions)
        print("PROBE", key, round(result["macro_f1"], 4), round(result["log_loss"], 4), result["minutes"], flush=True)
        del model
        torch.cuda.empty_cache()
    write_json(args.output / "data_audit.json", audit)
    write_json(args.output / "run_config.json", dict(
        config=config, git_commit=args.git_commit, config_sha256=sha256(args.config),
        assignments_sha256=sha256(args.assignments), python=platform.python_version(), torch=torch.__version__,
        timm=timm.__version__, device=torch.cuda.get_device_name(0)))
    write_json(args.output / "experiment_summary.json", dict(status="completed", test_evaluations=0))
    print("RUN_COMPLETE", args.output, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name in ("config", "raw", "assignments", "historical_backbone", "output"):
        parser.add_argument("--" + name.replace("_", "-"), dest=name, type=Path, required=True)
    parser.add_argument("--git-commit", required=True)
    main(parser.parse_args())
