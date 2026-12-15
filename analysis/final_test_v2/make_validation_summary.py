import argparse
import csv
import json
from pathlib import Path

import numpy as np

SEEDS = (42, 123, 2024, 3407, 9999)


def metric_files(results):
    groups = {
        "DINOv2": [(results / f"finetune_dinov2_512_es_seed{s}" / "metrics.json", "log_loss") for s in SEEDS],
        "ResNet50_ES": [(results / f"finetune_resnet50_512_es_seed{s}" / "metrics.json", "log_loss") for s in SEEDS],
        "FiLM_F1": [(results / f"film_f1_seed{s}_20261130_run1" / "F1" / "validation_metrics.json", "loss") for s in SEEDS],
        "FiLM_Fprime": [(results / f"film_f1_seed{s}_20261130_run1" / "F_prime" / "validation_metrics.json", "loss") for s in SEEDS],
    }
    return groups


def main(args):
    rows = []
    with args.existing.open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            if row["metric"] in ("macro_f1", "loss"):
                rows.append(dict(model=row["model"], metric=row["metric"], validation_mean=row["validation_mean"]))
    for group, files in metric_files(args.results).items():
        scores = [json.loads(path.read_text()) for path, _ in files]
        rows.append(dict(model=group, metric="macro_f1", validation_mean=float(np.mean([s["macro_f1"] for s in scores]))))
        rows.append(dict(model=group, metric="loss", validation_mean=float(np.mean([s[files[0][1]] for s in scores]))))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["model", "metric", "validation_mean"])
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name in ("existing", "results", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    main(parser.parse_args())
