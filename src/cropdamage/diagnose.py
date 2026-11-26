import argparse
import platform
from pathlib import Path

import numpy as np
import sklearn
import torch

from .data.cohort import read_cohort
from .diagnostics import weather_models
from .diagnostics.environment import environment_tables
from .diagnostics.stacking import comparisons, stack_all
from .features.images import load_cache
from .io import read_json, sha256, write_csv, write_json
from .metrics import evaluate
from .models import c_outputs, load_c_head
from .rng import deterministic

KINDS = dict(summary_logistic=weather_models.summary_logistic, summary_gbdt=weather_models.summary_gbdt,
             rocket_logistic=weather_models.rocket_logistic, sequence_lstm=weather_models.sequence_lstm)


def tercile_labels(values, train):
    edges = np.quantile(values[train], [1 / 3, 2 / 3])
    return np.digitize(values, edges)


def weather_inputs(sequences, tables, seed):
    return dict(summary=tables["summary"], sequence=sequences,
                sequence_day_shuffled=weather_models.shuffle_days(sequences, seed))


def fit_weather(spec, inputs, y, train, val, classes, config, farmers):
    x = inputs[spec["input"]]
    probabilities, details = KINDS[spec["kind"]](x[train], y[train], x[val], classes, config["weather"],
                                                 farmers=farmers[train], seed=config["seed"])
    return probabilities, details


def main(args):
    config = read_json(args.config)
    deterministic()
    args.output.mkdir(parents=True, exist_ok=False)
    rows, audit = read_cohort(args.raw, args.assignments, ("train", "val"))
    train = np.array([r["split"] == "train" for r in rows])
    val = ~train
    y = np.array([r["label"] for r in rows])
    farmers = np.array([r["farmer_unique_id"] for r in rows])
    sequences, tables, environment_report = environment_tables(rows, args.raw, config["environment"])
    manifest = read_json(args.features / "manifest.json")
    val_rows = [r for r in rows if r["split"] == "val"]
    _, logits = c_outputs(load_c_head(args.c_head), load_cache(args.features / manifest["caches"]["val"]["file"], val_rows))
    image_logits = logits.numpy().astype(np.float64)
    image_probabilities = logits.softmax(1).numpy()
    inputs = weather_inputs(sequences, tables, config["seed"])
    weather_records, environment_sets, details = [], {}, {}
    for spec in config["weather_models"]:
        probabilities, details[spec["name"]] = fit_weather(spec, inputs, y, train, val, 3, config, farmers)
        weather_records.append(dict(model=spec["name"], input=spec["input"], kind=spec["kind"], **evaluate(y[val], probabilities)))
        environment_sets[f"weather_{spec['name']}"] = np.log(np.clip(probabilities, 1e-6, 1.0))
        print("WEATHER", spec["name"], round(weather_records[-1]["macro_f1"], 4), flush=True)
    write_csv(args.output / "weather_only_validation.csv", weather_records)
    month = np.array([int(r["date"][5:7]) for r in rows])
    months = sorted(set(month.tolist()))
    targets = dict(capture_month=np.array([months.index(m) for m in month]),
                   tamsat_rain_30d_tercile=tercile_labels(tables["summary"][:, config["environment"]["control_rain_column"]], train))
    control_records = []
    for target, labels in targets.items():
        classes = int(labels.max()) + 1
        majority = float((labels[val] == np.bincount(labels[train]).argmax()).mean())
        for spec in config["positive_controls"]:
            x = inputs[spec["input"]]
            probabilities, info = KINDS[spec["kind"]](x[train], labels[train], x[val], classes, config["weather"],
                                                      farmers=farmers[train], seed=config["seed"])
            control_records.append(dict(target=target, model=spec["name"], classes=classes, majority_accuracy=majority,
                                        accuracy=float((probabilities.argmax(1) == labels[val]).mean())))
            print("CONTROL", target, spec["name"], round(control_records[-1]["accuracy"], 4), flush=True)
    write_csv(args.output / "positive_controls.csv", control_records)
    for name in config["stacking"]["direct_sets"]:
        environment_sets[name] = tables[name][val]
    predictions, stack_records = stack_all(image_logits, environment_sets, y[val], farmers[val], config["stacking"])
    write_csv(args.output / "stacking_scores.csv", stack_records)
    comparison_rows, low_count = comparisons(predictions, y[val], farmers[val], image_probabilities, config["stacking"])
    write_csv(args.output / "stacking_comparisons.csv", comparison_rows)
    np.savez(args.output / "validation_predictions.npz", sample_id=np.array([r["sample_id"] for r in val_rows]),
             label=y[val], image_probabilities=image_probabilities,
             **{"__".join(k): v for k, v in predictions.items()})
    write_json(args.output / "data_audit.json", dict(cohort=audit, environment=environment_report,
                                                     low_confidence_samples=low_count))
    write_json(args.output / "model_details.json", details)
    write_json(args.output / "run_config.json", dict(
        config=config, git_commit=args.git_commit, config_sha256=sha256(args.config), feature_manifest=manifest,
        c_head_sha256=sha256(args.c_head), assignments_sha256=sha256(args.assignments), python=platform.python_version(),
        torch=torch.__version__, sklearn=sklearn.__version__, numpy=np.__version__,
        device=torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"))
    write_json(args.output / "experiment_summary.json", dict(status="completed", test_evaluations=0))
    print("RUN_COMPLETE", args.output, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name in ("config", "raw", "assignments", "features", "c_head", "output"):
        parser.add_argument("--" + name.replace("_", "-"), dest=name, type=Path, required=True)
    parser.add_argument("--git-commit", required=True)
    main(parser.parse_args())
