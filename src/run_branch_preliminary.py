import argparse
import csv
import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from src.branch_fusion import BranchClassifier, MODALITIES, PROJECTION_DIMENSIONS
from src.preliminary_data import LABELS, METADATA, WEATHER_FEATURES, SAR_FEATURES, assert_allowed, apply_scaler, save_json, save_csv
from src.preliminary_mlp import set_seed
from src.evaluate import metrics_from_confusion


CONFIG = {"seeds": [42, 123, 2026], "learning_rate": 1e-3, "weight_decay": 1e-4,
          "batch_size": 128, "max_epochs": 30, "early_stopping_patience": 5,
          "dropout": 0.3, "num_workers": 0, "cpu_threads": 4, "summary_std_ddof": 1}
METRICS = ("accuracy", "macro_f1", "healthy_f1", "drought_f1", "weed_f1")


def read_table(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_prepared(source):
    paths = [source / "run_config.json", source / "comparison_table.csv"]
    record = json.loads(paths[0].read_text(encoding="utf-8"))
    assert record["status"] == "completed" and record["test_evaluations"] == 0
    for key in ("learning_rate", "weight_decay", "batch_size", "max_epochs", "early_stopping_patience", "dropout"):
        assert record[key] == CONFIG[key]
    rows, arrays = {}, {name: {} for name in ("image", "weather", "sar")}
    scalers = {}
    for kind, columns in (("weather", WEATHER_FEATURES), ("sar", SAR_FEATURES)):
        path = source / f"scaler_{kind}.json"
        paths.append(path)
        scaler = json.loads(path.read_text(encoding="utf-8"))
        assert scaler["fit_split"] == "train" and scaler["columns"] == columns
        scalers[kind] = scaler
    for split in ("train", "val"):
        manifest = source / f"matched_{split}_samples.csv"
        cache_path = source / f"image_features_{split}.npz"
        paths.extend([manifest, cache_path])
        rows[split] = read_table(manifest)
        assert_allowed(rows[split], split)
        with np.load(cache_path, allow_pickle=False) as cache:
            for field in METADATA:
                assert cache[field].tolist() == [r[field] for r in rows[split]]
            features = cache["features"].copy()
        assert features.shape == (len(rows[split]), 2048) and np.isfinite(features).all()
        arrays["image"][split] = features.astype(np.float32)
        for kind, prefix, columns in (("weather", "weather_pivot", WEATHER_FEATURES), ("sar", "sar_prepared", SAR_FEATURES)):
            path = source / f"{prefix}_{split}.csv"
            paths.append(path)
            table = read_table(path)
            assert_allowed(table, split)
            indexed = {r["filename"]: r for r in table}
            raw = []
            for row in rows[split]:
                source_row = indexed[row["filename"]]
                assert all(source_row[field] == row[field] for field in METADATA)
                raw.append([float(source_row[c]) for c in columns])
            raw = np.asarray(raw, dtype=np.float64)
            if split == "train":
                assert scalers[kind]["fit_samples"] == len(rows[split])
                assert np.allclose(raw.mean(0), scalers[kind]["mean"])
                assert np.allclose(raw.std(0), scalers[kind]["std"])
            arrays[kind][split] = apply_scaler(raw, scalers[kind])
    names = [r["filename"] for split in rows for r in rows[split]]
    assert len(names) == len(set(names))
    assert not ({r["farmer_unique_id"] for r in rows["train"]} & {r["farmer_unique_id"] for r in rows["val"]})
    hashes = {p.name: digest(p) for p in paths}
    return rows, arrays, record, hashes


def make_loaders(name, arrays, rows, seed):
    loaders = {}
    for split in ("train", "val"):
        assert_allowed(rows[split], split)
        tensors = [torch.from_numpy(arrays[modality][split]) for modality in MODALITIES[name]]
        assert all(tensor.shape[0] == len(rows[split]) and torch.isfinite(tensor).all() for tensor in tensors)
        labels = torch.tensor([LABELS[r["target_class"]] for r in rows[split]], dtype=torch.long)
        dataset = TensorDataset(*tensors, labels)
        loaders[split] = DataLoader(dataset, batch_size=CONFIG["batch_size"], shuffle=split == "train",
                                   num_workers=CONFIG["num_workers"], drop_last=False,
                                   generator=torch.Generator().manual_seed(seed))
    return loaders


@torch.inference_mode()
def validate(model, loader, device):
    model.eval()
    probabilities, targets = [], []
    loss_sum = 0.0
    for *features, labels in loader:
        logits = model(*(value.to(device) for value in features))
        loss_sum += nn.functional.cross_entropy(logits, labels.to(device), reduction="sum").item()
        probabilities.append(logits.softmax(1).cpu())
        targets.append(labels)
    probabilities, targets = torch.cat(probabilities), torch.cat(targets)
    predicted = probabilities.argmax(1)
    confusion = torch.bincount(targets * 3 + predicted, minlength=9).reshape(3, 3)
    metrics = metrics_from_confusion(confusion)
    metrics["loss"] = loss_sum / len(targets)
    return metrics, probabilities, targets, predicted


def train_one(name, seed, arrays, rows, output, device, dimensions):
    run = output / name / f"seed_{seed}"
    run.mkdir(parents=True, exist_ok=False)
    set_seed(seed)
    model = BranchClassifier(name, dimensions, CONFIG["dropout"]).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=CONFIG["learning_rate"], weight_decay=CONFIG["weight_decay"])
    loaders = make_loaders(name, arrays, rows, seed)
    best, stale, history = -1.0, 0, []
    for epoch in range(1, CONFIG["max_epochs"] + 1):
        model.train()
        loss_sum = 0.0
        for *features, labels in loaders["train"]:
            optimizer.zero_grad(set_to_none=True)
            logits = model(*(value.to(device) for value in features))
            loss = nn.functional.cross_entropy(logits, labels.to(device))
            assert torch.isfinite(loss)
            loss.backward()
            optimizer.step()
            loss_sum += loss.item() * len(labels)
        metrics, _, _, _ = validate(model, loaders["val"], device)
        entry = {"epoch": epoch, "train_loss": loss_sum / len(rows["train"]), "validation_loss": metrics["loss"],
                 "validation_accuracy": metrics["accuracy"], "validation_macro_f1": metrics["macro_f1"]}
        history.append(entry)
        save_csv(run / "history.csv", list(entry), history)
        if metrics["macro_f1"] > best:
            best, stale = metrics["macro_f1"], 0
            torch.save({"model_state_dict": model.state_dict(), "model": name, "seed": seed,
                        "input_dimensions": dimensions, "projection_dimensions": PROJECTION_DIMENSIONS,
                        "config": CONFIG, "label_mapping": LABELS, "best_epoch": epoch,
                        "best_validation_macro_f1": best}, run / "best_model.pt")
        else:
            stale += 1
        print(f"BRANCH {name} seed {seed} epoch {epoch} macro_f1 {metrics['macro_f1']:.6f} best {best:.6f} stale {stale}", flush=True)
        if stale >= CONFIG["early_stopping_patience"]:
            break
    checkpoint = torch.load(run / "best_model.pt", map_location=device, weights_only=True)
    model.load_state_dict(checkpoint["model_state_dict"])
    metrics, probabilities, targets, predicted = validate(model, loaders["val"], device)
    assert abs(metrics["macro_f1"] - best) < 1e-12
    save_json(run / "validation_metrics.json", metrics)
    predictions = []
    for row, truth, prediction, probs in zip(rows["val"], targets.tolist(), predicted.tolist(), probabilities.tolist()):
        predictions.append({"filename": row["filename"], "farmer_unique_id": row["farmer_unique_id"], "split": "val",
                            "true_label": truth, "predicted_label": prediction,
                            **{f"probability_{label}": probs[index] for label, index in LABELS.items()}})
    save_csv(run / "validation_predictions.csv", list(predictions[0]), predictions)
    with (run / "validation_confusion_matrix.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["true_class_predicted_columns"] + list(LABELS))
        for label, counts in zip(LABELS, metrics["confusion_matrix"]):
            writer.writerow([label] + counts)
    result = {"model": name, "seed": seed, "accuracy": metrics["accuracy"], "macro_f1": metrics["macro_f1"],
              **{f"{label}_f1": metrics["per_class"][label]["f1"] for label in LABELS},
              "best_epoch": checkpoint["best_epoch"], "epochs_run": len(history),
              "train_samples": len(rows["train"]), "validation_samples": len(rows["val"]),
              "trainable_parameters": sum(p.numel() for p in model.parameters())}
    save_json(run / "run_result.json", result)
    return result


def summarize(results):
    summary = []
    for name in MODALITIES:
        selected = [r for r in results if r["model"] == name]
        assert sorted(r["seed"] for r in selected) == sorted(CONFIG["seeds"])
        row = {"model": name, "seeds": len(selected)}
        for metric in METRICS:
            values = np.asarray([r[metric] for r in selected])
            row[metric + "_mean"] = float(values.mean())
            row[metric + "_std"] = float(values.std(ddof=CONFIG["summary_std_ddof"]))
        summary.append(row)
    return summary


def save_comparisons(source, output, results, summary):
    prior = {r["model"]: r for r in read_table(source / "comparison_table.csv")}
    comparisons = []
    for average in summary:
        name = average["model"]
        seed42 = next(r for r in results if r["model"] == name and r["seed"] == 42)
        row = {"model": name, "previous_seeds": "42", "branch_seeds": "42 123 2026"}
        for metric in METRICS:
            old = float(prior[name][metric])
            row[metric + "_naive_seed42"] = old
            row[metric + "_branch_seed42"] = seed42[metric]
            row[metric + "_delta_seed42"] = seed42[metric] - old
            row[metric + "_branch_mean"] = average[metric + "_mean"]
            row[metric + "_branch_std"] = average[metric + "_std"]
            row[metric + "_branch_mean_minus_naive_seed42"] = average[metric + "_mean"] - old
        comparisons.append(row)
    save_csv(output / "comparison_with_naive.csv", list(comparisons[0]), comparisons)
    paired = []
    for seed in CONFIG["seeds"]:
        reference = next(r for r in results if r["model"] == "matched_image_only" and r["seed"] == seed)
        for r in results:
            if r["seed"] == seed and r["model"] != "matched_image_only":
                paired.append({"model": r["model"], "seed": seed, **{f"delta_{m}": r[m] - reference[m] for m in METRICS}})
    save_csv(output / "paired_deltas_vs_branch_m1.csv", list(paired[0]), paired)
    lines = ["# Modality branch validation comparison", "",
             "Only cached training and validation data were used and no ResNet feature extraction was performed.",
             "All runs reuse the same matched samples and the original training fitted weather and SAR scalers.",
             "", "## Three seed summary", "", "Values are mean plus or minus sample standard deviation with ddof equal to one.", "",
             "| Model | Accuracy | Macro F1 | Healthy F1 | Drought F1 | Weed F1 |",
             "|---|---:|---:|---:|---:|---:|"]
    for row in summary:
        values = [f"{row[m + '_mean']:.6f} +/- {row[m + '_std']:.6f}" for m in METRICS]
        lines.append("| " + row["model"] + " | " + " | ".join(values) + " |")
    lines += ["", "## Per seed validation results", "", "| Model | Seed | Accuracy | Macro F1 | Healthy F1 | Drought F1 | Weed F1 | Best epoch |",
              "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for row in results:
        lines.append(f"| {row['model']} | {row['seed']} | " + " | ".join(f"{row[m]:.6f}" for m in METRICS) + f" | {row['best_epoch']} |")
    lines += ["", "## Previous naive architecture comparison", "", "The previous experiments have seed forty two only and are not a three seed baseline.", "",
              "| Model | Naive Macro F1 seed 42 | Branch Macro F1 seed 42 | Same seed delta | Branch Macro F1 mean |",
              "|---|---:|---:|---:|---:|"]
    for row in comparisons:
        lines.append(f"| {row['model']} | {row['macro_f1_naive_seed42']:.6f} | {row['macro_f1_branch_seed42']:.6f} | {row['macro_f1_delta_seed42']:+.6f} | {row['macro_f1_branch_mean']:.6f} |")
    lines += ["", "## Scope and limitations", "",
              "The branch model also changes layer widths normalization and classifier capacity compared with the old naive MLP so differences cannot be attributed to projection alone.",
              "The new image only baseline shares its image encoder and head structure with the new multimodal models.",
              "Three seeds measure variability across these runs and do not establish statistical significance.",
              "Both the frozen ResNet checkpoint and the classifiers have been selected using this validation set so this remains exploratory validation evidence.",
              "No additional models hyperparameter searches or test evaluations were run.", ""]
    (output / "validation_summary.md").write_text("\n".join(lines), encoding="utf-8")


def main(args):
    source, output = args.source.resolve(), args.output.resolve()
    assert source != output and not output.is_relative_to(source)
    output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(CONFIG["cpu_threads"])
    rows, arrays, previous, hashes = load_prepared(source)
    dimensions = {name: arrays[name]["train"].shape[1] for name in arrays}
    assert dimensions == {"image": 2048, "weather": 20, "sar": len(SAR_FEATURES)}
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    record = {"experiment_name": "modality specific branch MLP", "timestamp": datetime.now(timezone.utc).isoformat(),
              **CONFIG, "feature_source": args.source.as_posix(), "source_hashes": hashes,
              "input_dimensions": dimensions, "projection_dimensions": PROJECTION_DIMENSIONS,
              "encoder": "Linear ReLU LayerNorm Dropout", "classifier": "Linear128 ReLU Dropout Linear3",
              "label_mapping": LABELS, "train_samples": len(rows["train"]), "validation_samples": len(rows["val"]),
              "sample_exclusions": 0, "optimizer": "AdamW", "loss": "unweighted CrossEntropyLoss",
              "checkpoint_selection": "validation macro F1 only", "backbone_frozen": True,
              "feature_extractions_this_run": 0, "scalers_refitted": False, "device": str(device),
              "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
              "torch_version": str(torch.__version__), "rainfall_unit": previous["rainfall_unit"],
              "temperature_unit": previous["temperature_unit"], "test_evaluations": 0, "test_data_accessed": False,
              "status": "running"}
    save_json(output / "run_config.json", record)
    for split in rows:
        save_csv(output / f"matched_{split}_samples.csv", list(rows[split][0]), rows[split])
    results = []
    for name in MODALITIES:
        for seed in CONFIG["seeds"]:
            result = train_one(name, seed, arrays, rows, output, device, dimensions)
            results.append(result)
            save_csv(output / "per_seed_results.csv", list(result), results)
    summary = summarize(results)
    save_csv(output / "summary_mean_std.csv", list(summary[0]), summary)
    save_comparisons(source, output, results, summary)
    assert all(digest(source / name) == value for name, value in hashes.items())
    record.update(status="completed", completed_runs=len(results), previous_source_files_unchanged=True)
    save_json(output / "run_config.json", record)
    print("BRANCH_SUMMARY " + json.dumps(summary), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Three seed validation only branch fusion comparison using cached features")
    parser.add_argument("--source", type=Path, default=Path("results/mlp_multimodal_preliminary"))
    parser.add_argument("--output", type=Path, default=Path("results/mlp_multimodal_branches"))
    main(parser.parse_args())
