import argparse
import json
import os
from datetime import datetime, timezone
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from src.preliminary_data import LABELS, METADATA, assert_allowed, save_csv, save_json
from src.preliminary_mlp import set_seed
from src.run_branch_preliminary import load_prepared, read_table, digest, validate, METRICS


CONFIG = {"seeds": [42, 123, 2026], "linear_learning_rates": [1e-3, 3e-4, 1e-4],
          "residual_learning_rate": 1e-3, "weight_decay": 1e-4, "batch_size": 128,
          "max_epochs": 30, "early_stopping_patience": 5, "dropout": 0.3,
          "num_workers": 0, "cpu_threads": 4, "std_ddof": 1, "original_logit_batch_size": 64}


class ResidualLogits(nn.Module):
    def __init__(self, environment_dimension, dropout=0.3):
        super().__init__()
        self.environment = nn.Sequential(nn.Linear(environment_dimension, 32), nn.ReLU(),
                                         nn.Dropout(dropout), nn.Linear(32, 3))
        # A zero correction exactly preserves the frozen image logits at initialization
        nn.init.zeros_(self.environment[-1].weight)
        nn.init.zeros_(self.environment[-1].bias)

    def forward(self, image_logits, environment):
        return image_logits + self.environment(environment)


def improves(candidate, best):
    # Equal scores retain the earlier checkpoint including the initial frozen baseline
    return candidate > best


@torch.inference_mode()
def frozen_logits(arrays, rows, checkpoint_path, original_predictions_path, source_record, output, device):
    checkpoint_hash = digest(checkpoint_path)
    assert checkpoint_hash == source_record["checkpoint_sha256"]
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    assert checkpoint["label_mapping"] == LABELS
    fc = nn.Linear(2048, 3)
    fc.load_state_dict({"weight": checkpoint["model_state_dict"]["fc.weight"],
                        "bias": checkpoint["model_state_dict"]["fc.bias"]}, strict=True)
    fc.requires_grad_(False)
    fc.eval().to(device)
    initial = {key: value.clone() for key, value in fc.state_dict().items()}
    logits = {}
    for split in ("train", "val"):
        assert_allowed(rows[split], split)
        features = torch.from_numpy(arrays["image"][split])
        chunks = []
        for batch in features.split(CONFIG["original_logit_batch_size"]):
            # Match the original classifier inference precision and batch size
            with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
                chunks.append(fc(batch.to(device)).float().cpu())
        logits[split] = torch.cat(chunks).numpy()
        assert logits[split].shape == (len(rows[split]), 3) and np.isfinite(logits[split]).all()
        metadata = {field: np.asarray([r[field] for r in rows[split]], dtype=str) for field in METADATA}
        np.savez(output / f"frozen_image_logits_{split}.npz", logits=logits[split], **metadata)
    assert all(torch.equal(value, initial[key]) for key, value in fc.state_dict().items())
    old = read_table(original_predictions_path)
    assert all(r["split"] in {"val", "validation"} for r in old)
    assert len(old) == len({r["filename"] for r in old})
    indexed = {r["filename"]: r for r in old}
    assert set(indexed) == {r["filename"] for r in rows["val"]}
    predicted = logits["val"].argmax(1)
    for row, prediction in zip(rows["val"], predicted):
        original = indexed[row["filename"]]
        assert int(original["true_label"]) == LABELS[row["target_class"]]
        assert int(original["predicted_label"]) == prediction, "Original prediction mismatch"
    assert digest(checkpoint_path) == checkpoint_hash
    return logits, checkpoint_hash


def make_loaders(inputs, rows, seed):
    result = {}
    for split in ("train", "val"):
        assert_allowed(rows[split], split)
        tensors = [torch.from_numpy(array) for array in inputs[split]]
        assert all(t.shape[0] == len(rows[split]) and torch.isfinite(t).all() for t in tensors)
        labels = torch.tensor([LABELS[r["target_class"]] for r in rows[split]], dtype=torch.long)
        dataset = TensorDataset(*tensors, labels)
        result[split] = DataLoader(dataset, batch_size=CONFIG["batch_size"], shuffle=split == "train",
                                   num_workers=0, generator=torch.Generator().manual_seed(seed))
        if split == "train":
            result["train_eval"] = DataLoader(dataset, batch_size=CONFIG["batch_size"], shuffle=False,
                                              num_workers=0, generator=torch.Generator().manual_seed(seed))
    return result


def history_row(epoch, training, validation, optimization_loss=None):
    return {"epoch": epoch, "train_loss": training["loss"], "validation_loss": validation["loss"],
            "train_macro_f1": training["macro_f1"], "validation_macro_f1": validation["macro_f1"],
            "train_accuracy": training["accuracy"], "validation_accuracy": validation["accuracy"],
            "optimization_loss": optimization_loss}


def save_outputs(run, metrics, probabilities, targets, predicted, rows):
    save_json(run / "validation_metrics.json", metrics)
    predictions = []
    for row, truth, prediction, probs in zip(rows, targets.tolist(), predicted.tolist(), probabilities.tolist()):
        predictions.append({"filename": row["filename"], "farmer_unique_id": row["farmer_unique_id"],
                            "split": "val", "true_label": truth, "predicted_label": prediction,
                            **{f"probability_{label}": probs[i] for label, i in LABELS.items()}})
    save_csv(run / "validation_predictions.csv", list(predictions[0]), predictions)
    matrix_rows = [{"true_class": label, **dict(zip(LABELS, counts))}
                   for label, counts in zip(LABELS, metrics["confusion_matrix"])]
    save_csv(run / "validation_confusion_matrix.csv", ["true_class"] + list(LABELS), matrix_rows)


def run_one(name, learning_rate, seed, inputs, rows, baseline, output, device, input_hashes):
    run = output / name / f"lr_{learning_rate:g}" / f"seed_{seed}"
    run.mkdir(parents=True, exist_ok=False)
    set_seed(seed)
    if name == "linear_probe":
        model = nn.Linear(2048, 3)
    else:
        model = ResidualLogits(inputs["train"][1].shape[1], CONFIG["dropout"])
    model.to(device)
    loaders = make_loaders(inputs, rows, seed)
    training, _, _, _ = validate(model, loaders["train_eval"], device)
    validation, _, _, _ = validate(model, loaders["val"], device)
    if name != "linear_probe":
        assert validation["confusion_matrix"] == baseline["confusion_matrix"]
        assert validation["macro_f1"] == baseline["macro_f1"]
        model.eval()
        with torch.no_grad():
            for split in ("train", "val"):
                for image, environment, _ in loaders[split]:
                    image = image.to(device)
                    assert torch.equal(model(image, environment.to(device)), image)
    history = [history_row(0, training, validation)]
    best, best_epoch, stale = validation["macro_f1"], 0, 0
    def save_checkpoint(epoch, score):
        torch.save({"model": name, "model_state_dict": model.state_dict(), "seed": seed,
                    "learning_rate": learning_rate, "config": CONFIG, "best_epoch": epoch,
                    "best_validation_macro_f1": score, "label_mapping": LABELS,
                    "environment_dimension": None if name == "linear_probe" else inputs["train"][1].shape[1],
                    "input_hashes": input_hashes}, run / "best_model.pt")
    save_checkpoint(0, best)
    save_csv(run / "history.csv", list(history[0]), history)
    print(f"FOLLOWUP {name} lr {learning_rate} seed {seed} epoch 0 macro_f1 {best:.6f}", flush=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=CONFIG["weight_decay"])
    for epoch in range(1, CONFIG["max_epochs"] + 1):
        model.train()
        total = 0.0
        for *features, labels in loaders["train"]:
            optimizer.zero_grad(set_to_none=True)
            predictions = model(*(value.to(device) for value in features))
            loss = nn.functional.cross_entropy(predictions, labels.to(device))
            assert torch.isfinite(loss)
            loss.backward()
            optimizer.step()
            total += loss.item() * len(labels)
        training, _, _, _ = validate(model, loaders["train_eval"], device)
        validation, _, _, _ = validate(model, loaders["val"], device)
        history.append(history_row(epoch, training, validation, total / len(rows["train"])))
        save_csv(run / "history.csv", list(history[0]), history)
        if improves(validation["macro_f1"], best):
            best, best_epoch, stale = validation["macro_f1"], epoch, 0
            save_checkpoint(epoch, best)
        else:
            stale += 1
        print(f"FOLLOWUP {name} lr {learning_rate} seed {seed} epoch {epoch} macro_f1 {validation['macro_f1']:.6f} best {best:.6f}", flush=True)
        if stale >= CONFIG["early_stopping_patience"]:
            break
    checkpoint = torch.load(run / "best_model.pt", map_location=device, weights_only=True)
    model.load_state_dict(checkpoint["model_state_dict"])
    metrics, probabilities, targets, predicted = validate(model, loaders["val"], device)
    assert metrics["macro_f1"] == best
    save_outputs(run, metrics, probabilities, targets, predicted, rows["val"])
    result = {"model": name, "learning_rate": learning_rate, "seed": seed, "accuracy": metrics["accuracy"],
              "macro_f1": metrics["macro_f1"], **{f"{label}_f1": metrics["per_class"][label]["f1"] for label in LABELS},
              "best_epoch": best_epoch, "epochs_run": len(history) - 1,
              "epoch0_macro_f1": history[0]["validation_macro_f1"],
              "delta_macro_f1_vs_original": best - baseline["macro_f1"],
              "train_samples": len(rows["train"]), "validation_samples": len(rows["val"])}
    save_json(run / "run_result.json", result)
    return result


def summarize(results, baseline):
    summary = []
    for name, lr in dict.fromkeys((r["model"], r["learning_rate"]) for r in results):
        selected = [r for r in results if (r["model"], r["learning_rate"]) == (name, lr)]
        assert sorted(r["seed"] for r in selected) == sorted(CONFIG["seeds"])
        row = {"model": name, "learning_rate": lr, "seed_count": len(selected)}
        for metric in METRICS:
            values = np.asarray([r[metric] for r in selected])
            row[metric + "_mean"] = float(values.mean())
            row[metric + "_std"] = float(values.std(ddof=1))
        row["delta_macro_f1_vs_original"] = row["macro_f1_mean"] - baseline["macro_f1"]
        row["best_epoch_zero_count"] = sum(r["best_epoch"] == 0 for r in selected)
        summary.append(row)
    return summary


def main(args):
    source, output = args.source.resolve(), args.output.resolve()
    assert source != output and not output.is_relative_to(source)
    output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(CONFIG["cpu_threads"])
    set_seed(42)
    rows, arrays, previous, hashes = load_prepared(source)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    baseline_path = source / "original_image_only_baseline.json"
    baseline = json.loads(baseline_path.read_text(encoding="utf-8"))["validation_metrics"]
    baseline_hash = digest(baseline_path)
    predictions_hash = digest(args.original_predictions)
    logits, checkpoint_hash = frozen_logits(arrays, rows, args.checkpoint, args.original_predictions, previous, output, device)
    record = {"experiment_name": "classifier head diagnostics linear probe and residual logits", **CONFIG,
              "timestamp": datetime.now(timezone.utc).isoformat(), "feature_source": args.source.as_posix(),
              "source_hashes": hashes, "checkpoint_source": args.checkpoint.as_posix(), "checkpoint_sha256": checkpoint_hash,
              "original_validation_predictions_source": args.original_predictions.as_posix(),
              "original_validation_predictions_sha256": predictions_hash,
              "original_validation_metrics": baseline, "label_mapping": LABELS,
              "train_samples": len(rows["train"]), "validation_samples": len(rows["val"]),
              "optimizer": "AdamW", "loss": "unweighted CrossEntropyLoss as in the previous MLP experiments",
              "linear_initialization": "Fresh seeded initialization for a single Linear2048to3 layer",
              "residual_architecture": "Environment Linear32 ReLU Dropout Linear3 with final weights and bias initially zero",
              "residual_initialization_check": "Exact original validation predictions and zero correction logits checked before training",
              "epoch_zero_is_candidate": True, "tie_policy": "Keep earlier checkpoint on equal validation macro F1",
              "training_metric_definition": "Full training set in evaluation mode after each epoch with dropout disabled",
              "optimization_loss_definition": "Online training loss with dropout active recorded separately",
              "frozen_image_classifier": True, "backbone_feature_extractions": 0, "scalers_refitted": False,
              "test_data_accessed": False, "test_evaluations": 0, "device": str(device),
              "torch_version": str(torch.__version__), "status": "running"}
    save_json(output / "run_config.json", record)
    for split in rows:
        save_csv(output / f"matched_{split}_samples.csv", list(rows[split][0]), rows[split])
    experiments = [("linear_probe", lr) for lr in CONFIG["linear_learning_rates"]]
    experiments += [("residual_image_weather", CONFIG["residual_learning_rate"]),
                    ("residual_image_weather_sar", CONFIG["residual_learning_rate"])]
    results = []
    for name, lr in experiments:
        if name == "linear_probe":
            inputs = {split: [arrays["image"][split]] for split in rows}
        else:
            inputs = {}
            for split in rows:
                environment = arrays["weather"][split]
                if name.endswith("_sar"):
                    environment = np.concatenate([environment, arrays["sar"][split]], axis=1)
                inputs[split] = [logits[split], environment]
        for seed in CONFIG["seeds"]:
            result = run_one(name, lr, seed, inputs, rows, baseline, output, device, hashes)
            results.append(result)
            save_csv(output / "per_seed_results.csv", list(result), results)
    summary = summarize(results, baseline)
    save_csv(output / "summary_mean_std.csv", list(summary[0]), summary)
    assert all(digest(source / name) == value for name, value in hashes.items())
    assert digest(args.checkpoint) == checkpoint_hash and digest(args.original_predictions) == predictions_hash
    assert digest(baseline_path) == baseline_hash
    record.update(status="completed", completed_runs=len(results), previous_inputs_unchanged=True)
    save_json(output / "run_config.json", record)
    print("FOLLOWUP_SUMMARY " + json.dumps(summary), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Validation only classifier head diagnostics")
    parser.add_argument("--source", type=Path, default=Path("results/mlp_multimodal_preliminary"))
    parser.add_argument("--output", type=Path, default=Path("results/classifier_head_diagnostics"))
    parser.add_argument("--checkpoint", type=Path, default=Path("results/image_only/best_model.pt"))
    parser.add_argument("--original-predictions", type=Path, default=Path("results/image_only/validation_predictions.csv"))
    main(parser.parse_args())
