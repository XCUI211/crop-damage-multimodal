import argparse
import copy
import hashlib
import json
import os
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from experiments.film_f1.train import digest, seed_everything
from experiments.linear_c1_i1.data import prepare
from experiments.linear_c1_i1.model import LinearFusion
from src.dataset import LABELS
from src.evaluate import metrics_from_confusion
from src.preliminary_data import save_csv, save_json


CONFIG = dict(seeds=[42, 123, 2024, 3407, 9999], batch_size=128,
              learning_rate=0.001, weight_decay=0.0001, max_epochs=30, patience=5,
              loss="Unweighted cross entropy", optimizer="AdamW", scheduler=None,
              classifier="Linear 144 to 3 with bias without activation or dropout",
              image_embedding=128, environment_embedding=16, lstm_hidden=32,
              lstm_layers=1, resolution=384, extraction_batch_size=16,
              checkpoint_selection="Strict improvement in validation Macro F1 from epoch one",
              augmentation="None", sampling="Natural shuffled training samples without replacement")


@torch.inference_mode()
def evaluate(model, tensors, device):
    model.eval()
    probabilities, total = [], 0.0
    for image, weather, target in DataLoader(TensorDataset(*tensors), batch_size=128):
        logits = model(image.to(device), weather.to(device))
        total += nn.functional.cross_entropy(logits, target.to(device), reduction="sum").item()
        probabilities.append(logits.softmax(1).cpu())
    probabilities = torch.cat(probabilities)
    prediction = probabilities.argmax(1)
    matrix = torch.bincount(tensors[2] * 3 + prediction, minlength=9).reshape(3, 3)
    metrics = metrics_from_confusion(matrix)
    metrics["loss"] = total / len(prediction)
    return metrics, probabilities


def train_one(name, seed, data, rows, output, device, initial):
    seed_everything(seed)
    model = LinearFusion(name == "I1").to(device)
    if initial is not None:
        assert all(torch.equal(value.cpu(), initial[key]) for key, value in model.classifier.state_dict().items())
    initial = {key: value.detach().cpu().clone() for key, value in model.classifier.state_dict().items()}
    run = output / f"{name}_seed_{seed}"
    run.mkdir()
    loader = DataLoader(TensorDataset(*data["train"]), batch_size=128, shuffle=True,
                        generator=torch.Generator().manual_seed(seed))
    optimizer = torch.optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()),
                                  lr=CONFIG["learning_rate"], weight_decay=CONFIG["weight_decay"])
    best, stale, history = -1.0, 0, []
    for epoch in range(1, CONFIG["max_epochs"] + 1):
        model.train()
        total, order = 0.0, hashlib.sha256()
        for image, weather, target in loader:
            order.update(image.numpy().tobytes())
            optimizer.zero_grad(set_to_none=True)
            loss = nn.functional.cross_entropy(model(image.to(device), weather.to(device)), target.to(device))
            assert torch.isfinite(loss)
            loss.backward()
            optimizer.step()
            total += loss.item() * len(target)
        metrics, _ = evaluate(model, data["val"], device)
        history.append(dict(epoch=epoch, train_loss=total / len(data["train"][2]),
                            validation_loss=metrics["loss"], validation_macro_f1=metrics["macro_f1"],
                            validation_accuracy=metrics["accuracy"], batch_order_sha256=order.hexdigest()))
        if metrics["macro_f1"] > best:
            best, stale, best_epoch = metrics["macro_f1"], 0, epoch
            best_state = copy.deepcopy(model.state_dict())
        else:
            stale += 1
        print(name, seed, epoch, metrics["macro_f1"], "best", best_epoch, flush=True)
        if stale >= CONFIG["patience"]:
            break
    model.load_state_dict(best_state)
    metrics, probabilities = evaluate(model, data["val"], device)
    assert abs(metrics["macro_f1"] - best) < 1e-12
    train_metrics, _ = evaluate(model, data["train"], device)
    save_json(run / "train_metrics.json", train_metrics)
    save_json(run / "validation_metrics.json", metrics)
    save_csv(run / "training_history.csv", list(history[0]), history)
    predictions = []
    for row, probability, target in zip(rows["val"], probabilities.tolist(), data["val"][2].tolist()):
        predictions.append(dict(filename=row["filename"], farmer_unique_id=row["farmer_unique_id"],
                                split="val", true_label=target, predicted_label=int(np.argmax(probability)),
                                **{f"probability_{label}": probability[index] for label, index in LABELS.items()}))
    save_csv(run / "validation_predictions.csv", list(predictions[0]), predictions)
    save_csv(run / "validation_confusion_matrix.csv", ["true_class", *LABELS],
             [dict(true_class=label, **dict(zip(LABELS, metrics["confusion_matrix"][index])))
              for label, index in LABELS.items()])
    torch.save(dict(model_state_dict=best_state, model=name, seed=seed, config=CONFIG,
                    best_epoch=best_epoch, label_mapping=LABELS), run / "best.pt")
    result = dict(model=name, seed=seed, best_epoch=best_epoch, epochs_run=epoch,
                  accuracy=metrics["accuracy"], macro_f1=best, validation_loss=metrics["loss"],
                  train_macro_f1=train_metrics["macro_f1"], train_loss=train_metrics["loss"],
                  classifier_parameters=sum(p.numel() for p in model.classifier.parameters()),
                  trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad))
    for label, values in metrics["per_class"].items():
        result.update({f"{label}_{key}": value for key, value in values.items()})
    return result, initial, [row["batch_order_sha256"] for row in history]


def summarize(results, reference, output):
    summaries = []
    for name in ("C1", "I1"):
        selected = [r for r in results if r["model"] == name]
        row = dict(model=name, seeds=len(selected))
        for key in ("accuracy", "macro_f1", "validation_loss", "train_macro_f1"):
            values = np.array([r[key] for r in selected])
            row[key + "_mean"], row[key + "_std"] = float(values.mean()), float(values.std(ddof=1))
        summaries.append(row)
    save_csv(output / "summary_mean_std.csv", list(summaries[0]), summaries)
    lines = ["Linear C1 and I1 classifier ablation", "====================================", "",
             "Both models use a new Linear 144 to 3 classifier without hidden activation or dropout.",
             "C1 appends sixteen zeros to the frozen C image embedding. I1 uses the original one layer LSTM with hidden size thirty two and a linear projection to sixteen.",
             "Original images labels and ERA5 archives are read again. Existing split assignments and learned checkpoints are preserved. No previous feature cache or master table is used as a data source.", "",
             "| Model | Validation Macro F1 mean | Sample standard deviation | Accuracy mean |",
             "|---|---:|---:|---:|"]
    for row in summaries:
        lines.append(f"| {row['model']} | {row['macro_f1_mean']:.6f} | {row['macro_f1_std']:.6f} | {row['accuracy_mean']:.6f} |")
    comparisons = []
    for row in results:
        original_name = "C_prime" if row["model"] == "C1" else "I"
        original = next(r for r in reference if r["model"] == original_name and int(r["seed"]) == row["seed"])
        comparisons.append(dict(model=row["model"], seed=row["seed"], original_model=original_name,
                                macro_f1=row["macro_f1"], original_macro_f1=float(original["macro_f1"]),
                                delta_macro_f1=row["macro_f1"] - float(original["macro_f1"])))
    save_csv(output / "comparison_with_original.csv", list(comparisons[0]), comparisons)
    paired = [dict(seed=seed, delta_macro_f1=next(r["macro_f1"] for r in results if r["seed"] == seed and r["model"] == "I1")
                   - next(r["macro_f1"] for r in results if r["seed"] == seed and r["model"] == "C1")) for seed in CONFIG["seeds"]]
    save_csv(output / "paired_seed_differences.csv", list(paired[0]), paired)
    lines += ["", f"Mean paired I1 minus C1 Macro F1 is {np.mean([r['delta_macro_f1'] for r in paired]):.6f}.",
              "", "The ablation removes the hidden linear layer ReLU and classifier dropout together. It does not isolate these changes individually.",
              "The image representation remains compressed to a frozen one hundred twenty eight dimensional embedding. This experiment does not test that embedding width.",
              "Comparisons with historical results also involve fresh feature extraction and a different compute environment. Within this experiment both models share exactly the same features and initial classifier tensors.",
              "Five seeds describe training randomness on one previously explored validation split. No test examples are loaded and no test generalization or causal conclusion is established."]
    (output / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return summaries


def main(args):
    if not os.environ.get("SLURM_JOB_ID") or not torch.cuda.is_available():
        raise RuntimeError("This experiment requires a cloud Slurm GPU allocation")
    args.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(4)
    seed_everything(42)
    device = torch.device("cuda")
    data, rows, provenance = prepare(args.raw, args.inputs, args.output, device)
    save_json(args.output / "run_config.json", dict(CONFIG, device=torch.cuda.get_device_name(0),
              torch_version=str(torch.__version__), slurm_job_id=os.environ["SLURM_JOB_ID"], **provenance))
    results = []
    for seed in CONFIG["seeds"]:
        first, initial, order = train_one("C1", seed, data, rows, args.output, device, None)
        second, _, other_order = train_one("I1", seed, data, rows, args.output, device, initial)
        assert order[:min(len(order), len(other_order))] == other_order[:min(len(order), len(other_order))]
        results.extend((first, second))
        save_csv(args.output / "per_seed_results.csv", list(first), results)
    from experiments.film_f1.data import read_csv
    summary = summarize(results, read_csv(args.inputs / "original_per_seed_results.csv"), args.output)
    assert all(digest(args.inputs / name) == checksum for name, checksum in provenance["input_sha256"].items())
    original_hashes = json.loads((args.output / "original_source_hashes.json").read_text())
    assert all(digest(args.raw / name) == checksum for name, checksum in original_hashes.items())
    save_json(args.output / "experiment_summary.json", dict(status="completed", models=summary,
              input_files_unchanged=True, original_sources_unchanged=True,
              matched_classifier_initialization=True, matched_batch_orders=True, test_evaluations=0))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name in ("raw", "inputs", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    main(parser.parse_args())
