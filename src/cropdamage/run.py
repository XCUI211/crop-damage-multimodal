import argparse
import hashlib
import json
import platform
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from .data.cohort import CLASSES, read_cohort
from .features.images import load_cache
from .inputs import environment_tensor, environment_values
from .io import read_json, sha256, write_csv, write_json
from .metrics import evaluate, group_metrics
from .models import FusionModel, c_outputs, load_c_head
from .protocols import check_folds, fixed_split, grouped_cross_validation
from .rng import deterministic
from .train import fit, predict

SPLITS = ("train", "val")


def state_hash(module):
    digest = hashlib.sha256()
    for key, value in module.state_dict().items():
        digest.update(key.encode())
        digest.update(value.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def load_rows_and_features(args):
    rows, audit = read_cohort(args.raw, args.assignments, SPLITS)
    manifest = read_json(args.features / "manifest.json")
    ordered, blocks = [], []
    for split in SPLITS:
        selected = [r for r in rows if r["split"] == split]
        cache = args.features / manifest["caches"][split]["file"]
        if sha256(cache) != manifest["caches"][split]["sha256"]:
            raise ValueError(f"Feature cache hash mismatch for {split}")
        blocks.append(load_cache(cache, selected))
        ordered += selected
    return ordered, np.concatenate(blocks), audit, manifest


def image_inputs(config, features, rows, args, output):
    representation = config["image"]["representation"]
    if representation == "backbone_features":
        return torch.tensor(features, dtype=torch.float32), 2048
    if representation != "c_head_embedding":
        raise ValueError(f"Unknown image representation {representation}")
    embeddings, logits = c_outputs(load_c_head(args.c_head), features)
    probabilities = logits.softmax(1).numpy()
    val = [i for i, r in enumerate(rows) if r["split"] == "val"]
    write_csv(output / "c_head_validation_predictions.csv", prediction_rows(rows, val, probabilities[val], "fixed"))
    return embeddings, embeddings.shape[1]


def prediction_rows(rows, index, probabilities, fold):
    result = []
    for i, p in zip(index, probabilities):
        row = rows[i]
        entry = dict(sample_id=row["sample_id"], filename=row["filename"], farmer_unique_id=row["farmer_unique_id"],
                     split=row["split"], growth_stage=row["growth_stage"], fold=fold, true_label=row["label"],
                     predicted_label=int(np.argmax(p)))
        entry.update({f"probability_{c}": float(v) for c, v in zip(CLASSES, p)})
        result.append(entry)
    return result


def folds_for(config, rows, manifest):
    protocol = config["protocol"]
    if protocol["type"] == "fixed":
        folds = fixed_split(rows)
    elif protocol["type"] == "grouped_cv":
        folds = grouped_cross_validation(rows, protocol["folds"], protocol["fold_seed"], protocol["selection_fraction"],
                                         manifest["upstream_training_splits"])
    else:
        raise ValueError(f"Unknown protocol {protocol['type']}")
    check_folds(rows, folds)
    return folds


def build_model(spec, seed, image_width, environment, legacy):
    encoder = None
    if spec["fusion"] != "zero":
        encoder = dict(spec["encoder"], inputs=environment.shape[-1])
    return FusionModel(seed, image_width, spec["environment_width"], spec["hidden"], spec["dropout"], spec["fusion"],
                       encoder, legacy_rng=legacy)


def train_model(spec, seed, folds, image, values, report, labels, rows, config, device, output):
    run = output / f"{spec['name']}_seed_{seed}"
    run.mkdir()
    predictions, initial, summaries = [], set(), []
    for fold in folds:
        environment, scaler = environment_tensor(values, report, fold["train"])
        model = build_model(spec, seed, image.shape[1], environment, config["training"].get("rng") == "legacy")
        initial.add(state_hash(model.classifier))
        part = lambda index: (image[index], environment[index], labels[index])
        model, summary, history = fit(model, part(fold["train"]), part(fold["selection"]), config["training"], seed, device)
        probabilities = predict(model, image[fold["evaluation"]], environment[fold["evaluation"]], device)
        predictions += prediction_rows(rows, fold["evaluation"], probabilities, fold["fold"])
        write_csv(run / f"history_fold_{fold['fold']}.csv", history)
        torch.save(dict(model_state_dict=model.state_dict(), spec=spec, seed=seed, fold=fold["fold"], scaler=scaler,
                        summary=summary), run / f"best_fold_{fold['fold']}.pt")
        summaries.append(dict(summary, fold=fold["fold"], train=len(fold["train"]), selection=len(fold["selection"]),
                              evaluation=len(fold["evaluation"])))
    write_csv(run / "predictions.csv", predictions)
    write_csv(run / "fold_summary.csv", summaries)
    true = np.array([p["true_label"] for p in predictions])
    probabilities = np.array([[p[f"probability_{c}"] for c in CLASSES] for p in predictions])
    scores = evaluate(true, probabilities)
    write_json(run / "metrics.json", dict(overall=scores, by_growth_stage=group_metrics(
        true, probabilities, [p["growth_stage"] for p in predictions])))
    return dict(scores, model=spec["name"], seed=seed, best_epochs=";".join(str(s["best_epoch"]) for s in summaries),
                epochs_run=";".join(str(s["epochs_run"]) for s in summaries)), initial


def main(args):
    config = read_json(args.config)
    deterministic()
    if not torch.cuda.is_available() and not args.allow_cpu:
        raise RuntimeError("Training requires a CUDA device unless allow cpu is set for smoke tests")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    args.output.mkdir(parents=True, exist_ok=False)
    rows, features, audit, manifest = load_rows_and_features(args)
    image, _ = image_inputs(config, features, rows, args, args.output)
    labels = torch.tensor([r["label"] for r in rows])
    folds = folds_for(config, rows, manifest)
    environments, reports = {}, {}
    for spec in config["models"]:
        key = json.dumps(spec["environment"], sort_keys=True)
        if key not in environments:
            environments[key], reports[key] = environment_values(rows, args.raw, spec["environment"])
    write_json(args.output / "run_config.json", dict(
        config=config, git_commit=args.git_commit, feature_manifest=manifest, config_sha256=sha256(args.config),
        c_head_sha256=sha256(args.c_head), assignments_sha256=sha256(args.assignments), device=str(device),
        device_name=torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        python=platform.python_version(), torch=torch.__version__, numpy=np.__version__))
    write_json(args.output / "data_audit.json", dict(cohort=audit, environment=list(reports.values()),
                                                     folds=[{k: (len(v) if isinstance(v, list) else v)
                                                             for k, v in f.items()} for f in folds]))
    results, initial = [], defaultdict(dict)
    for seed in config["seeds"]:
        for spec in config["models"]:
            key = json.dumps(spec["environment"], sort_keys=True)
            result, hashes = train_model(spec, seed, folds, image, environments[key], reports[key], labels, rows,
                                         config, device, args.output)
            results.append(result)
            initial[seed][spec["name"]] = sorted(hashes)
            write_csv(args.output / "per_seed_results.csv", results)
    write_json(args.output / "initialization_audit.json", dict(
        classifier_initial_state_sha256=initial,
        rule="Within one seed models with the same classifier shape must share the classifier initial state"))
    write_json(args.output / "experiment_summary.json", dict(status="completed", models=len(config["models"]),
                                                             seeds=config["seeds"], test_evaluations=0))
    print("RUN_COMPLETE", args.output, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name in ("config", "raw", "assignments", "features", "c_head", "output"):
        parser.add_argument("--" + name.replace("_", "-"), dest=name, type=Path, required=True)
    parser.add_argument("--git-commit", required=True)
    parser.add_argument("--allow-cpu", action="store_true")
    main(parser.parse_args())
