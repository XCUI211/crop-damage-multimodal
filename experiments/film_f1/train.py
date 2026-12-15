import argparse
import copy
import hashlib
import json
import os
import random
import time
from collections import Counter
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from experiments.film_f1.data import Images, environment_matrix, prepare
from experiments.film_f1.model import FilmResNet
from src.dataset import LABELS
from src.evaluate import metrics_from_confusion
from src.preliminary_data import save_csv, save_json


def digest(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True)


def state_digest(model, frozen_only=False):
    value = hashlib.sha256()
    for name, tensor in model.state_dict().items():
        if frozen_only and not name.startswith(("backbone.conv1.", "backbone.bn1.", "backbone.layer1.",
                                                "backbone.layer2.", "backbone.layer3.")):
            continue
        value.update(name.encode())
        value.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return value.hexdigest()


class CachedFeatures(Dataset):
    def __init__(self, path, shape, rows, environment):
        self.path, self.shape, self.rows = path, tuple(shape), rows
        self.environment = environment
        self.mapping = None

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        if self.mapping is None:
            self.mapping = np.memmap(self.path, mode="r", dtype=np.float16, shape=self.shape)
        feature = torch.from_numpy(np.array(self.mapping[index], copy=True))
        return feature, self.environment[index], LABELS[self.rows[index]["target_class"]], index


def cache_features(model, rows, raw, cache, output, config, device):
    datasets = {}
    model.eval()
    metadata = {}
    preprocessing = json.loads((output / "preprocessing.json").read_text())
    for split in ("train", "val"):
        selected = [r for r in rows if r["split"] == split]
        loader = DataLoader(Images(selected, raw, config["resolution"]), batch_size=config["batch_size"],
                            num_workers=config["num_workers"], shuffle=False, pin_memory=True)
        path = cache / f"layer3_{split}.dat"
        offset = 0
        mapping = None
        for step, image in enumerate(loader):
            with torch.no_grad(), torch.autocast(device_type="cuda"):
                feature = model.frozen_features(image.to(device, non_blocking=True)).cpu().numpy()
            if mapping is None:
                shape = (len(selected), *feature.shape[1:])
                mapping = np.memmap(path, mode="w+", dtype=np.float16, shape=shape)
            mapping[offset:offset + len(feature)] = feature
            offset += len(feature)
            if step % 25 == 0:
                print(f"CACHE {split} {offset}/{len(selected)}", flush=True)
        mapping.flush()
        del mapping
        if offset != len(selected):
            raise RuntimeError("Frozen feature cache lost samples")
        metadata[split] = dict(shape=shape, dtype="float16", sample_count=offset,
                               sample_order_sha256=hashlib.sha256("\n".join(r["sample_id"] for r in selected).encode()).hexdigest())
        datasets[split] = CachedFeatures(path, shape, selected, environment_matrix(selected, preprocessing))
    save_json(output / "frozen_feature_cache.json", dict(
        intended_use="Reuse deterministic frozen layer3 outputs across both models and all epochs",
        calculation="Fresh original image RGB full frame longest side resize to 384 mean padding ImageNet normalization then inherited ResNet through layer3",
        precision="CUDA autocast float16 outputs reused exactly by both models",
        storage="Node temporary storage not the only copy of any results",
        splits=metadata))
    return datasets


@torch.inference_mode()
def evaluate(model, dataset, config, device, permutation=None):
    model.eval()
    loader = DataLoader(dataset, batch_size=config["batch_size"], shuffle=False,
                        num_workers=config["num_workers"], pin_memory=True)
    probabilities = []
    total_loss = 0
    for features, environment, target, index in loader:
        if permutation is not None:
            alternative = dataset.environment[permutation[index]]
            if alternative.shape[1] == 2:
                environment[:, :2] = alternative
            else:
                environment = alternative
        with torch.autocast(device_type="cuda"):
            logits = model.forward_features(features.to(device, non_blocking=True), environment.to(device))
            loss = nn.functional.cross_entropy(logits, target.to(device), reduction="sum")
        total_loss += loss.item()
        probabilities.append(logits.float().softmax(1).cpu())
    probabilities = torch.cat(probabilities)
    target = torch.tensor([LABELS[r["target_class"]] for r in dataset.rows])
    predicted = probabilities.argmax(1)
    matrix = torch.bincount(3 * target + predicted, minlength=9).reshape(3, 3)
    metrics = metrics_from_confusion(matrix)
    metrics["loss"] = total_loss / len(dataset)
    return metrics, probabilities


def write_evaluation(run, dataset, metrics, probabilities, prefix="validation"):
    save_json(run / f"{prefix}_metrics.json", metrics)
    predictions = []
    for row, p in zip(dataset.rows, probabilities):
        predictions.append(dict(sample_id=row["sample_id"], filename=row["filename"], split=row["split"],
                                farmer_unique_id=row["farmer_unique_id"], growth_stage=row["growth_stage"],
                                target_class=row["target_class"], true_label=LABELS[row["target_class"]],
                                predicted_label=int(p.argmax()), **{f"probability_{name}": float(p[index]) for name, index in LABELS.items()}))
    save_csv(run / f"{prefix}_predictions.csv", list(predictions[0]), predictions)
    confusion = [dict(true_class=name, **{other: metrics["confusion_matrix"][index][j] for other, j in LABELS.items()})
                 for name, index in LABELS.items()]
    save_csv(run / f"{prefix}_confusion_matrix.csv", list(confusion[0]), confusion)
    groups = []
    stages = sorted({r["growth_stage"] for r in dataset.rows})
    for name, label in LABELS.items():
        for stage in stages:
            members = [r for r in predictions if r["growth_stage"] == stage]
            true_positive = sum(r["true_label"] == label and r["predicted_label"] == label for r in members)
            support = sum(r["true_label"] == label for r in members)
            predicted = sum(r["predicted_label"] == label for r in members)
            precision = true_positive / predicted if predicted else 0
            recall = true_positive / support if support else 0
            f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0
            groups.append(dict(target_class=name, growth_stage=stage, support=support,
                               predicted_count_within_stage=predicted, precision=precision, recall=recall, f1=f1,
                               accuracy_within_true_class_stage=recall if support else ""))
    save_csv(run / f"{prefix}_class_growth_stage_metrics.csv", list(groups[0]), groups)


def optimizer_for(model, config):
    groups = [dict(params=list(model.backbone.layer4.parameters()), lr=config["layer4_learning_rate"]),
              dict(params=list(model.embedding.parameters()) + list(model.classifier.parameters()), lr=config["head_learning_rate"])]
    if model.conditioned:
        groups.append(dict(params=list(model.generator.parameters()), lr=config["film_learning_rate"]))
    return torch.optim.AdamW(groups, weight_decay=config["weight_decay"])


def permutation_tests(model, dataset, config, device, output, true_metrics):
    original = dataset.environment.clone()
    tests = []
    for kind in ("weather_joint_global", "weather_joint_within_growth_stage", "weather_and_stage_joint_global"):
        for repeat in range(config["permutation_repeats"]):
            generator = torch.Generator().manual_seed(config["seed"] + 10000 + repeat)
            index = torch.randperm(len(dataset), generator=generator)
            if kind == "weather_joint_within_growth_stage":
                index = torch.arange(len(dataset))
                for stage in sorted({r["growth_stage"] for r in dataset.rows}):
                    members = torch.tensor([i for i, r in enumerate(dataset.rows) if r["growth_stage"] == stage])
                    index[members] = members[torch.randperm(len(members), generator=generator)]
            changed = original[index].clone()
            if kind != "weather_and_stage_joint_global":
                changed[:, 2:] = original[:, 2:]
            dataset.environment = changed
            metrics, probabilities = evaluate(model, dataset, config, device)
            tests.append(dict(permutation=kind, repeat=repeat, accuracy=metrics["accuracy"], macro_f1=metrics["macro_f1"],
                              true_minus_permuted_macro_f1=true_metrics["macro_f1"] - metrics["macro_f1"]))
            if repeat == 0:
                write_evaluation(output, dataset, metrics, probabilities, prefix=kind)
            print(f"PERMUTATION {kind} {repeat} {metrics['macro_f1']:.6f}", flush=True)
    dataset.environment = original
    save_csv(output / "environment_permutation_results.csv", list(tests[0]), tests)
    summary = {}
    for kind in sorted({r["permutation"] for r in tests}):
        values = [r["macro_f1"] for r in tests if r["permutation"] == kind]
        summary[kind] = dict(mean_macro_f1=float(np.mean(values)), std_macro_f1=float(np.std(values, ddof=1)),
                             true_minus_mean_macro_f1=true_metrics["macro_f1"] - float(np.mean(values)),
                             repeats=len(values))
    save_json(output / "environment_permutation_summary.json", dict(
        fixed_checkpoint=True, no_retraining=True, scaler_refitted=False, matched_metrics=true_metrics,
        results=summary, interpretation="Sensitivity to matched environmental inputs on an explored validation cohort not a causal or held out test claim"))
    return summary


def run(args):
    config_path = Path(__file__).with_name("config.json")
    config = json.loads(config_path.read_text())
    if args.seed is not None:
        config["seed"] = args.seed
    seed_everything(config["seed"])
    torch.set_num_threads(config["cpu_threads"])
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    save_json(output / "run_config.json", dict(config=config, status="preparing", test_evaluations=0))
    inputs = args.inputs.resolve()
    source_paths = [inputs / name for name in ("backbone.pt", "projection.pt", "c_prime.pt", "split_assignments.csv")]
    hashes = {path.name: digest(path) for path in source_paths}
    c_prime = torch.load(inputs / "c_prime.pt", map_location="cpu", weights_only=True)
    if c_prime["C_checkpoint_sha256"] != hashes["projection.pt"]:
        raise ValueError("C prime projection checkpoint lineage mismatch")
    backbone = torch.load(inputs / "backbone.pt", map_location="cpu", weights_only=True)
    if backbone["input_hashes"]["processed\\split_assignments.csv"] != hashes["split_assignments.csv"]:
        raise ValueError("Split assignment hash differs from the original ResNet training input")
    del backbone, c_prime
    rows, preprocessing, sampling_weights = prepare(args.raw.resolve(), inputs / "split_assignments.csv", output, config)
    if Counter(r["split"] for r in rows) != Counter(train=16120, val=2020):
        raise ValueError("Fixed cohort differs from the inspected C prime train validation counts")
    device = torch.device("cuda")
    if not torch.cuda.is_available():
        raise RuntimeError("This experiment must run on an allocated ALICE GPU")
    environment_size = 2 + len(preprocessing["growth_stage_vocabulary"])
    models = {}
    for name, conditioned in (("F_prime", False), ("F1", True)):
        seed_everything(config["seed"])
        model = FilmResNet(environment_size, conditioned, config["film_hidden_size"], config["dropout"])
        model.load_c_prime(inputs / "backbone.pt", inputs / "projection.pt", inputs / "c_prime.pt")
        models[name] = model.to(device)
        (output / name).mkdir()
    initial = {name: state_digest(model, True) for name, model in models.items()}
    if initial["F_prime"] != initial["F1"]:
        raise RuntimeError("Frozen initialization differs")
    for field in ("backbone", "embedding", "classifier"):
        left, right = (getattr(models[n], field).state_dict() for n in ("F_prime", "F1"))
        if any(not torch.equal(left[k], right[k]) for k in left):
            raise RuntimeError("Shared initial weights differ")
    args.cache.mkdir(parents=True, exist_ok=False)
    datasets = cache_features(models["F_prime"], rows, args.raw.resolve(), args.cache, output, config, device)
    initial_metrics = {}
    for name, model in models.items():
        metrics, probabilities = evaluate(model, datasets["val"], config, device)
        initial_metrics[name] = metrics
        write_evaluation(output / name, datasets["val"], metrics, probabilities, prefix="initial_validation")
    if initial_metrics["F_prime"] != initial_metrics["F1"]:
        raise RuntimeError("Identity initialized FiLM changed initial predictions")
    save_json(output / "initialization_audit.json", dict(
        source_hashes=hashes, shared_initial_weights_equal=True, identity_initialization_predictions_equal=True,
        frozen_state_sha256=initial, initial_validation_metrics=initial_metrics,
        checkpoint_reconstruction="ResNet source backbone plus frozen C 2048 to 128 projection plus seed 42 C prime classifier with its 16 zero input columns removed",
        classification_head_policy="Both inherited C projection layers and C prime classification layers are trainable with identical dropout in both models",
        trainable_parameters={name: sum(p.numel() for p in model.parameters() if p.requires_grad) for name, model in models.items()}))
    optimizers = {name: optimizer_for(model, config) for name, model in models.items()}
    scalers = {name: torch.cuda.amp.GradScaler() for name in models}
    best = {name: -1 for name in models}
    best_epoch = {}
    history = {name: [] for name in models}
    sample_audit = []
    for epoch in range(1, config["max_epochs"] + 1):
        generator = torch.Generator().manual_seed(config["seed"] + epoch)
        order = torch.multinomial(torch.tensor(sampling_weights, dtype=torch.float64), len(datasets["train"]),
                                  replacement=True, generator=generator).tolist()
        order_hash = hashlib.sha256(np.asarray(order, dtype=np.int64).tobytes()).hexdigest()
        multiplicities = Counter(order)
        sample_audit.append(dict(epoch=epoch, draws=len(order), unique_images=len(multiplicities),
                                 unselected_images=len(datasets["train"]) - len(multiplicities),
                                 maximum_realized_image_repetitions=max(multiplicities.values()), batch_order_sha256=order_hash))
        loader = DataLoader(datasets["train"], batch_size=config["batch_size"], sampler=order,
                            num_workers=config["num_workers"], pin_memory=True)
        totals = {name: 0 for name in models}
        for model in models.values():
            model.train()
        for step, (features, environment, target, index) in enumerate(loader):
            features, environment, target = features.to(device), environment.to(device), target.to(device)
            for name, model in models.items():
                torch.manual_seed(config["seed"] + epoch * 100000 + step)
                optimizers[name].zero_grad(set_to_none=True)
                with torch.autocast(device_type="cuda"):
                    logits = model.forward_features(features, environment)
                    loss = nn.functional.cross_entropy(logits, target)
                if not torch.isfinite(loss):
                    raise RuntimeError("Nonfinite training loss")
                scalers[name].scale(loss).backward()
                scalers[name].step(optimizers[name])
                scalers[name].update()
                totals[name] += loss.item() * len(target)
            if step % 100 == 0:
                print(f"TRAIN epoch={epoch} batch={step}/{len(loader)}", flush=True)
        for name, model in models.items():
            metrics, probabilities = evaluate(model, datasets["val"], config, device)
            history[name].append(dict(epoch=epoch, train_loss=totals[name] / len(order),
                                      validation_loss=metrics["loss"], validation_accuracy=metrics["accuracy"],
                                      validation_macro_f1=metrics["macro_f1"], batch_order_sha256=order_hash))
            save_csv(output / name / "training_history.csv", list(history[name][0]), history[name])
            if metrics["macro_f1"] > best[name]:
                best[name] = metrics["macro_f1"]
                best_epoch[name] = epoch
                torch.save(dict(model_state_dict=model.state_dict(), model=name, best_epoch=epoch,
                                validation_macro_f1=best[name], config=config, preprocessing=preprocessing,
                                source_hashes=hashes, label_mapping=LABELS), output / name / "best.pt")
                write_evaluation(output / name, datasets["val"], metrics, probabilities)
            print(f"EPOCH {epoch} {name} loss={totals[name]/len(order):.6f} val_f1={metrics['macro_f1']:.6f} best={best[name]:.6f}", flush=True)
        save_csv(output / "sampling_realizations.csv", list(sample_audit[0]), sample_audit)
    summary = {}
    for name, model in models.items():
        if state_digest(model, True) != initial[name]:
            raise RuntimeError("Frozen parameters or BatchNorm buffers changed")
        checkpoint = torch.load(output / name / "best.pt", map_location="cpu", weights_only=True)
        model.load_state_dict(checkpoint["model_state_dict"])
        metrics, probabilities = evaluate(model, datasets["val"], config, device)
        if abs(metrics["macro_f1"] - best[name]) > 1e-12:
            raise RuntimeError("Restored checkpoint metric mismatch")
        write_evaluation(output / name, datasets["val"], metrics, probabilities)
        summary[name] = dict(best_epoch=best_epoch[name], epochs_completed=config["max_epochs"], **metrics)
    improved = best["F1"] > best["F_prime"]
    permutation = None
    if improved:
        permutation = permutation_tests(models["F1"], datasets["val"], config, device, output / "F1", summary["F1"])
    if any(digest(path) != hashes[path.name] for path in source_paths):
        raise RuntimeError("Experiment inputs changed")
    record = dict(status="completed", seed=config["seed"], models=summary, film_improved=improved,
                  f1_minus_image_only_macro_f1=best["F1"] - best["F_prime"], permutation=permutation,
                  frozen_parameters_and_batchnorm_unchanged=True, source_hashes=hashes,
                  elapsed_seconds=time.monotonic() - started, gpu=torch.cuda.get_device_name(),
                  torch_version=str(torch.__version__), test_evaluations=0,
                  equal_budget="Exactly 20 epochs per model same sampled image indices same batch size optimizer family and checkpoint criterion",
                  interpretation="Single seed validation development comparison conditional on a previously trained checkpoint and previously explored validation split")
    save_json(output / "experiment_summary.json", record)
    save_json(output / "run_config.json", dict(config=config, status="completed", summary=record))
    report = ["Weather and growth stage conditioned FiLM F1", "==========================================", "",
              f"Seed {config['seed']} only with unchanged farmer grouped train and validation assignments and no test evaluation.", "",
              "| Model | Best epoch | Validation accuracy | Validation Macro F1 |", "|---|---:|---:|---:|"]
    for name, result in summary.items():
        report.append(f"| {name} | {result['best_epoch']} | {result['accuracy']:.6f} | {result['macro_f1']:.6f} |")
    report.extend(["", f"F1 minus image only Macro F1 is {record['f1_minus_image_only_macro_f1']:+.6f}.", "",
                   "Both models train layer4 and the complete inherited classification head. F1 also trains its identity initialized FiLM generator between layer3 and layer4. Earlier parameters and BatchNorm buffers remain unchanged.", "",
                   "Continuous rainfall and RH means are standardized using training images only. Manual growth stage is one hot encoded. Rainfall is ERA5 daily precipitation rather than TAMSAT. RH is derived from daily aggregate temperature and dewpoint. DAS was reviewed but is not used as an input.", "",
                   "Both models use capped group weights with no boost for groups smaller than 20 images. The cap bounds expected repetition rather than the maximum realized count. Realized repetitions and batch order hashes are recorded. Class stage precision is computed among all images of the same stage so false positives from other classes are included.", "",
                   "No early stopping is used so both models receive exactly the same optimization budget. Highest validation Macro F1 selects each checkpoint. The test set is not evaluated. Single seed results and any permutation sensitivity are not evidence of causality or independent test generalization.", "",
                   "Permutation tests use fixed checkpoints and no refitting. Weather is shuffled jointly globally and within stage and all conditioning inputs are shuffled jointly as a separate diagnostic." if improved else "Permutation tests were not triggered because F1 did not improve validation Macro F1."])
    (output / "report.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    print("EXPERIMENT_COMPLETE " + json.dumps(record), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw", type=Path, required=True)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=None)
    run(parser.parse_args())
