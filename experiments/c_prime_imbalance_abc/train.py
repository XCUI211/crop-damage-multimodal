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
from torch.utils.data import DataLoader, TensorDataset, WeightedRandomSampler

from experiments.c_prime_imbalance_abc.policy import group_policy, training_loss
from experiments.film_f1.data import read_csv
from experiments.film_f1.train import digest, seed_everything
from experiments.linear_c1_i1.data import image_embeddings, read_original_rows
from src.dataset import LABELS
from src.evaluate import metrics_from_confusion
from src.preliminary_data import save_csv, save_json


CONFIG = dict(seed=42, classifier="144 to 128 ReLU Dropout 0.3 then 3", batch_size=128,
              learning_rate=0.001, weight_decay=0.0001, max_epochs=30, patience=5,
              optimizer="AdamW", scheduler=None, dropout=0.3, sampling_power=0.5,
              maximum_relative_weight=3.0, minimum_group_size=20,
              image_representation="Frozen inherited C prime 128 dimensional image embedding plus sixteen zeros",
              stage_model_input=False, image_augmentation="None",
              selection="Strict improvement in unweighted validation Macro F1 starting at epoch one")


class ImageControl(nn.Module):
    def __init__(self):
        super().__init__()
        self.environment = nn.Sequential(nn.Linear(1, 16), nn.ReLU())
        self.environment.requires_grad_(False)
        self.classifier = nn.Sequential(nn.Linear(144, 128), nn.ReLU(), nn.Dropout(.3), nn.Linear(128, 3))

    def forward(self, image):
        return self.classifier(torch.cat((image, image.new_zeros((len(image), 16))), dim=1))


@torch.inference_mode()
def evaluate(model, data, device):
    model.eval()
    loader = DataLoader(TensorDataset(*data), batch_size=128, shuffle=False,
                        generator=torch.Generator().manual_seed(42))
    probabilities, total = [], 0.0
    for images, targets in loader:
        logits = model(images.to(device))
        total += nn.functional.cross_entropy(logits, targets.to(device), reduction="sum").item()
        probabilities.append(logits.softmax(1).cpu())
    probabilities = torch.cat(probabilities)
    matrix = torch.bincount(data[1] * 3 + probabilities.argmax(1), minlength=9).reshape(3, 3)
    metrics = metrics_from_confusion(matrix)
    metrics["loss"] = total / len(probabilities)
    return metrics, probabilities


def group_metrics(rows, probabilities):
    predicted = probabilities.argmax(1).numpy()
    records = []
    scopes = sorted({r["growth_stage"] for r in rows}) + ["non_M"]
    for scope in scopes:
        indices = [i for i, r in enumerate(rows) if (r["growth_stage"] != "M" if scope == "non_M" else r["growth_stage"] == scope)]
        matrix = torch.zeros(3, 3, dtype=torch.int64)
        for i in indices:
            matrix[LABELS[rows[i]["target_class"]], predicted[i]] += 1
        metrics = metrics_from_confusion(matrix)
        for label, index in LABELS.items():
            support, predicted_count = int(matrix[index].sum()), int(matrix[:, index].sum())
            records.append(dict(scope=scope, target_class=label, support=support,
                                farmers=len({rows[i]["farmer_unique_id"] for i in indices if rows[i]["target_class"] == label}),
                                predicted_count=predicted_count, correct=int(matrix[index, index]),
                                precision=metrics["per_class"][label]["precision"] if predicted_count else None,
                                recall=metrics["per_class"][label]["recall"] if support else None,
                                f1=metrics["per_class"][label]["f1"] if support else None,
                                evaluation_note="Not estimable without true examples" if not support else
                                "Small group fewer than twenty images" if support < 20 else "Descriptive validation group"))
    return records


def prepare(args, device):
    hashes = {p.name: digest(p) for p in args.inputs.iterdir() if p.is_file()}
    rows, originals, audit = read_original_rows(args.raw, args.inputs / "split_assignments.csv")
    assert all(r["growth_stage"] in {"S", "V", "F", "M"} for selected in rows.values() for r in selected)
    save_json(args.output / "data_audit.json", dict(audit, stage_exclusions=0,
              stage_rows_before_check=sum(map(len, rows.values())), stage_rows_after_check=sum(map(len, rows.values())),
              weather_input="None no weather archives are required for image only training"))
    for split, selected in rows.items():
        save_csv(args.output / f"samples_{split}.csv", list(selected[0]), selected)
    weights, policy = group_policy(rows["train"])
    save_csv(args.output / "training_group_policy.csv", list(policy[0]), policy)
    save_json(args.output / "field_rules.json", dict(
        source="Original publisher label JSON and images plus existing identity to split assignments and inherited checkpoints",
        intended_use="A B C image only training with manual growth stage used only for grouping and evaluation",
        target="Only manual G DR WD map to healthy drought weed no automatic probabilities used",
        group="Manual growth_stage and manual damage class from original training labels",
        raw_weight="Square root of n_stage divided by the product of number of present classes and n_stage_class",
        normalization="Bisection scales unprotected weights within each stage to weighted mean one while enforcing cap three",
        rare_group="Groups with fewer than twenty training images keep final weight exactly one",
        B_objective="Mean of per example cross entropy times globally mean one training weights no minibatch self normalization",
        C_probability="Sample probability per image equals its group weight divided by training count with replacement",
        C_hierarchy="Equivalent to selecting stage by its natural training fraction then class proportional to class count times weight then a uniform image",
        C_balance="Soft within stage balance with the same expected objective as B rather than exact class equality",
        cap="Expected relative repetition and loss weight at most three not a hard realized repetition limit",
        validation="Original distribution no reweighting no resampling no exclusions for rare groups",
        empty_groups="Recall and F1 are null when true support is zero such groups are not training classes",
        group_precision="False positives from all other true classes within the same evaluation scope",
        frozen_embedding="Fresh original images through inherited frozen ResNet fifty at full image 384 then frozen C projection 2048 to 512 to 128",
        image_transform="RGB bilinear longest side resize to 384 ImageNet normalization mean padding no augmentation",
        unused_environment="Frozen Linear one to sixteen instantiated only to preserve historical classifier initialization random number consumption never called"))
    embeddings = image_embeddings(args.raw, rows, args.inputs, args.output, originals, device)
    save_json(args.output / "original_source_hashes.json", originals)
    data = {split: (embeddings[split], torch.tensor([LABELS[r["target_class"]] for r in selected]))
            for split, selected in rows.items()}
    return data, rows, weights, hashes


def train_one(name, data, rows, weights, output, device, initial):
    seed_everything(42)
    model = ImageControl().to(device)
    state = {key: value.detach().cpu().clone() for key, value in model.classifier.state_dict().items()}
    if initial is not None:
        assert all(torch.equal(state[key], initial[key]) for key in state)
    run = output / name
    run.mkdir()
    indices = torch.arange(len(rows["train"]))
    sampler = WeightedRandomSampler(weights, len(indices), replacement=True,
                                    generator=torch.Generator().manual_seed(42)) if name == "C" else None
    loader = DataLoader(TensorDataset(*data["train"], indices), batch_size=128,
                        shuffle=sampler is None, sampler=sampler, generator=torch.Generator().manual_seed(42))
    optimizer = torch.optim.AdamW(model.classifier.parameters(), lr=.001, weight_decay=.0001)
    history, sampling, best, stale = [], [], -1.0, 0
    for epoch in range(1, 31):
        model.train()
        objective_total, natural_total, order = 0.0, 0.0, []
        for images, targets, index in loader:
            optimizer.zero_grad(set_to_none=True)
            logits = model(images.to(device))
            target = targets.to(device)
            loss = training_loss(logits, target, weights[index].to(device=device, dtype=logits.dtype) if name == "B" else None)
            assert torch.isfinite(loss)
            loss.backward()
            optimizer.step()
            objective_total += loss.item() * len(targets)
            natural_total += nn.functional.cross_entropy(logits.detach(), target, reduction="sum").item()
            order.extend(index.tolist())
        metrics, _ = evaluate(model, data["val"], device)
        repetition = np.bincount(order, minlength=len(indices))
        digest_order = hashlib.sha256(np.asarray(order, dtype=np.int64).tobytes()).hexdigest()
        history.append(dict(epoch=epoch, train_objective_loss=objective_total / len(indices),
                            sampled_unweighted_train_loss=natural_total / len(indices),
                            validation_loss=metrics["loss"], validation_macro_f1=metrics["macro_f1"],
                            validation_accuracy=metrics["accuracy"], batch_order_sha256=digest_order,
                            draws=len(order), unique_drawn=int((repetition > 0).sum()),
                            not_drawn_this_epoch=int((repetition == 0).sum()), maximum_image_repeats=int(repetition.max())))
        groups = sorted({(r["growth_stage"], r["target_class"]) for r in rows["train"]})
        for stage, label in groups:
            members = [i for i, r in enumerate(rows["train"]) if (r["growth_stage"], r["target_class"]) == (stage, label)]
            sampling.append(dict(epoch=epoch, growth_stage=stage, target_class=label, cohort_count=len(members),
                                 expected_draws=float(weights[members].sum()) if name == "C" else len(members),
                                 realized_draws=int(repetition[members].sum()), unique_images_drawn=int((repetition[members] > 0).sum()),
                                 maximum_image_repeats=int(repetition[members].max()),
                                 reason="Random replacement sampling some cohort members may not be drawn in this epoch" if name == "C" else "Every cohort image appears once"))
        if metrics["macro_f1"] > best:
            best, stale, best_epoch, best_state = metrics["macro_f1"], 0, epoch, copy.deepcopy(model.state_dict())
        else:
            stale += 1
        save_csv(run / "training_history.csv", list(history[0]), history)
        print(name, epoch, "macro_f1", metrics["macro_f1"], "best_epoch", best_epoch, flush=True)
        if stale >= 5:
            break
    model.load_state_dict(best_state)
    metrics, probabilities = evaluate(model, data["val"], device)
    assert abs(metrics["macro_f1"] - best) < 1e-12
    train_metrics, _ = evaluate(model, data["train"], device)
    save_json(run / "validation_metrics.json", metrics)
    save_json(run / "train_metrics.json", train_metrics)
    records = group_metrics(rows["val"], probabilities)
    save_csv(run / "validation_group_metrics.csv", list(records[0]), records)
    save_csv(run / "epoch_sampling_counts.csv", list(sampling[0]), sampling)
    predictions = [dict(filename=row["filename"], farmer_unique_id=row["farmer_unique_id"],
                        growth_stage=row["growth_stage"], true_label=LABELS[row["target_class"]],
                        predicted_label=int(np.argmax(probability)),
                        **{f"probability_{label}": probability[index] for label, index in LABELS.items()})
                   for row, probability in zip(rows["val"], probabilities.tolist())]
    save_csv(run / "validation_predictions.csv", list(predictions[0]), predictions)
    save_csv(run / "validation_confusion_matrix.csv", ["true_class", *LABELS],
             [dict(true_class=label, **dict(zip(LABELS, metrics["confusion_matrix"][index]))) for label, index in LABELS.items()])
    torch.save(dict(model_state_dict=best_state, model=name, seed=42, config=CONFIG,
                    best_epoch=best_epoch, label_mapping=LABELS, conditioning=False), run / "best.pt")
    summary = dict(model=name, seed=42, accuracy=metrics["accuracy"], macro_f1=best,
                   validation_loss=metrics["loss"], best_epoch=best_epoch, epochs_run=epoch,
                   train_macro_f1=train_metrics["macro_f1"], train_loss=train_metrics["loss"],
                   trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad))
    for scope, label in (("M", "healthy"), ("M", "weed"), ("non_M", "drought")):
        group = next(r for r in records if r["scope"] == scope and r["target_class"] == label)
        summary[f"{scope}_{label}_recall"] = group["recall"]
    covered = [r["recall"] for r in records if r["scope"] != "non_M" and r["support"] >= 20]
    summary["covered_group_mean_recall"] = float(np.mean(covered))
    summary["covered_group_minimum_recall"] = float(min(covered))
    return summary, state, history


def report(results, output, inputs):
    original = next(r for r in read_csv(inputs / "original_per_seed_results.csv") if r["model"] == "C_prime" and int(r["seed"]) == 42)
    lines = ["C prime stage imbalance A B C seed 42", "====================================", "",
             "All three models use the same freshly reconstructed frozen image embeddings and identical classifier initialization. Manual growth stage is never a model input.",
             "A uses natural sampling and ordinary cross entropy. B uses natural sampling and within stage group weighted cross entropy. C uses ordinary cross entropy and replacement sampling with the same expected group weights as B.",
             "Weight power is 0.5 with maximum relative weight three. Groups below twenty training images have final weight one. Normalization preserves natural stage mass exactly in expectation. C is soft balance rather than uniform class balance.", "",
             "| Model | Validation Macro F1 | Accuracy | M Healthy recall | M Weed recall | non M Drought recall | Best epoch |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    for r in results:
        lines.append(f"| {r['model']} | {r['macro_f1']:.6f} | {r['accuracy']:.6f} | {r['M_healthy_recall']:.6f} | {r['M_weed_recall']:.6f} | {r['non_M_drought_recall']:.6f} | {r['best_epoch']} |")
    lines += ["", f"Historical C prime seed 42 Macro F1 is {float(original['macro_f1']):.6f}. The newly trained A is the primary control for B and C. Historical extraction and compute differences are recorded separately.",
              "B and C share the same target training distribution in expectation but finite sample gradients replacement variability and optimization differ. No loss weighting is applied to C.",
              "Both loss weights and sampling probabilities depend only on original training labels. No validation errors are used to construct weights and the policy was fixed before inspecting results.",
              "Each model selects its checkpoint by overall unweighted validation Macro F1. Group scores are descriptive secondary diagnostics and do not choose a different checkpoint.",
              "Zero support group recall and F1 are null. Covered group mean and minimum recalls include only S V F M cells with at least twenty validation examples and are not estimates for omitted groups.",
              "One seed on a repeatedly explored validation set cannot establish reliable superiority. No test payload or previous processed feature cache is loaded. Training and sampling counts exclusions rare groups and image repeats are recorded explicitly."]
    (output / "interpretation.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main(args):
    if not os.environ.get("SLURM_JOB_ID") or not torch.cuda.is_available():
        raise RuntimeError("This experiment requires a cloud Slurm GPU allocation")
    args.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(4)
    seed_everything(42)
    device = torch.device("cuda")
    data, rows, weights, inputs = prepare(args, device)
    save_json(args.output / "run_config.json", dict(CONFIG, input_sha256=inputs,
              device=torch.cuda.get_device_name(0), torch_version=str(torch.__version__), slurm_job_id=os.environ["SLURM_JOB_ID"]))
    initial, results, histories = None, [], []
    for name in ("A", "B", "C"):
        result, initial, history = train_one(name, data, rows, weights, args.output, device, initial)
        results.append(result)
        histories.append(history)
        save_csv(args.output / "comparison_results.csv", list(result), results)
    overlap = min(len(histories[0]), len(histories[1]))
    assert [r["batch_order_sha256"] for r in histories[0][:overlap]] == [r["batch_order_sha256"] for r in histories[1][:overlap]]
    report(results, args.output, args.inputs)
    assert all(digest(args.inputs / name) == value for name, value in inputs.items())
    original_hashes = json.loads((args.output / "original_source_hashes.json").read_text())
    assert all(digest(args.raw / name) == value for name, value in original_hashes.items())
    save_json(args.output / "experiment_summary.json", dict(status="completed", models=results,
              identical_initial_classifiers=True, matched_A_B_batch_orders=True,
              original_sources_unchanged=True, inputs_unchanged=True, test_evaluations=0))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name in ("raw", "inputs", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    main(parser.parse_args())
