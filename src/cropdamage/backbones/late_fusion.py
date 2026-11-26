import argparse
import platform
from pathlib import Path

import numpy as np
import sklearn

from ..data.cohort import CLASSES, read_cohort
from ..diagnostics.environment import environment_tables
from ..diagnostics.stacking import bootstrap_indices, cross_fitted, learner, paired, permutations
from ..io import read_csv, read_json, sha256, write_csv, write_json
from ..metrics import evaluate

INPUT_RULE = ("Image inputs are natural log probabilities clipped at 1e-6 from the five cross fitting runs. Training rows "
              "use the out of fold prediction of the one fold model that never trained on that farmer. Validation rows are "
              "fused once per fold model and the fused probabilities are averaged over the five fold models")
SHUFFLE_RULE = ("Shuffled variants permute the named environment blocks across images within training and separately within "
                "validation so the fusion keeps its inputs and capacity but loses the pairing of image and environment")
EVALUATION_RULE = ("Validation scores come from fusion models fitted on all training rows. Training scores come from farmer "
                   "grouped cross fitting of the fusion model inside the training rows")
SCORE_KEYS = ("macro_f1", "log_loss", "accuracy", "drought_precision", "drought_recall")


def read_predictions(paths, order, labels):
    rows = {}
    for path in paths:
        for row in read_csv(path):
            if row["filename"] in rows:
                raise ValueError(f"Duplicate prediction for {row['filename']}")
            rows[row["filename"]] = row
    if set(rows) != set(order) or any(int(rows[f]["true_label"]) != y for f, y in zip(order, labels)):
        raise ValueError(f"Prediction rows or labels do not match the cohort in {paths}")
    probabilities = np.array([[float(rows[f][f"probability_{c}"]) for c in CLASSES] for f in order])
    return np.log(np.clip(probabilities, 1e-6, 1.0)), [rows[f]["extent"] for f in order]


def features(image, tables, blocks, index, order=None, permuted=()):
    parts = [tables[b][index][order] if b in permuted else tables[b][index] for b in blocks]
    return np.concatenate([image] + parts, axis=1)


def variants(blocks):
    result = dict(real=())
    if blocks:
        result["shuffled"] = tuple(blocks)
    if "summary" in blocks and len(blocks) > 1:
        result["weather_shuffled"] = ("summary",)
    return result


def fuse(name, config, blocks, permuted, data):
    train, val = data["train"], data["val"]
    orders = [(None, None)]
    if permuted:
        orders = list(zip(permutations(len(train), config["shuffles"], config["seed"]),
                          permutations(len(val), config["shuffles"], config["seed"] + 1)))
    inner = dict(config, folds=config["train_cross_fit_folds"], repeats=1)
    validation, training = [], []
    for train_order, val_order in orders:
        x = features(data["train_image"], data["tables"], blocks, train, train_order, permuted)
        model = learner(name, config, config["seed"]).fit(x, data["y"][train])
        validation.append(np.mean([model.predict_proba(features(image, data["tables"], blocks, val, val_order, permuted))
                                   for image in data["val_images"]], axis=0))
        training.append(cross_fitted(x, data["y"][train], data["farmers"][train], name, inner))
    return dict(validation=np.mean(validation, axis=0), training=np.mean(training, axis=0))


def subsets(data, index, extents, config):
    y, stage = data["y"][index], data["stage"][index]
    drought = (y == CLASSES.index("drought")) & np.isin(extents, config["low_extents"])
    return dict(all=None, stage_M=stage == "M", drought_low_extent=drought)


def score_rows(predictions, data, masks):
    rows = []
    for (evaluation, name, feature_set, variant), p in predictions.items():
        y = data["y"][data["val" if evaluation == "validation" else "train"]]
        for subset, mask in masks[evaluation].items():
            keep = slice(None) if mask is None else mask
            score = evaluate(y[keep], p[keep])
            rows.append(dict(evaluation=evaluation, learner=name, feature_set=feature_set, variant=variant, subset=subset,
                             **{k: score[k] for k in ("samples",) + SCORE_KEYS}))
    return rows


def comparison_rows(predictions, data, masks, config):
    rows = []
    for evaluation in ("validation", "training"):
        index = data["val" if evaluation == "validation" else "train"]
        y, replicates = data["y"][index], bootstrap_indices(data["farmers"][index], config["bootstrap"], config["seed"])
        for name in config["learners"]:
            base = predictions[(evaluation, name, "image_only", "real")]
            references = {("image_only", "real", "no_fusion"): (data["raw"][evaluation], base)}
            for feature_set, blocks in config["feature_sets"].items():
                for variant in list(variants(blocks))[1:]:
                    real = predictions[(evaluation, name, feature_set, "real")]
                    references[(feature_set, "real", "image_only")] = (base, real)
                    references[(feature_set, "real", variant)] = (predictions[(evaluation, name, feature_set, variant)], real)
            for (feature_set, _, reference), (a, b) in references.items():
                for subset, mask in masks[evaluation].items():
                    rows.append(dict(evaluation=evaluation, learner=name, feature_set=feature_set, reference=reference,
                                     subset=subset, **paired(y, a, b, replicates, mask)))
        print("COMPARED", evaluation, flush=True)
    return rows


def verdict(rows, feature_set, subset, references):
    def find(evaluation, reference, subset_name):
        return next(r for r in rows if r["evaluation"] == evaluation and r["learner"] == "logistic"
                    and r["feature_set"] == feature_set and r["reference"] == reference and r["subset"] == subset_name)
    checks = {f"validation_{r}_interval_below_zero": find("validation", r, subset)["log_loss_high"] < 0 for r in references}
    checks.update({f"training_{r}_difference_below_zero": find("training", r, subset)["log_loss_difference"] < 0
                   for r in references})
    checks["validation_overall_log_loss_not_worse"] = find("validation", "image_only", "all")["log_loss_low"] <= 0
    return dict(feature_set=feature_set, subset=subset, references=list(references), checks=checks,
                supported=all(checks.values()))


def fmt(value, scale=1.0, digits=4):
    return f"{value * scale:.{digits}f}"


def write_summary(output, config, scores, comparisons, verdicts):
    lines = ["# Late fusion on DINOv2 cross fitted predictions", "", config["purpose"], "", INPUT_RULE, "", SHUFFLE_RULE, "",
             EVALUATION_RULE, "", "## Prespecified hypotheses", ""]
    lines += [f"- {k}: {v}" for k, v in config["hypotheses"].items()]
    lines += ["", config["decision_rule"], "", "## Verdicts", ""]
    for key, v in verdicts.items():
        lines.append(f"- {key}: {'supported' if v['supported'] else 'not supported'} "
                     + "; ".join(f"{c} {ok}" for c, ok in v["checks"].items()))
    lines += ["", "## Scores of real variants", "", "| Evaluation | Learner | Feature set | Subset | Samples | Macro F1 | "
              "Log loss | Accuracy | Drought precision | Drought recall |", "|---|---|---|---|---:|---:|---:|---:|---:|---:|"]
    lines += [f"| {r['evaluation']} | {r['learner']} | {r['feature_set']} | {r['subset']} | {r['samples']} | "
              + " | ".join(fmt(r[k]) for k in SCORE_KEYS) + " |" for r in scores if r["variant"] in ("real", "raw")]
    lines += ["", "## Paired differences with farmer bootstrap intervals", "",
              "Differences are the real fusion minus the reference. Negative log loss differences are improvements. "
              "Macro F1 differences are in percentage points.", "",
              "| Evaluation | Learner | Feature set | Reference | Subset | Log loss difference | 95 percent interval | "
              "Macro F1 points | 95 percent interval |", "|---|---|---|---|---|---:|---|---:|---|"]
    lines += [f"| {r['evaluation']} | {r['learner']} | {r['feature_set']} | {r['reference']} | {r['subset']} | "
              f"{fmt(r['log_loss_difference'])} | {fmt(r['log_loss_low'])} to {fmt(r['log_loss_high'])} | "
              f"{fmt(r['macro_f1_difference'], 100, 2)} | {fmt(r['macro_f1_low'], 100, 2)} to "
              f"{fmt(r['macro_f1_high'], 100, 2)} |" for r in comparisons]
    lines += ["", "Validation contains 83 farmers so small effects may remain undetected. The drought low extent subset "
              "holds one true class so its accuracy equals drought recall and its macro F1 is not meaningful."]
    (output / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_predictions(output, predictions, data, names):
    for evaluation in ("validation", "training"):
        index = data["val" if evaluation == "validation" else "train"]
        rows = [dict(filename=names[i], true_label=int(data["y"][i])) for i in index]
        for (e, name, feature_set, variant), p in predictions.items():
            if e == evaluation and variant in ("real", "raw"):
                for row, values in zip(rows, p):
                    row.update({f"{name}_{feature_set}_{c}": float(v) for c, v in zip(CLASSES, values)})
        write_csv(output / f"{evaluation}_fused_predictions.csv", rows)


def main(args):
    config = read_json(args.config)
    args.output.mkdir(parents=True, exist_ok=False)
    rows, audit = read_cohort(args.raw, args.assignments, ("train", "val"))
    _, tables, environment_report = environment_tables(rows, args.raw, config["environment"])
    names = [r["filename"] for r in rows]
    data = dict(tables=tables, y=np.array([r["label"] for r in rows]), stage=np.array([r["growth_stage"] for r in rows]),
                farmers=np.array([r["farmer_unique_id"] for r in rows]),
                train=np.flatnonzero([r["split"] == "train" for r in rows]),
                val=np.flatnonzero([r["split"] == "val" for r in rows]))
    runs = [args.predictions / name for name in config["crossfit_runs"]]
    order = {s: [names[i] for i in data[s]] for s in ("train", "val")}
    labels = {s: data["y"][data[s]].tolist() for s in ("train", "val")}
    data["train_image"], train_extents = read_predictions([r / "out_of_fold_predictions.csv" for r in runs],
                                                          order["train"], labels["train"])
    val_inputs = [read_predictions([r / "validation_predictions.csv"], order["val"], labels["val"]) for r in runs]
    data["val_images"] = [image for image, _ in val_inputs]
    data["raw"] = dict(validation=np.mean([np.exp(i) for i in data["val_images"]], axis=0), training=np.exp(data["train_image"]))
    masks = dict(validation=subsets(data, data["val"], val_inputs[0][1], config),
                 training=subsets(data, data["train"], train_extents, config))
    predictions = {(e, "image", "no_fusion", "raw"): p for e, p in data["raw"].items()}
    for name in config["learners"]:
        for feature_set, blocks in config["feature_sets"].items():
            for variant, permuted in variants(blocks).items():
                for evaluation, p in fuse(name, config, blocks, permuted, data).items():
                    predictions[(evaluation, name, feature_set, variant)] = p
                print("FUSED", name, feature_set, variant,
                      round(evaluate(data["y"][data["val"]], predictions[("validation", name, feature_set, variant)])["macro_f1"], 4),
                      flush=True)
    scores = score_rows(predictions, data, masks)
    comparisons = comparison_rows(predictions, data, masks, config)
    verdicts = dict(H1_weather_low_extent_drought=verdict(comparisons, "weather", "drought_low_extent", ("image_only", "shuffled")),
                    H2_environment_mature_stage=verdict(comparisons, "all", "stage_M", ("image_only", "weather_shuffled")))
    write_csv(args.output / "fusion_scores.csv", scores)
    write_csv(args.output / "fusion_comparisons.csv", comparisons)
    write_predictions(args.output, predictions, data, names)
    write_json(args.output / "verdicts.json", verdicts)
    write_json(args.output / "data_audit.json", dict(
        cohort=audit, environment=environment_report, input_rule=INPUT_RULE, shuffle_rule=SHUFFLE_RULE,
        evaluation_rule=EVALUATION_RULE, training_rows=len(data["train"]), validation_rows=len(data["val"]),
        subset_counts={e: {s: int(len(data["train" if e == "training" else "val"])) if m is None else int(m.sum())
                           for s, m in v.items()} for e, v in masks.items()},
        prediction_files={p.relative_to(args.predictions).as_posix(): sha256(p) for r in runs
                          for p in (r / "out_of_fold_predictions.csv", r / "validation_predictions.csv")}))
    write_json(args.output / "run_config.json", dict(config=config, git_commit=args.git_commit, config_sha256=sha256(args.config),
                                                     assignments_sha256=sha256(args.assignments), python=platform.python_version(),
                                                     sklearn=sklearn.__version__, numpy=np.__version__))
    write_summary(args.output, config, scores, comparisons, verdicts)
    write_json(args.output / "experiment_summary.json", dict(status="completed", test_evaluations=0, verdicts={
        k: v["supported"] for k, v in verdicts.items()}))
    print("RUN_COMPLETE", {k: v["supported"] for k, v in verdicts.items()}, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name in ("config", "raw", "assignments", "output", "predictions"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--git-commit", required=True)
    main(parser.parse_args())
