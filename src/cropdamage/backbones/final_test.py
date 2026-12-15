import argparse
import platform
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from ..data.cohort import CLASSES, read_cohort, read_label
from ..diagnostics.stacking import bootstrap_indices
from ..io import read_csv, read_json, sha256, write_csv, write_json
from ..metrics import evaluate, group_metrics
from .data import stratified_recall
from .finetune import loader, predict, setup
from .models import create

DIFFERENCE_METRICS = ("macro_f1", "log_loss", "accuracy")
REPORT_METRICS = ("macro_f1", "log_loss", "accuracy", "ece") + tuple(f"{c}_{m}" for c in CLASSES
                                                                      for m in ("precision", "recall", "f1"))


def expected_calibration_error(labels, probabilities, bins):
    confidence, correct = probabilities.max(1), probabilities.argmax(1) == labels
    index = np.minimum((confidence * bins).astype(int), bins - 1)
    return float(sum(abs(correct[index == b].mean() - confidence[index == b].mean()) * (index == b).mean()
                     for b in range(bins) if (index == b).any()))


def with_extent(rows, raw):
    for row in rows:
        row["extent"] = int(read_label(raw, row["filename"]).get("extent") or 0)
    return rows


def load_model(run):
    saved = read_json(run / "run_config.json")
    model, _, _ = create(saved["config"]["backbone"], len(CLASSES))
    model.load_state_dict(torch.load(run / "final_ema.pt", map_location="cpu"))
    return model.cuda(), saved


def predict_rows(model, saved, rows, raw):
    size, norm = saved["input_size"], (saved["mean"], saved["std"])
    return predict(model, loader(rows, SimpleNamespace(raw=raw), size, norm, saved["config"], "none"))


def validation_check(probabilities, run, rows, limits):
    stored = read_csv(run / "predictions.csv")
    if [r["filename"] for r in stored] != [r["filename"] for r in rows]:
        raise ValueError(f"Validation order differs from stored predictions in {run.name}")
    reference = np.array([[float(r[f"probability_{c}"]) for c in CLASSES] for r in stored])
    result = dict(argmax_agreement=float((reference.argmax(1) == probabilities.argmax(1)).mean()),
                  max_probability_difference=float(np.abs(reference - probabilities).max()))
    if (result["argmax_agreement"] < limits["min_argmax_agreement"]
            or result["max_probability_difference"] >= limits["max_probability_difference"]):
        raise RuntimeError(f"Loaded weights do not reproduce stored validation predictions for {run.name} {result}")
    return result


def read_existing(path, rows):
    stored = {r["filename"]: r for r in read_csv(path)}
    if set(stored) != {r["filename"] for r in rows}:
        raise ValueError(f"Test filenames in {path.name} differ from the publisher test split")
    if any(int(stored[r["filename"]]["true_label"]) != r["label"] for r in rows):
        raise ValueError(f"True labels in {path.name} differ from publisher manual labels")
    return np.array([[float(stored[r["filename"]][f"probability_{c}"]) for c in CLASSES] for r in rows])


def model_metrics(name, y, p, rows, bins):
    return dict(model=name, **evaluate(y, p), ece=expected_calibration_error(y, p, bins), **stratified_recall(rows, p))


def difference(y, reference, candidate, replicates):
    def gap(index):
        scores = [[evaluate(y[index], p[index]) for p in group] for group in (reference, candidate)]
        return {m: np.mean([s[m] for s in scores[1]]) - np.mean([s[m] for s in scores[0]]) for m in DIFFERENCE_METRICS}
    point, draws = gap(np.arange(len(y))), [gap(index) for index in replicates]
    result = {}
    for m in DIFFERENCE_METRICS:
        low, high = np.percentile([d[m] for d in draws], [2.5, 97.5])
        result.update({f"{m}_difference": float(point[m]), f"{m}_low": float(low), f"{m}_high": float(high)})
    return result


def group_rows(config, metrics, validation):
    rows = []
    for group, members in config["groups"].items():
        row = dict(group=group, seeds=len(members), validation_macro_f1=validation[group]["macro_f1"],
                   validation_log_loss=validation[group]["log_loss"])
        for m in REPORT_METRICS:
            values = [metrics[name][m] for name in members]
            row.update({f"{m}_mean": float(np.mean(values)),
                        f"{m}_std": float(np.std(values, ddof=1)) if len(values) > 1 else float("nan")})
        row["test_minus_validation_macro_f1"] = row["macro_f1_mean"] - row["validation_macro_f1"]
        rows.append(row)
    return rows


def validation_scores(config, args):
    summary = {(r["model"], r["metric"]): float(r["validation_mean"])
               for r in read_csv(args.existing / Path(config["existing_validation_summary"]).name)}
    result = {}
    for group, members in config["groups"].items():
        if all(m in config["new_models"] for m in members):
            scores = [read_json(args.predictions / config["new_models"][m] / "metrics.json") for m in members]
            result[group] = {k: float(np.mean([s[k] for s in scores])) for k in ("macro_f1", "log_loss")}
        else:
            result[group] = dict(macro_f1=summary[(group, "macro_f1")], log_loss=summary[(group, "loss")])
    return result


def fmt(value, digits=4):
    return "" if value != value else f"{value:.{digits}f}"


def write_summary(output, config, groups, differences, decision, audit):
    lines = ["# Final test", "", config["purpose"], "", config["hypothesis"], "", config["decision_rule"], "",
             "## Decision", "", f"- supported: {decision['supported']}",
             f"- macro F1 difference {fmt(decision['macro_f1_difference'])} interval {fmt(decision['macro_f1_low'])} "
             f"to {fmt(decision['macro_f1_high'])}", "", "## Test split", ""]
    lines += [f"- {k}: {v}" for k, v in audit["test_counts"].items()]
    lines += ["", "## Test scores by model group as mean and sample standard deviation sd over seeds", "",
              "| Group | Seeds | Macro F1 | Log loss | Accuracy | ECE | Validation macro F1 | Test minus validation |",
              "|---|---:|---|---|---|---|---:|---:|"]
    spread = lambda value: f" sd {fmt(value)}" if value == value else ""
    lines += [f"| {g['group']} | {g['seeds']} | " + " | ".join(
        f"{fmt(g[m + '_mean'])}{spread(g[m + '_std'])}" for m in ("macro_f1", "log_loss", "accuracy", "ece"))
        + f" | {fmt(g['validation_macro_f1'])} | {fmt(g['test_minus_validation_macro_f1'])} |" for g in groups]
    lines += ["", "## Differences candidate minus reference with 95 percent farmer bootstrap intervals", "",
              "| Reference | Candidate | Role | Macro F1 | Interval | Log loss | Interval | Accuracy | Interval |",
              "|---|---|---|---:|---|---:|---|---:|---|"]
    lines += [f"| {d['reference']} | {d['candidate']} | {d['role']} | " + " | ".join(
        f"{fmt(d[m + '_difference'])} | {fmt(d[m + '_low'])} to {fmt(d[m + '_high'])}" for m in DIFFERENCE_METRICS)
        + " |" for d in differences]
    lines += ["", "Per class scores, low extent recall, growth stage scores and confusion counts are in the csv files.", ""]
    (output / "summary.md").write_text("\n".join(lines), encoding="utf-8")


def main(args):
    config = read_json(args.config)
    setup(config["seed"])
    args.output.mkdir(parents=True, exist_ok=False)
    val, _ = read_cohort(args.raw, args.assignments, ("val",))
    models, checks = {}, {}
    for name, run in config["new_models"].items():
        models[name] = load_model(args.predictions / run)
        checks[name] = validation_check(predict_rows(*models[name], val, args.raw), args.predictions / run, val,
                                        config["validation_check"])
        print("VALIDATION_REPRODUCED", name, checks[name], flush=True)
    rows, cohort_audit = read_cohort(args.raw, args.assignments, ("train", "val", "test"), allow_test=True)
    test = with_extent([r for r in rows if r["split"] == "test"], args.raw)
    y, farmers = np.array([r["label"] for r in test]), np.array([r["farmer_unique_id"] for r in test])
    probabilities = {name: predict_rows(*models[name], test, args.raw) for name in config["new_models"]}
    probabilities.update({name: read_existing(args.existing / f"{name}.csv", test) for name in config["existing_models"]})
    metrics = {name: model_metrics(name, y, p, test, config["ece_bins"]) for name, p in probabilities.items()}
    stages = [dict(model=name, growth_stage=s, **{k: v[k] for k in ("samples", "macro_f1", "log_loss", "accuracy")})
              for name, p in probabilities.items()
              for s, v in group_metrics(y, p, [r["growth_stage"] for r in test]).items()]
    replicates = bootstrap_indices(farmers, config["bootstrap"], config["seed"])
    members = lambda g: [probabilities[m] for m in config["groups"][g]]
    primary_pairs = config["primary"] if isinstance(config["primary"][0], list) else [config["primary"]]
    differences = [dict(reference=a, candidate=b, role=role, **difference(y, members(a), members(b), replicates))
                   for role, pairs in (("primary", primary_pairs), ("secondary", config["secondary"]))
                   for a, b in pairs]
    primary = differences[0]
    decision = dict(supported=bool(primary["macro_f1_low"] > 0),
                    **{k: primary[k] for k in ("macro_f1_difference", "macro_f1_low", "macro_f1_high")})
    decision["primary_decisions"] = [dict(reference=d["reference"], candidate=d["candidate"],
                                          supported=bool(d["macro_f1_low"] > 0),
                                          **{k: d[k] for k in ("macro_f1_difference", "macro_f1_low", "macro_f1_high")})
                                     for d in differences[:len(primary_pairs)]]
    groups = group_rows(config, metrics, validation_scores(config, args))
    audit = dict(cohort=cohort_audit, validation_reproduction=checks,
                 test_counts=dict(images=len(test), farmers=len(set(farmers.tolist())),
                                  classes=dict(Counter(r["target_class"] for r in test)),
                                  growth_stages=dict(Counter(r["growth_stage"] for r in test)),
                                  extents=dict(Counter(r["extent"] for r in test))),
                 extent_rule="Publisher manual extent field copied as an integer and used only for stratified evaluation",
                 existing_prediction_files={p.name: sha256(p) for p in sorted(args.existing.glob("*.csv"))},
                 weight_files={n: sha256(args.predictions / r / "final_ema.pt") for n, r in config["new_models"].items()})
    for name in config["new_models"]:
        write_csv(args.output / f"test_predictions_{name}.csv", [
            dict(filename=r["filename"], farmer_unique_id=r["farmer_unique_id"], growth_stage=r["growth_stage"],
                 extent=r["extent"], true_label=r["label"], predicted_label=int(p.argmax()),
                 **{f"probability_{c}": float(v) for c, v in zip(CLASSES, p)}) for r, p in zip(test, probabilities[name])])
    write_csv(args.output / "model_metrics.csv", list(metrics.values()))
    write_csv(args.output / "group_summary.csv", groups)
    write_csv(args.output / "differences.csv", differences)
    write_csv(args.output / "growth_stage_metrics.csv", stages)
    write_json(args.output / "decision.json", decision)
    write_json(args.output / "data_audit.json", audit)
    write_json(args.output / "run_config.json", dict(config=config, git_commit=args.git_commit, config_sha256=sha256(args.config),
                                                     assignments_sha256=sha256(args.assignments), python=platform.python_version(),
                                                     torch=torch.__version__, device=torch.cuda.get_device_name(0)))
    write_summary(args.output, config, groups, differences, decision, audit)
    write_json(args.output / "experiment_summary.json", dict(status="completed", test_evaluations=1,
                                                             primary_supported=decision["supported"]))
    print("RUN_COMPLETE", decision, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name in ("config", "raw", "assignments", "output", "predictions", "existing"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--git-commit", required=True)
    main(parser.parse_args())
