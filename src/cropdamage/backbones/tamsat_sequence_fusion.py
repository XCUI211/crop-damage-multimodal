import argparse
import platform
from pathlib import Path

import numpy as np
import sklearn

from ..data.cohort import read_cohort
from ..diagnostics.environment import environment_tables
from ..diagnostics.stacking import bootstrap_indices, paired
from ..diagnostics.weather_models import shuffle_days
from ..io import read_json, sha256, write_csv, write_json
from ..metrics import evaluate
from .late_fusion import SCORE_KEYS, fmt, fuse, read_predictions, variants
from .late_fusion_grouping import cross_fit, group_keys, grouping_audit

TRAINING = ("farmer", "capture_month", "location")


def tamsat_tables(tables, sequences, config):
    if sequences.shape[1] % config["bin_days"]:
        raise ValueError("Sequence length must be a multiple of bin_days")
    rain = sequences[:, :, 0]
    shuffled = shuffle_days(sequences, config["seed"])[:, :, 0]
    bins = lambda x: np.log1p(x.reshape(len(x), -1, config["bin_days"]).sum(axis=2))
    tables.update(tamsat_daily=np.log1p(rain), tamsat_daily_day_shuffled=np.log1p(shuffled),
                  tamsat_bins=bins(rain), tamsat_bins_day_shuffled=bins(shuffled))
    return dict(minimum_mm=float(rain.min()), maximum_mm=float(rain.max()), zero_day_fraction=float((rain == 0).mean()),
                mean_60_day_total_mm=float(rain.sum(axis=1).mean()), rules=config["representation_rules"])


def references(feature_set):
    result = dict(image_only=("image_only", "real"), sample_shuffled=(feature_set, "shuffled"))
    if feature_set in ("tamsat_bins", "tamsat_daily"):
        result.update(day_shuffled=(feature_set + "_day_shuffled", "real"), totals=("tamsat_totals", "real"))
    return result


def comparisons(predictions, data, masks, config):
    rows = []
    for evaluation in ("validation",) + TRAINING:
        index = data["val" if evaluation == "validation" else "train"]
        part = "validation" if evaluation == "validation" else "training"
        y, replicates = data["y"][index], data["replicates"][part]
        for name in config["learners"]:
            for feature_set in ("tamsat_totals", "tamsat_bins", "tamsat_daily"):
                real = predictions[(evaluation, name, feature_set, "real")]
                for reference, (other, variant) in references(feature_set).items():
                    for subset, mask in masks[part].items():
                        rows.append(dict(evaluation=evaluation, learner=name, feature_set=feature_set, reference=reference,
                                         subset=subset, **paired(y, predictions[(evaluation, name, other, variant)], real,
                                                                 replicates, mask)))
        print("COMPARED", evaluation, flush=True)
    return rows


def verdicts(rows, config):
    def interval_high(evaluation, reference):
        return next(r["log_loss_high"] for r in rows if r["evaluation"] == evaluation and r["learner"] == "gbdt"
                    and r["feature_set"] == "tamsat_bins" and r["reference"] == reference and r["subset"] == "all")
    result = {}
    for key, reference in (("H_order", "day_shuffled"), ("H_beyond_totals", "totals")):
        checks = {e: interval_high(e, reference) < 0 for e in ("validation",) + tuple(config["groupings"])}
        result[key] = dict(reference=reference, interval_below_zero=checks, supported=all(checks.values()))
    return result


def write_summary(output, config, scores, rows, decision, audit):
    lines = ["# TAMSAT rainfall sequence fusion", "", config["purpose"], ""]
    lines += [f"- {k}: {v}" for k, v in config["hypotheses"].items()]
    lines += ["", config["decision_rule"], "", "## Representations", ""]
    lines += [f"- {k}: {v}" for k, v in config["representation_rules"].items()]
    lines += ["", "## Verdicts", ""]
    lines += [f"- {k}: {'supported' if v['supported'] else 'not supported'} {v['interval_below_zero']}" for k, v in decision.items()]
    lines += ["", "## Groupings", "", "| Grouping | Training groups | Validation images in a group seen in training |", "|---|---:|---:|"]
    lines += [f"| {g} | {a['training_groups']} | {a['validation_images_with_group_seen_in_training']} |"
              for g, a in audit["groupings"].items()]
    lines += ["", "## Scores of real variants", "", "| Evaluation | Learner | Feature set | Subset | Samples | "
              + " | ".join(SCORE_KEYS) + " |", "|---|---|---|---|---:|" + "---:|" * len(SCORE_KEYS)]
    lines += [f"| {r['evaluation']} | {r['learner']} | {r['feature_set']} | {r['subset']} | {r['samples']} | "
              + " | ".join(fmt(r[k]) for k in SCORE_KEYS) + " |" for r in scores if r["variant"] == "real"]
    lines += ["", "## Paired differences real minus reference", "", "| Evaluation | Learner | Feature set | Reference | Subset | "
              "Log loss difference | 95 percent interval | Macro F1 points | 95 percent interval |", "|---|---|---|---|---|---:|---|---:|---|"]
    lines += [f"| {r['evaluation']} | {r['learner']} | {r['feature_set']} | {r['reference']} | {r['subset']} | "
              f"{fmt(r['log_loss_difference'])} | {fmt(r['log_loss_low'])} to {fmt(r['log_loss_high'])} | "
              f"{fmt(r['macro_f1_difference'], 100, 2)} | {fmt(r['macro_f1_low'], 100, 2)} to {fmt(r['macro_f1_high'], 100, 2)} |"
              for r in rows]
    (output / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main(args):
    config = read_json(args.config)
    args.output.mkdir(parents=True, exist_ok=False)
    rows, cohort_audit = read_cohort(args.raw, args.assignments, ("train", "val"))
    sequences, tables, environment_report = environment_tables(rows, args.raw, config["environment"])
    tamsat_audit = tamsat_tables(tables, sequences, config)
    keys = group_keys(rows, args.raw)
    data = dict(tables=tables, y=np.array([r["label"] for r in rows]), stage=np.array([r["growth_stage"] for r in rows]),
                farmers=np.array([r["farmer_unique_id"] for r in rows]),
                train=np.flatnonzero([r["split"] == "train" for r in rows]),
                val=np.flatnonzero([r["split"] == "val" for r in rows]))
    runs = [args.predictions / name for name in config["crossfit_runs"]]
    names = {s: [rows[i]["filename"] for i in data[s]] for s in ("train", "val")}
    data["train_image"], train_extents = read_predictions([r / "out_of_fold_predictions.csv" for r in runs], names["train"],
                                                          data["y"][data["train"]].tolist())
    val_inputs = [read_predictions([r / "validation_predictions.csv"], names["val"], data["y"][data["val"]].tolist())
                  for r in runs]
    data["val_images"] = [image for image, _ in val_inputs]
    masks = {}
    for part, index, extents in (("validation", data["val"], val_inputs[0][1]), ("training", data["train"], train_extents)):
        y = data["y"][index]
        masks[part] = dict(all=None, stage_M=data["stage"][index] == "M",
                           drought_low_extent=(y == 1) & np.isin(extents, config["low_extents"]))
    data["replicates"] = {part: bootstrap_indices(data["farmers"][data[s]], config["bootstrap"], config["seed"])
                          for part, s in (("validation", "val"), ("training", "train"))}
    groups = {g: np.array(keys[g])[data["train"]] for g in config["groupings"]}
    predictions, scores = {}, []
    for name in config["learners"]:
        for feature_set, blocks in config["feature_sets"].items():
            for variant, permuted in variants(blocks).items():
                fused = fuse(name, config, blocks, permuted, data)
                result = dict(validation=fused["validation"], farmer=fused["training"])
                for grouping in config["groupings"]:
                    result[grouping] = cross_fit(name, config, blocks, permuted, data["train_image"], data, groups[grouping])
                for evaluation, p in result.items():
                    predictions[(evaluation, name, feature_set, variant)] = p
                    part = "validation" if evaluation == "validation" else "training"
                    y = data["y"][data["val" if part == "validation" else "train"]]
                    for subset, mask in masks[part].items():
                        keep = slice(None) if mask is None else mask
                        score = evaluate(y[keep], p[keep])
                        scores.append(dict(evaluation=evaluation, learner=name, feature_set=feature_set, variant=variant,
                                           subset=subset, **{k: score[k] for k in ("samples",) + SCORE_KEYS}))
                print("FUSED", name, feature_set, variant, {e: round(evaluate(
                    data["y"][data["val" if e == "validation" else "train"]], p)["log_loss"], 4) for e, p in result.items()},
                    flush=True)
    rows_out = comparisons(predictions, data, masks, config)
    decision = verdicts(rows_out, config)
    audit = dict(cohort=cohort_audit, environment=environment_report, tamsat=tamsat_audit,
                 groupings=grouping_audit(keys, data["train"], data["val"]),
                 subset_counts={p: {s: int(len(data["val" if p == "validation" else "train"]) if m is None else m.sum())
                                    for s, m in v.items()} for p, v in masks.items()},
                 prediction_files={p.relative_to(args.predictions).as_posix(): sha256(p) for r in runs
                                   for p in (r / "out_of_fold_predictions.csv", r / "validation_predictions.csv")})
    write_csv(args.output / "sequence_scores.csv", scores)
    write_csv(args.output / "sequence_comparisons.csv", rows_out)
    write_json(args.output / "verdicts.json", decision)
    write_json(args.output / "data_audit.json", audit)
    write_json(args.output / "run_config.json", dict(config=config, git_commit=args.git_commit, config_sha256=sha256(args.config),
                                                     assignments_sha256=sha256(args.assignments), python=platform.python_version(),
                                                     sklearn=sklearn.__version__, numpy=np.__version__))
    write_summary(args.output, config, scores, rows_out, decision, audit)
    write_json(args.output / "experiment_summary.json", dict(status="completed", test_evaluations=0,
                                                             verdicts={k: v["supported"] for k, v in decision.items()}))
    print("RUN_COMPLETE", {k: v["supported"] for k, v in decision.items()}, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name in ("config", "raw", "assignments", "output", "predictions"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--git-commit", required=True)
    main(parser.parse_args())
