import argparse
import platform
from collections import Counter
from pathlib import Path

import numpy as np
import sklearn

from ..data.cohort import read_cohort, read_label
from ..diagnostics.environment import environment_tables
from ..diagnostics.stacking import bootstrap_indices, cross_fitted, paired, permutations
from ..io import read_json, sha256, write_csv, write_json
from ..metrics import evaluate
from ..protocols import farmer_folds
from .late_fusion import SCORE_KEYS, features, fmt, read_predictions, variants

GROUP_RULES = dict(
    farmer="Publisher label farmer_unique_id as in the main late fusion run",
    capture_month="Year and month of the publisher label capture date so a fold model never sees an image from its held out months",
    location=("Publisher label spatial_location which names the administrative unit of the field so a fold model never sees "
              "an image from its held out locations"))
BOOTSTRAP_RULE = "Intervals resample training farmers under every grouping so only the cross fitting grouping differs"


def group_keys(rows, raw):
    locations = [read_label(raw, r["filename"]).get("spatial_location") for r in rows]
    missing = sum(v in (None, "") for v in locations)
    if missing:
        raise ValueError(f"Missing spatial_location for {missing} images")
    return dict(farmer=[r["farmer_unique_id"] for r in rows], capture_month=[r["date"][:7] for r in rows],
                location=[str(v) for v in locations])


def grouping_audit(keys, train, val):
    result = {}
    for grouping, values in keys.items():
        values = np.array(values)
        seen = set(values[train].tolist())
        assignment = farmer_folds([dict(farmer_unique_id=v) for v in values[train]], 5, 0)
        result[grouping] = dict(rule=GROUP_RULES[grouping], training_groups=len(seen),
                                training_fold_images=dict(sorted(Counter(assignment[v] for v in values[train]).items())),
                                largest_training_group_images=max(Counter(values[train].tolist()).values()),
                                validation_groups=len(set(values[val].tolist())),
                                validation_images_with_group_seen_in_training=int(sum(v in seen for v in values[val])))
    return result


def weather_identity_audit(summary, farmers):
    owners = {}
    for vector, farmer in zip(map(tuple, np.round(summary, 6)), farmers):
        owners.setdefault(vector, set()).add(farmer)
    shared = sum(len(owners[v]) > 1 for v in map(tuple, np.round(summary, 6)))
    return dict(training_images=len(farmers), distinct_weather_summary_vectors=len(owners),
                training_images_whose_weather_summary_is_shared_with_another_farmer=int(shared),
                rule="Summary vectors are compared after rounding to six decimals")


def cross_fit(name, config, blocks, permuted, image, data, groups):
    train = data["train"]
    orders = [None] if not permuted else permutations(len(train), config["shuffles"], config["seed"])
    inner = dict(config, folds=config["train_cross_fit_folds"], repeats=1)
    return np.mean([cross_fitted(features(image, data["tables"], blocks, train, order, permuted), data["y"][train],
                                 groups, name, inner) for order in orders], axis=0)


def comparisons(predictions, data, masks, config, sets):
    y, rows = data["y"][data["train"]], []
    replicates = bootstrap_indices(data["farmers"][data["train"]], config["bootstrap"], config["seed"])
    for grouping in config["groupings"]:
        for name in config["learners"]:
            for feature_set, blocks in sets.items():
                real = predictions[(grouping, name, feature_set, "real")]
                references = {v: predictions[(grouping, name, feature_set, v)] for v in list(variants(blocks))[1:]}
                if feature_set in config["feature_sets"] and feature_set != "image_only":
                    references["image_only"] = predictions[(grouping, name, "image_only", "real")]
                for reference, base in references.items():
                    for subset, mask in masks.items():
                        rows.append(dict(grouping=grouping, learner=name, feature_set=feature_set, reference=reference,
                                         subset=subset, **paired(y, base, real, replicates, mask)))
        print("COMPARED", grouping, flush=True)
    return rows


def verdict(rows, config):
    def gain(grouping):
        return next(r for r in rows if r["grouping"] == grouping and r["learner"] == "gbdt" and r["feature_set"] == "weather"
                    and r["reference"] == "shuffled" and r["subset"] == "all")
    farmer = gain("farmer")
    result = dict(farmer_log_loss_gain=farmer["log_loss_difference"])
    for grouping in config["groupings"][1:]:
        r = gain(grouping)
        result[grouping] = dict(log_loss_gain=r["log_loss_difference"], interval=[r["log_loss_low"], r["log_loss_high"]],
                                leakage=bool(r["log_loss_difference"] > farmer["log_loss_difference"] / 2 or r["log_loss_high"] >= 0))
    return result


def write_summary(output, config, scores, rows, audit, decision):
    lines = ["# Late fusion grouping check", "", config["purpose"], "", config["hypothesis"], "", config["decision_rule"], "",
             BOOTSTRAP_RULE, "", "## Decision", "",
             f"- farmer grouping gbdt weather minus shuffled log loss {fmt(decision['farmer_log_loss_gain'])}"]
    for grouping in config["groupings"][1:]:
        d = decision[grouping]
        lines.append(f"- {grouping}: {fmt(d['log_loss_gain'])} interval {fmt(d['interval'][0])} to {fmt(d['interval'][1])} "
                     f"leakage {d['leakage']}")
    lines += ["", "## Groupings", "", "| Grouping | Training groups | Largest group images | Validation groups | "
              "Validation images in a group seen in training |", "|---|---:|---:|---:|---:|"]
    lines += [f"| {g} | {a['training_groups']} | {a['largest_training_group_images']} | {a['validation_groups']} | "
              f"{a['validation_images_with_group_seen_in_training']} |" for g, a in audit["groupings"].items()]
    lines += ["", "## Training cross fitted scores of real variants", "",
              "| Grouping | Learner | Feature set | Subset | Samples | " + " | ".join(SCORE_KEYS) + " |",
              "|---|---|---|---|---:|" + "---:|" * len(SCORE_KEYS)]
    lines += [f"| {r['grouping']} | {r['learner']} | {r['feature_set']} | {r['subset']} | {r['samples']} | "
              + " | ".join(fmt(r[k]) for k in SCORE_KEYS) + " |" for r in scores if r["variant"] == "real"]
    lines += ["", "## Paired differences real minus reference", "",
              "| Grouping | Learner | Feature set | Reference | Subset | Log loss difference | 95 percent interval | "
              "Macro F1 points | 95 percent interval |", "|---|---|---|---|---|---:|---|---:|---|"]
    lines += [f"| {r['grouping']} | {r['learner']} | {r['feature_set']} | {r['reference']} | {r['subset']} | "
              f"{fmt(r['log_loss_difference'])} | {fmt(r['log_loss_low'])} to {fmt(r['log_loss_high'])} | "
              f"{fmt(r['macro_f1_difference'], 100, 2)} | {fmt(r['macro_f1_low'], 100, 2)} to {fmt(r['macro_f1_high'], 100, 2)} |"
              for r in rows]
    (output / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main(args):
    config = read_json(args.config)
    args.output.mkdir(parents=True, exist_ok=False)
    rows, cohort_audit = read_cohort(args.raw, args.assignments, ("train", "val"))
    _, tables, environment_report = environment_tables(rows, args.raw, config["environment"])
    keys = group_keys(rows, args.raw)
    data = dict(tables=tables, y=np.array([r["label"] for r in rows]), stage=np.array([r["growth_stage"] for r in rows]),
                farmers=np.array([r["farmer_unique_id"] for r in rows]),
                train=np.flatnonzero([r["split"] == "train" for r in rows]),
                val=np.flatnonzero([r["split"] == "val" for r in rows]))
    train = data["train"]
    runs = [args.predictions / name for name in config["crossfit_runs"]]
    image, extents = read_predictions([r / "out_of_fold_predictions.csv" for r in runs], [rows[i]["filename"] for i in train],
                                      data["y"][train].tolist())
    y = data["y"][train]
    masks = dict(all=None, stage_M=data["stage"][train] == "M",
                 drought_low_extent=(y == 1) & np.isin(extents, config["low_extents"]))
    sets = dict(config["feature_sets"], **config["image_free_sets"])
    predictions, scores = {}, []
    for grouping in config["groupings"]:
        groups = np.array(keys[grouping])[train]
        for name in config["learners"]:
            for feature_set, blocks in sets.items():
                inputs = image if feature_set in config["feature_sets"] else image[:, :0]
                for variant, permuted in variants(blocks).items():
                    p = predictions[(grouping, name, feature_set, variant)] = cross_fit(name, config, blocks, permuted,
                                                                                       inputs, data, groups)
                    for subset, mask in masks.items():
                        keep = slice(None) if mask is None else mask
                        score = evaluate(y[keep], p[keep])
                        scores.append(dict(grouping=grouping, learner=name, feature_set=feature_set, variant=variant,
                                           subset=subset, **{k: score[k] for k in ("samples",) + SCORE_KEYS}))
                    print("FIT", grouping, name, feature_set, variant, round(evaluate(y, p)["macro_f1"], 4), flush=True)
    rows_out = comparisons(predictions, data, masks, config, sets)
    decision = verdict(rows_out, config)
    audit = dict(cohort=cohort_audit, environment=environment_report, bootstrap_rule=BOOTSTRAP_RULE,
                 groupings=grouping_audit(keys, train, data["val"]),
                 weather_identity=weather_identity_audit(tables["summary"][train], data["farmers"][train]),
                 subset_counts={s: int(len(y) if m is None else m.sum()) for s, m in masks.items()},
                 prediction_files={(r / "out_of_fold_predictions.csv").relative_to(args.predictions).as_posix():
                                   sha256(r / "out_of_fold_predictions.csv") for r in runs})
    write_csv(args.output / "grouping_scores.csv", scores)
    write_csv(args.output / "grouping_comparisons.csv", rows_out)
    write_json(args.output / "decision.json", decision)
    write_json(args.output / "data_audit.json", audit)
    write_json(args.output / "run_config.json", dict(config=config, git_commit=args.git_commit, config_sha256=sha256(args.config),
                                                     assignments_sha256=sha256(args.assignments), python=platform.python_version(),
                                                     sklearn=sklearn.__version__, numpy=np.__version__))
    write_summary(args.output, config, scores, rows_out, audit, decision)
    write_json(args.output / "experiment_summary.json", dict(status="completed", test_evaluations=0, validation_scored=False))
    print("RUN_COMPLETE", {g: decision[g]["leakage"] for g in config["groupings"][1:]}, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name in ("config", "raw", "assignments", "output", "predictions"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--git-commit", required=True)
    main(parser.parse_args())
