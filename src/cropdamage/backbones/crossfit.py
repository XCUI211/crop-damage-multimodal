import argparse
from collections import Counter
from pathlib import Path

import numpy as np

from ..data.cohort import CLASSES
from ..io import read_csv, read_json, write_csv, write_json
from ..metrics import evaluate
from ..protocols import farmer_folds
from . import finetune

FOLD_RULE = ("Training farmers are split into folds balanced by image count. A fold model never trains on any farmer "
             "of its own fold so its predictions there are out of fold. The fixed validation split is predicted by "
             "every fold model so fold predictions can be averaged on validation. Test is never read")


def fold_cohort(read, config, output, members):
    def build(raw, assignments):
        rows, audit = read(raw, assignments)
        train = [r for r in rows if r["split"] == "train"]
        assignment = farmer_folds(train, config["folds"], config["fold_seed"])
        write_csv(output / "fold_assignments.csv", [dict(filename=r["filename"], farmer_unique_id=r["farmer_unique_id"],
                                                         fold=assignment[r["farmer_unique_id"]]) for r in train])
        members["validation"] = {r["filename"] for r in rows if r["split"] == "val"}
        members["out_of_fold"] = {r["filename"] for r in train if assignment[r["farmer_unique_id"]] == config["fold"]}
        # Rows of the held out fold are routed to the prediction set of the unchanged loop and never trained on
        for row in train:
            if row["filename"] in members["out_of_fold"]:
                row["split"] = "val"
        per_fold = Counter(assignment[r["farmer_unique_id"]] for r in train)
        audit.update(crossfit_rule=FOLD_RULE, fold=config["fold"], folds=config["folds"],
                     train_images_before_fold=len(train), fold_images=dict(sorted(per_fold.items())),
                     fold_farmers=dict(sorted(Counter(assignment.values()).items())),
                     out_of_fold_images=len(members["out_of_fold"]),
                     out_of_fold_class_counts=dict(Counter(r["target_class"] for r in train
                                                           if r["filename"] in members["out_of_fold"])),
                     train_images_after_fold=len(train) - len(members["out_of_fold"]),
                     validation_images=len(members["validation"]))
        return rows, audit
    return build


def split_predictions(output, members):
    rows = read_csv(output / "predictions.csv")
    metrics = {}
    for part, names in members.items():
        selected = [r for r in rows if r["filename"] in names]
        write_csv(output / f"{part}_predictions.csv", selected)
        y = np.array([int(r["true_label"]) for r in selected])
        p = np.array([[float(r[f"probability_{c}"]) for c in CLASSES] for r in selected])
        metrics[part] = evaluate(y, p)
    metrics["note"] = "predictions.csv metrics.json and the val columns of history.csv cover out of fold and validation together"
    write_json(output / "crossfit_metrics.json", metrics)
    print("CROSSFIT", {k: round(v["macro_f1"], 4) for k, v in metrics.items() if k != "note"}, flush=True)


def main(args):
    config = read_json(args.config)
    args.output.mkdir(parents=True, exist_ok=True)
    members = {}
    # The step 1 fine tuning loop is reused unchanged and only its cohort reader is swapped
    finetune.cohort_with_extent = fold_cohort(finetune.cohort_with_extent, config, args.output, members)
    finetune.main(args)
    if (args.output / "experiment_summary.json").exists():
        split_predictions(args.output, members)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name in ("config", "raw", "assignments", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--git-commit", required=True)
    parser.add_argument("--time-budget-minutes", type=float, default=215)
    main(parser.parse_args())
