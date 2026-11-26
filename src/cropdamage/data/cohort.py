import json
from collections import Counter, defaultdict
from pathlib import Path

from ..io import read_csv

CLASSES = ("healthy", "drought", "weed")
MANUAL_LABELS = {"G": "healthy", "DR": "drought", "WD": "weed"}
STAGES = ("S", "V", "F", "M")
FIELD_RULES = {
    "sample_id": "Publisher image filename without suffix used as identity only",
    "split": "Existing farmer grouped assignment copied without reassignment",
    "target_class": "Manual publisher damage code mapped G healthy DR drought WD weed",
    "label": "Index of target_class in CLASSES",
    "farmer_unique_id": "Publisher label farmer_unique_id as text",
    "site_id": "Publisher label site_id as text",
    "date": "Publisher label capture date kept as reported",
    "growth_stage": "Publisher manual growth_stage used for grouping and optional inputs",
    "season": "Publisher label season",
}


def read_label(raw, filename):
    value = json.loads((Path(raw) / "labels" / (Path(filename).stem + ".json")).read_text(encoding="utf-8"))
    if not isinstance(value, list) or len(value) != 1:
        raise ValueError(f"Unexpected label structure for {filename}")
    return value[0]


def read_cohort(raw, assignments, splits=("train", "val"), allow_test=False):
    assigned = read_csv(assignments)
    if len({r["filename"] for r in assigned}) != len(assigned):
        raise ValueError("Duplicate filename in split assignments")
    if "test" in splits and not allow_test:
        raise ValueError("Test samples are locked unless allow_test is set for the final evaluation")
    selected = [r for r in assigned if r["split"] in splits]
    rows, damage_codes = [], Counter()
    for fixed in selected:
        label = read_label(raw, fixed["filename"])
        damage_codes[str(label.get("damage"))] += 1
        if label["filename"] != fixed["filename"]:
            raise ValueError(f"Label filename mismatch for {fixed['filename']}")
        if label.get("crop_name") != "maize" or label.get("damage") not in MANUAL_LABELS:
            raise ValueError(f"Unsupported crop or manual damage code for {fixed['filename']}")
        if label.get("growth_stage") not in STAGES:
            raise ValueError(f"Missing or unexpected growth stage for {fixed['filename']}")
        if not (Path(raw) / "images" / fixed["filename"]).is_file():
            raise FileNotFoundError(fixed["filename"])
        target = MANUAL_LABELS[label["damage"]]
        rows.append(dict(sample_id=Path(fixed["filename"]).stem, filename=fixed["filename"], split=fixed["split"],
                         target_class=target, label=CLASSES.index(target),
                         farmer_unique_id=str(label["farmer_unique_id"]), site_id=str(label["site_id"]),
                         date=str(label["date"]), growth_stage=label["growth_stage"],
                         season=str(label.get("season"))))
    check_farmer_separation(rows)
    audit = dict(assignment_rows=len(assigned), requested_splits=list(splits), rows_after_split_filter=len(selected),
                 excluded_by_split_filter=len(assigned) - len(selected),
                 split_filter_reason="Only requested splits are read and test is locked",
                 rows_after_label_checks=len(rows), excluded_by_label_checks=0,
                 label_check_policy="Abort on any unsupported label instead of silently excluding",
                 manual_damage_codes=dict(damage_codes), automatic_probabilities_used=False,
                 split_counts=dict(Counter(r["split"] for r in rows)),
                 class_counts={s: dict(Counter(r["target_class"] for r in rows if r["split"] == s)) for s in splits},
                 field_rules=FIELD_RULES)
    return rows, audit


def check_farmer_separation(rows):
    splits = defaultdict(set)
    for row in rows:
        splits[row["farmer_unique_id"]].add(row["split"])
    shared = sorted(f for f, s in splits.items() if len(s) > 1)
    if shared:
        raise ValueError(f"Farmers appear in more than one split {shared[:5]}")
