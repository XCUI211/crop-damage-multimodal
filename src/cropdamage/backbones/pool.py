import argparse
from collections import Counter
from pathlib import Path

from PIL import Image

from ..data.cohort import MANUAL_LABELS, read_label
from ..io import read_csv, write_csv, write_json

POOL_RULE = ("Maize images whose farmer has no image in the validation or test split and whose own file is not "
             "assigned to validation or test. Labels of any kind are ignored so the pool is used without targets")


def describe(raw, stem, assigned):
    label = read_label(raw, stem)
    filename, crop, damage = label["filename"], label.get("crop_name"), label.get("damage")
    if filename in assigned:
        status = f"cohort_{assigned[filename]}"
    elif crop != "maize":
        status = "not_maize"
    elif damage is None:
        status = "maize_without_manual_damage"
    elif damage not in MANUAL_LABELS:
        status = f"maize_other_manual_damage_{damage}"
    else:
        status = "maize_manual_label_not_assigned"
    return dict(filename=filename, farmer_unique_id=str(label.get("farmer_unique_id")), crop_name=str(crop),
                damage=str(damage), status=status)


def readable(path):
    try:
        with Image.open(path) as image:
            return image.size[0] > 0
    except OSError:
        return False


def build_pool(raw, assignments):
    raw = Path(raw)
    assigned = {r["filename"]: r["split"] for r in read_csv(assignments)}
    rows = [describe(raw, path.stem, assigned) for path in sorted((raw / "labels").glob("*.json"))]
    # Farmers seen in validation or test are excluded entirely so no image of a held out farmer reaches pretraining
    held_farmers = {r["farmer_unique_id"] for r in rows if r["status"] in ("cohort_val", "cohort_test")}
    for row in rows:
        reasons = []
        if row["crop_name"] != "maize":
            reasons.append("not_maize")
        if row["status"] in ("cohort_val", "cohort_test"):
            reasons.append("validation_or_test_image")
        elif row["farmer_unique_id"] in held_farmers:
            reasons.append("farmer_in_validation_or_test")
        if row["farmer_unique_id"] == "None":
            reasons.append("missing_farmer")
        if not reasons and not readable(raw / "images" / row["filename"]):
            reasons.append("missing_or_unreadable_image")
        row["pool_exclusion"] = ";".join(reasons)
    pool = [r for r in rows if not r["pool_exclusion"]]
    audit = dict(label_files=len(rows), status_counts=dict(Counter(r["status"] for r in rows)),
                 crop_counts=dict(Counter(r["crop_name"] for r in rows)),
                 pool_exclusion_counts=dict(Counter(r["pool_exclusion"] for r in rows if r["pool_exclusion"])),
                 pool_images=len(pool), pool_status_counts=dict(Counter(r["status"] for r in pool)),
                 pool_farmers=len({r["farmer_unique_id"] for r in pool}), held_out_farmers=len(held_farmers),
                 pool_rule=POOL_RULE,
                 test_use="Test assignments and test farmer identifiers are read only to exclude them from the pool")
    return pool, rows, audit


def main(args):
    pool, rows, audit = build_pool(args.raw, args.assignments)
    args.output.mkdir(parents=True, exist_ok=True)
    write_csv(args.output / "image_status.csv", rows)
    write_json(args.output / "pool_audit.json", audit)
    print("POOL", len(pool), audit["status_counts"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name in ("raw", "assignments", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    main(parser.parse_args())
