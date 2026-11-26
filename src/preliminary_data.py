import csv
import hashlib
import json
from collections import Counter, defaultdict
from datetime import date, timedelta
from pathlib import Path

import numpy as np


ALLOWED_SPLITS = {"train", "val"}
LABELS = {"healthy": 0, "drought": 1, "weed": 2}
WEATHER_FEATURES = [f"temp_d{d}" for d in range(10, 0, -1)] + [f"rain_d{d}" for d in range(10, 0, -1)]
SAR_FEATURES = ["sentinel_vv", "sentinel_vh", "sentinel_age_days"]
METADATA = ["filename", "split", "target_class", "farmer_unique_id"]


def save_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def save_csv(path, fields, rows):
    with Path(path).open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows({field: row[field] for field in fields} for row in rows)


def read_allowed(path):
    rows = []
    skipped = 0
    digest = hashlib.sha256()
    with Path(path).open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.reader(handle)
        fields = next(reader)
        assert len(fields) == len(set(fields))
        split_index = fields.index("split")
        for cells in reader:
            # Inspect only the split selector before constructing an allowed sample
            split = cells[split_index]
            if split == "test":
                skipped += 1
                continue
            if split not in ALLOWED_SPLITS:
                raise ValueError("Unrecognized split in " + str(path))
            assert len(cells) == len(fields)
            row = dict(zip(fields, cells))
            assert row["split"] in ALLOWED_SPLITS
            rows.append(row)
            digest.update((json.dumps(row, sort_keys=True) + "\n").encode())
    return rows, {"allowed_rows": len(rows), "rows_rejected_by_split_gate": skipped,
                  "allowed_rows_sha256": digest.hexdigest(), "columns": fields}


def assert_allowed(rows, split=None):
    assert rows, "No eligible rows"
    assert all(r["split"] in ALLOWED_SPLITS for r in rows)
    if split is not None:
        assert split in ALLOWED_SPLITS
        assert all(r["split"] == split for r in rows)
    assert len(rows) == len({r["filename"] for r in rows})


def numerical(value):
    try:
        result = float(value)
        return result if np.isfinite(result) else None
    except (TypeError, ValueError):
        return None


def weather_vector(sample, group):
    failures = []
    offsets = [numerical(r["day_offset"]) for r in group]
    if Counter(offsets) != Counter(range(1, 11)):
        failures.append("one_row_per_required_offset")
    if len(offsets) != len(set(offsets)):
        failures.append("duplicate_day_offset")
    if len(group) != 10:
        failures.append("exactly_ten_rows")
    for field, sample_field in (("split", "split"), ("farmer_unique_id", "farmer_unique_id"),
                                ("site_id", "site_id"), ("image_date", "date")):
        values = {r[field] for r in group}
        if len(values) != 1:
            failures.append(field + "_inconsistent")
        if values != {sample[sample_field]}:
            failures.append(field + "_sample_mismatch")
    if any(r.get("target_class", sample["target_class"]) != sample["target_class"] for r in group):
        failures.append("label_mismatch")
    if any(r["failure_reason"].strip() for r in group):
        failures.append("source_failure_reason")
    if any(numerical(r[field]) is None for r in group for field in ("temperature", "rainfall")):
        failures.append("missing_or_nonfinite_weather")
    for row, offset in zip(group, offsets):
        try:
            correct = date.fromisoformat(row["image_date"]) - timedelta(days=offset)
            if date.fromisoformat(row["weather_date"]) != correct:
                raise ValueError("Date mismatch")
        except (ValueError, TypeError, OverflowError):
            failures.append("weather_date_offset_mismatch")
            break
    if failures:
        return None, sorted(set(failures))
    by_day = {int(float(r["day_offset"])): r for r in group}
    values = [float(by_day[d][field]) for field in ("temperature", "rainfall") for d in range(10, 0, -1)]
    assert len(values) == 20 and np.isfinite(values).all()
    return values, []


def sar_vector(sample, group):
    if len(group) != 1:
        return None, ["sar_row_count_not_one"]
    row = group[0]
    failures = []
    for field in ("split", "farmer_unique_id", "site_id"):
        if row[field] != sample[field]:
            failures.append("sar_" + field + "_mismatch")
    if row.get("target_class", sample["target_class"]) != sample["target_class"]:
        failures.append("sar_label_mismatch")
    values = [numerical(row[field]) for field in SAR_FEATURES]
    if any(v is None for v in values):
        failures.append("sar_missing_or_nonfinite")
    if row.get("failure_reason", "").strip():
        failures.append("sar_source_failure")
    try:
        age = (date.fromisoformat(sample["date"]) - date.fromisoformat(row["sentinel_date"])).days
        if age != values[2] or not 1 <= age <= 12:
            raise ValueError("Invalid prepared SAR interval")
    except (ValueError, TypeError):
        failures.append("sar_interval_inconsistent_with_prepared_rule")
    return (None, failures) if failures else (values, [])


def prepare(root, output):
    samples, sample_audit = read_allowed(root / "processed/sample.csv")
    weather, weather_audit = read_allowed(root / "processed/weather_daily.csv")
    sar, sar_audit = read_allowed(root / "processed/sar_features.csv")
    assignments, assignment_audit = read_allowed(root / "processed/split_assignments.csv")
    assert_allowed(samples)
    assert_allowed(assignments)
    assert {r["filename"]: r["split"] for r in samples} == {r["filename"]: r["split"] for r in assignments}
    canonical = {r["filename"]: r for r in samples}
    farmers = defaultdict(set)
    weather_groups, sar_groups = defaultdict(list), defaultdict(list)
    for row in samples:
        assert row["target_class"] in LABELS and row["farmer_unique_id"] and row["crop_name"] == "maize"
        farmers[row["farmer_unique_id"]].add(row["split"])
    assert all(len(splits) == 1 for splits in farmers.values())
    for records, groups in ((weather, weather_groups), (sar, sar_groups)):
        for row in records:
            assert row["split"] in ALLOWED_SPLITS
            assert row["filename"] in canonical, "Allowed modality filename absent from allowed samples"
            groups[row["filename"]].append(row)
    failures = []
    counts = Counter()
    weather_values, sar_values, matched = {}, {}, []
    image_paths = set()
    weather_checks = ["one_row_per_required_offset", "duplicate_day_offset", "exactly_ten_rows",
                      "split_inconsistent", "farmer_unique_id_inconsistent", "site_id_inconsistent", "image_date_inconsistent"]
    for row in samples:
        name = row["filename"]
        w, w_errors = weather_vector(row, weather_groups[name])
        s, s_errors = sar_vector(row, sar_groups[name])
        reasons = ["weather_" + reason for reason in w_errors] + s_errors
        relative = Path(row["image_relpath"])
        assert not relative.is_absolute() and ".." not in relative.parts
        image = (root / relative).resolve()
        assert image.is_relative_to(root.resolve())
        if not image.is_file():
            reasons.append("missing_image")
        if image in image_paths:
            raise ValueError("An image path occurs more than once")
        image_paths.add(image)
        if w is not None:
            weather_values[name] = w
        if s is not None:
            sar_values[name] = s
        for reason in reasons:
            counts[reason] += 1
            failures.append({"filename": name, "split": row["split"], "reason": reason})
        if not reasons:
            matched.append(row)
    assert_allowed(matched)
    report = {
        "input_audit": {"sample": sample_audit, "weather": weather_audit, "sar": sar_audit, "assignments": assignment_audit},
        "split_gate_policy": "Only the split selector of excluded CSV records is inspected and no excluded sample object is created or retained",
        "weather_check_failed_images": {name: counts["weather_" + name] for name in weather_checks},
        "all_failure_counts": dict(counts), "failure_counts_may_overlap": True,
        "sample_rows_before_complete_case": len(samples), "sample_rows_after_complete_case": len(matched),
        "excluded_images": len(samples) - len(matched), "cross_split_farmers": 0,
        "modality_labels": "Labels are taken from the canonical sample CSV and checked where present in modality tables",
        "splits": {},
    }
    for split in ("train", "val"):
        before = [r for r in samples if r["split"] == split]
        selected = [r for r in matched if r["split"] == split]
        assert_allowed(selected, split)
        report["splits"][split] = {
            "before": len(before), "after_weather_complete": sum(r["filename"] in weather_values for r in before),
            "after_sar_complete": sum(r["filename"] in sar_values for r in before),
            "after_common_complete_case": len(selected), "excluded": len(before) - len(selected),
            "classes": dict(Counter(r["target_class"] for r in selected)),
            "farmers": len({r["farmer_unique_id"] for r in selected}),
        }
        assert set(report["splits"][split]["classes"]) == set(LABELS)
        save_csv(output / f"matched_{split}_samples.csv", METADATA + ["site_id", "image_relpath"], selected)
        for kind, mapping, columns in (("weather", weather_values, WEATHER_FEATURES), ("sar", sar_values, SAR_FEATURES)):
            eligible = [r for r in before if r["filename"] in mapping]
            assert_allowed(eligible, split)
            table = [dict(r, **dict(zip(columns, mapping[r["filename"]]))) for r in eligible]
            filename = f"weather_pivot_{split}.csv" if kind == "weather" else f"sar_prepared_{split}.csv"
            save_csv(output / filename, METADATA + columns, table)
    save_csv(output / "excluded_samples.csv", ["filename", "split", "reason"], failures)
    save_json(output / "data_quality_report.json", report)
    return matched, weather_values, sar_values, report


def fit_scaler(values, rows, columns):
    # All fitted parameters come exclusively from the common training subset
    assert_allowed(rows, "train")
    array = np.asarray(values, dtype=np.float64)
    assert array.shape == (len(rows), len(columns)) and np.isfinite(array).all()
    mean, std = array.mean(axis=0), array.std(axis=0, ddof=0)
    zero = std <= 1e-12
    scale = np.where(zero, 1.0, std)
    return {"columns": columns, "mean": mean.tolist(), "std": std.tolist(), "scale": scale.tolist(),
            "zero_variance_features": [c for c, z in zip(columns, zero) if z],
            "zero_variance_tolerance": 1e-12, "ddof": 0, "fit_split": "train", "fit_samples": len(rows),
            "rule": "Subtract the training column mean then divide by the training column standard deviation with unit scale for constant columns"}


def apply_scaler(values, scaler):
    array = np.asarray(values, dtype=np.float64)
    assert array.ndim == 2 and array.shape[1] == len(scaler["columns"]) and np.isfinite(array).all()
    result = ((array - np.asarray(scaler["mean"])) / np.asarray(scaler["scale"])).astype(np.float32)
    assert np.isfinite(result).all()
    return result
