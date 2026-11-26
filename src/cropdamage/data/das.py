import json
import math
import os
from collections import Counter, defaultdict
from pathlib import Path

from .ancillary import parse_day

FIELD_RULE = ("DAS equals capture calendar date minus STAC sowing_date in days. Missing STAC item missing or invalid sowing "
              "date negative DAS and conflicting sowing dates within one farmer site and season are invalid and kept as NaN")


def stac_index(raw):
    index = defaultdict(list)
    for county in os.scandir(Path(raw) / "EotG_images"):
        if county.is_dir():
            for entry in os.scandir(county.path):
                if entry.is_dir() and entry.name.startswith("img_"):
                    index[entry.name[4:]].append(Path(entry.path) / (entry.name + ".json"))
    return index


def read_item(path, row):
    item = json.loads(Path(path).read_text(encoding="utf-8"))
    properties = item["properties"]
    for field in ("farmer_unique_id", "site_id"):
        if str(properties[field]) != str(row[field]):
            raise ValueError(f"STAC {field} mismatch for {row['sample_id']}")
    if parse_day(properties["datetime"]) != parse_day(row["date"]):
        raise ValueError(f"STAC date mismatch for {row['sample_id']}")
    return properties


def days_after_sowing(rows, raw):
    index = stac_index(raw)
    values, statuses, sowing = [], [], []
    for row in rows:
        paths = index.get(row["sample_id"], [])
        if len(paths) > 1:
            raise ValueError(f"Several STAC items for {row['sample_id']}")
        sown = parse_day(read_item(paths[0], row).get("sowing_date")) if paths else None
        status = "missing_stac" if not paths else "missing_or_invalid_sowing_date" if sown is None else "valid"
        das = (parse_day(row["date"]) - sown).days if sown else math.nan
        if status == "valid" and das < 0:
            status = "negative_das"
        values.append(das if status == "valid" else math.nan)
        statuses.append(status)
        sowing.append(sown)
    groups = defaultdict(set)
    for row, sown in zip(rows, sowing):
        if sown is not None:
            groups[(row["farmer_unique_id"], row["site_id"], row["season"])].add(sown)
    for i, row in enumerate(rows):
        if len(groups[(row["farmer_unique_id"], row["site_id"], row["season"])]) > 1:
            statuses[i], values[i] = "conflicting_sowing_dates", math.nan
    report = dict(field_rule=FIELD_RULE, samples=len(rows),
                  status_counts={s: dict(Counter(st for r, st in zip(rows, statuses) if r["split"] == s))
                                 for s in sorted({r["split"] for r in rows})},
                  imputation="None at extraction time")
    return values, statuses, report
