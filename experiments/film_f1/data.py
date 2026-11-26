import csv
import hashlib
import json
import math
from collections import Counter, defaultdict
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision.models import ResNet50_Weights

from analysis.era5_integration_statistics.analyze_era5 import source_records
from src.dataset import LABELS
from src.preliminary_data import save_csv, save_json
from src.run_image_resolution import FullImage


FEATURES = ["rainfall_mean_30d_mm_per_day", "derived_rh_mean_30d_pct"]
MANUAL_LABELS = {"G": "healthy", "DR": "drought", "WD": "weed"}


def read_csv(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def sampling_plan(rows, config):
    counts = Counter((r["target_class"], r["growth_stage"]) for r in rows)
    reference = max(counts.values())
    group_weights = {
        key: (1.0 if count < config["sampling_min_group"] else min(
            config["sampling_cap"], (reference / count) ** config["sampling_power"]))
        for key, count in counts.items()
    }
    weights = np.array([group_weights[(r["target_class"], r["growth_stage"])] for r in rows])
    normalizer = weights.mean()
    plan = [dict(target_class=key[0], growth_stage=key[1], samples=count,
                 raw_sampling_weight=group_weights[key],
                 expected_draws_per_image=group_weights[key] / normalizer,
                 expected_group_draws=count * group_weights[key] / normalizer,
                 rare_group_no_boost=count < config["sampling_min_group"])
            for key, count in sorted(counts.items())]
    return weights, plan


def prepare(raw, assignments, output, config):
    assigned = read_csv(assignments)
    if len({r["filename"] for r in assigned}) != len(assigned):
        raise ValueError("Duplicate original sample ID in existing split assignments")
    if set(r["split"] for r in assigned) != {"train", "val", "test"}:
        raise ValueError("Unexpected split assignment values")
    eligible = [r for r in assigned if r["split"] in {"train", "val"}]
    audit = {"fixed_assignment_rows": len(assigned), "train_validation_rows": len(eligible),
             "test_rows_excluded": len(assigned) - len(eligible),
             "split_filter_reason": "Validation development only with existing assignments unchanged",
             "publisher_inspected_manual_labels": ["G", "DR", "WD", "PS", "DS", "ND", "WN", "FD", None],
             "publisher_inspected_growth_stages": ["F", "M", "S", "V", None],
             "raw_label_schema": "Single item list containing filename farmer_unique_id site_id date damage growth_stage crop_name",
             "automatic_prediction_fields_used": [], "missingness": [], "weather_archive_audit": {},
             "raw_target_rows_before_validation": len(eligible)}
    rows = []
    source_hashes = {}
    for fixed in eligible:
        label_path = raw / "labels" / Path(fixed["filename"]).with_suffix(".json")
        content = label_path.read_bytes()
        source_hashes[label_path.relative_to(raw).as_posix()] = hashlib.sha256(content).hexdigest()
        value = json.loads(content)
        if not isinstance(value, list) or len(value) != 1:
            raise ValueError("Unexpected original label format")
        label = value[0]
        if label["filename"] != fixed["filename"]:
            raise ValueError("Raw sample ID mismatch")
        if label["crop_name"] != "maize" or label["damage"] not in MANUAL_LABELS:
            raise ValueError("Existing cohort contains an unsupported manual target or crop")
        image = raw / "images" / fixed["filename"]
        if not image.is_file():
            raise FileNotFoundError(image)
        stage = label["growth_stage"]
        if stage not in {"F", "M", "S", "V"}:
            raise ValueError("Missing or unexpected manual growth stage in fixed cohort")
        rows.append(dict(sample_id=Path(fixed["filename"]).stem,
                         filename=fixed["filename"], split=fixed["split"],
                         image_relpath="images/" + fixed["filename"],
                         target_class=MANUAL_LABELS[label["damage"]], damage_raw=label["damage"],
                         farmer_unique_id=str(label["farmer_unique_id"]), site_id=str(label["site_id"]),
                         date=label["date"], growth_stage=stage))
    if len({r["sample_id"] for r in rows}) != len(rows):
        raise ValueError("Original sample IDs are not unique")
    farmers = defaultdict(set)
    for row in rows:
        farmers[row["farmer_unique_id"]].add(row["split"])
    if any(len(splits) > 1 for splits in farmers.values()):
        raise ValueError("Farmer overlap across fixed train and validation assignments")
    train = [r for r in rows if r["split"] == "train"]
    stages = sorted({r["growth_stage"] for r in train})
    weights, plan = sampling_plan(train, config)
    save_csv(output / "train_class_growth_stage_counts_and_sampling.csv", list(plan[0]), plan)
    for split in ("train", "val"):
        counts = Counter((r["target_class"], r["growth_stage"]) for r in rows if r["split"] == split)
        groups = [dict(target_class=c, growth_stage=s, samples=counts[(c, s)]) for c in LABELS for s in stages]
        save_csv(output / f"{split}_group_counts.csv", list(groups[0]), groups)
    save_json(output / "sampling_policy.json", {
        "source": "Training class by manual growth stage counts only", "policy": "Capped square root inverse group frequency",
        "raw_weight_rule": "Minimum of cap and square root of largest group count divided by group count",
        "rare_rule": "Groups below minimum group size receive raw weight one without a boost",
        "cap": config["sampling_cap"], "minimum_group_size": config["sampling_min_group"],
        "draws_per_epoch": len(train), "replacement": True,
        "cap_interpretation": "Upper bound on expected draws per image relative to uniform sampling not a hard realization bound",
        "same_epoch_indices_for_both_models": True, "train_rows_before_sampling": len(train),
        "draws_after_sampling": len(train), "excluded_training_rows": 0,
    })
    archives = {}
    for path in sorted((raw / "ancillary_data/era5").glob("*.zip")):
        farmer, site, product = path.stem.rsplit("_", 2)
        if product != "ERA5" or (farmer, site) in archives:
            raise ValueError("Unexpected or duplicate original ERA5 archive key")
        archives[(farmer, site)] = path
    source_audit = Counter()
    cache = {}
    raw_weather_records = 0
    daily_band_values = 0
    clipped_days = 0
    for i, row in enumerate(rows):
        key = (row["farmer_unique_id"], row["site_id"])
        if key not in cache:
            if key in archives:
                cache[key], count, bands = source_records(archives[key], *key, source_audit)
                raw_weather_records += count
                daily_band_values += sum(len(record) for record in cache[key].values())
                source_hashes[archives[key].relative_to(raw).as_posix()] = hashlib.sha256(archives[key].read_bytes()).hexdigest()
            else:
                cache[key] = {}
        rain, humidity = [], []
        image_day = date.fromisoformat(row["date"][:10])
        for lag in range(1, 31):
            record = cache[key].get(image_day - timedelta(days=lag), {})
            precipitation = record.get("total_precipitation", math.nan)
            temperature = record.get("mean_2m_air_temperature", math.nan)
            dewpoint = record.get("dewpoint_2m_temperature", math.nan)
            rh = math.nan
            if all(math.isfinite(v) and abs(243.04 + v) > 1e-8 for v in (temperature, dewpoint)):
                rh = 100 * math.exp(17.625 * dewpoint / (243.04 + dewpoint)
                                    - 17.625 * temperature / (243.04 + temperature))
                clipped_days += int(rh < 0 or rh > 100)
                rh = min(100, max(0, rh))
            rain.append(precipitation)
            humidity.append(rh)
        row[FEATURES[0]] = float(np.mean(rain))
        row[FEATURES[1]] = float(np.mean(humidity))
        for name, values in zip(FEATURES, (rain, humidity)):
            count = sum(math.isfinite(v) for v in values)
            if count != 30:
                audit["missingness"].append(dict(sample_id=row["sample_id"], split=row["split"],
                                                  variable=name, valid_days=count,
                                                  reason="Missing invalid or conflicting original daily weather"))
        if (i + 1) % 2000 == 0:
            print(f"WEATHER_MATCH {i + 1}/{len(rows)}", flush=True)
    audit.update(raw_target_rows_after_validation=len(rows), raw_target_excluded_rows=0,
                 weather_rows_before_check=len(rows),
                 weather_rows_complete=len(rows) - len({r["sample_id"] for r in audit["missingness"]}),
                 weather_exclusion_policy="Abort without silently changing the fixed cohort if any required observation is missing",
                 rh_clipped_sample_days=clipped_days, weather_archive_audit=dict(source_audit),
                 raw_weather_records_before_validation=raw_weather_records,
                 unique_valid_daily_band_values_after_validation=daily_band_values,
                 weather_reduction_reasons="Identical duplicates collapsed invalid values and conflicting daily bands excluded as counted in weather archive audit",
                 matched_archive_count=len(cache), split_counts=dict(Counter(r["split"] for r in rows)),
                 cross_split_farmers=0, test_evaluations=0)
    save_json(output / "data_audit.json", audit)
    save_json(output / "original_source_hashes.json", source_hashes)
    if audit["missingness"]:
        raise ValueError("Missing original weather values recorded in data audit no training allowed")
    x = np.array([[r[name] for name in FEATURES] for r in train], dtype=np.float64)
    mean, std = x.mean(axis=0), x.std(axis=0, ddof=0)
    if not (std > 0).all():
        raise ValueError("Constant training environment feature")
    preprocessing = dict(continuous_features=FEATURES, mean=mean.tolist(), std=std.tolist(),
                         fit_split="train", fit_samples=len(train), ddof=0, growth_stage_vocabulary=stages,
                         categorical_encoding="One hot in recorded vocabulary order", missing_value_imputation="None",
                         field_rules={
                             "sample_id": "Publisher filename without its image suffix identity only",
                             "rainfall_mean_30d_mm_per_day": "Mean of 30 ERA5 total_precipitation daily values in metres converted to millimetres",
                             "derived_rh_mean_30d_pct": "Mean of 30 clipped daily estimates from mean temperature and dewpoint",
                             "growth_stage": "Publisher manual phenology annotation used as model input and evaluation stratum",
                             "split": "Existing farmer grouped assignment copied without reassignment",
                         },
                         daily_rh_formula="100 exp(17.625 Td/(243.04+Td)-17.625 T/(243.04+T)) with T and Td in Celsius then clip to 0 through 100",
                         rh_limitation="RH estimated from daily aggregated temperature and dewpoint is not observed mean daily RH",
                         window="Capture date minus 30 through minus 1 inclusive",
                         das_review="Previous DAS equals capture date minus STAC sowing_date with negative missing or conflicting dates invalid; DAS is not a model input in this experiment",
                         standardization="Unweighted mean and population standard deviation of training image level continuous features only")
    save_json(output / "preprocessing.json", preprocessing)
    for split in ("train", "val"):
        selected = [r for r in rows if r["split"] == split]
        save_csv(output / f"samples_{split}.csv", list(selected[0]), selected)
    return rows, preprocessing, weights


def environment_matrix(rows, preprocessing):
    values = np.array([[float(r[name]) for name in FEATURES] for r in rows], dtype=np.float64)
    standardized = (values - preprocessing["mean"]) / preprocessing["std"]
    stages = preprocessing["growth_stage_vocabulary"]
    one_hot = np.eye(len(stages))[[stages.index(r["growth_stage"]) for r in rows]]
    return torch.tensor(np.concatenate((standardized, one_hot), axis=1), dtype=torch.float32)


class Images(Dataset):
    def __init__(self, rows, raw, resolution):
        self.rows, self.raw = rows, raw
        normalization = ResNet50_Weights.IMAGENET1K_V2.transforms()
        self.transform = FullImage(resolution, normalization.mean, normalization.std)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        with Image.open(self.raw / self.rows[index]["image_relpath"]) as image:
            return self.transform(image.convert("RGB"))
