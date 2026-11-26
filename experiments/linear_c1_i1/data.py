import hashlib
import json
import math
from collections import Counter
from datetime import date, timedelta

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision.models import resnet50

from analysis.era5_integration_statistics.analyze_era5 import source_records
from experiments.film_f1.data import Images, MANUAL_LABELS, read_csv
from experiments.film_f1.train import digest
from src.dataset import LABELS
from src.preliminary_data import save_csv, save_json


def read_original_rows(raw, assignments):
    assigned = read_csv(assignments)
    assert len(assigned) == len({r["filename"] for r in assigned})
    assert set(r["split"] for r in assigned) == {"train", "val", "test"}
    eligible = [r for r in assigned if r["split"] in {"train", "val"}]
    rows, hashes, labels = [], {}, Counter()
    for fixed in eligible:
        filename = fixed["filename"]
        assert "/" not in filename and "\\" not in filename
        path = raw / "labels" / (filename.rsplit(".", 1)[0] + ".json")
        content = path.read_bytes()
        hashes[path.relative_to(raw).as_posix()] = hashlib.sha256(content).hexdigest()
        value = json.loads(content)
        assert isinstance(value, list) and len(value) == 1
        label = value[0]
        assert label["filename"] == filename and label["crop_name"] == "maize"
        labels[str(label.get("damage"))] += 1
        assert label["damage"] in MANUAL_LABELS
        assert (raw / "images" / filename).is_file()
        rows.append(dict(filename=filename, split=fixed["split"], image_relpath="images/" + filename,
                         target_class=MANUAL_LABELS[label["damage"]], damage_raw=label["damage"],
                         farmer_unique_id=str(label["farmer_unique_id"]), site_id=str(label["site_id"]),
                         date=label["date"], growth_stage=label.get("growth_stage")))
    selected = {split: [r for r in rows if r["split"] == split] for split in ("train", "val")}
    assert len(selected["train"]) == 16120 and len(selected["val"]) == 2020
    assert not {r["farmer_unique_id"] for r in selected["train"]} & {r["farmer_unique_id"] for r in selected["val"]}
    audit = dict(assignment_rows_before_filter=len(assigned), train_validation_rows_after_filter=len(rows),
                 excluded_test_assignments=len(assigned) - len(rows),
                 exclusion_reason="Existing test assignments excluded before reading original sample payloads",
                 manual_label_counts=dict(labels), automatic_probabilities_used=False,
                 rows_before_label_checks=len(eligible), rows_after_label_checks=len(rows),
                 label_exclusions=0, invalid_input_policy="Abort without silently excluding samples",
                 cross_split_farmer_overlap=0)
    return selected, hashes, audit


def sequences(raw, rows, hashes, audit):
    archives = {}
    for path in (raw / "ancillary_data/era5").glob("*.zip"):
        farmer, site, product = path.stem.rsplit("_", 2)
        assert product == "ERA5" and (farmer, site) not in archives
        archives[(farmer, site)] = path
    cached, source_audit, result = {}, Counter(), {}
    clipped = 0
    for split, selected in rows.items():
        values = []
        for row in selected:
            key = (row["farmer_unique_id"], row["site_id"])
            if key not in cached:
                path = archives[key]
                cached[key], _, _ = source_records(path, *key, source_audit)
                hashes[path.relative_to(raw).as_posix()] = digest(path)
            day = date.fromisoformat(row["date"][:10])
            sequence = []
            for lag in range(30, 0, -1):
                record = cached[key].get(day - timedelta(days=lag), {})
                temperature = record.get("mean_2m_air_temperature", math.nan)
                dewpoint = record.get("dewpoint_2m_temperature", math.nan)
                assert all(math.isfinite(v) and abs(243.04 + v) > 1e-8 for v in (temperature, dewpoint))
                rh = 100 * np.exp(17.625 * dewpoint / (243.04 + dewpoint)
                                  - 17.625 * temperature / (243.04 + temperature))
                clipped += int(rh < 0 or rh > 100)
                sequence.append((temperature, float(np.clip(rh, 0, 100))))
            values.append(sequence)
        result[split] = np.asarray(values, dtype=np.float32)
    assert all(np.isfinite(value).all() for value in result.values())
    mean = result["train"].astype(np.float64).mean(axis=(0, 1))
    std = result["train"].astype(np.float64).std(axis=(0, 1), ddof=0)
    assert (std > 0).all()
    audit.update(weather_rows_before_check=sum(map(len, rows.values())),
                 weather_rows_after_check=sum(map(len, rows.values())), weather_exclusions=0,
                 missing_value_imputation="None", source_record_audit=dict(source_audit),
                 rh_clipped_sample_days=clipped, original_archive_count=len(cached))
    return {split: torch.tensor((value - mean) / std, dtype=torch.float32) for split, value in result.items()}, mean, std


def image_embeddings(raw, rows, inputs, output, hashes, device):
    backbone = resnet50(weights=None)
    backbone.fc = nn.Linear(2048, 3)
    checkpoint = torch.load(inputs / "backbone.pt", map_location="cpu")
    assert checkpoint["label_mapping"] == LABELS
    backbone.load_state_dict(checkpoint["model_state_dict"], strict=True)
    backbone.fc = nn.Identity()
    backbone.requires_grad_(False).eval().to(device)
    checkpoint = torch.load(inputs / "projection.pt", map_location="cpu")
    assert checkpoint["label_mapping"] == LABELS and checkpoint["best_epoch"] == 3
    projection = nn.Sequential(nn.Linear(2048, 512), nn.ReLU(), nn.Dropout(.3),
                               nn.Linear(512, 128), nn.ReLU(), nn.Dropout(.3), nn.Linear(128, 3))
    projection.load_state_dict(checkpoint["model_state_dict"], strict=True)
    projection.requires_grad_(False).eval()
    embeddings, validation_probabilities = {}, None
    for split, selected in rows.items():
        loader = DataLoader(Images(selected, raw, 384), batch_size=16, shuffle=False, num_workers=0)
        features = []
        for step, image in enumerate(loader):
            with torch.inference_mode(), torch.autocast(device_type="cuda"):
                feature = backbone(image.to(device)).float().cpu()
            assert feature.shape == (len(image), 2048) and torch.isfinite(feature).all()
            features.append(feature)
            for row in selected[step * 16:step * 16 + len(image)]:
                path = raw / row["image_relpath"]
                hashes[row["image_relpath"]] = digest(path)
            if step % 50 == 0:
                print("IMAGE_FEATURES", split, min((step + 1) * 16, len(selected)), len(selected), flush=True)
        with torch.no_grad():
            features = torch.cat(features)
            embeddings[split] = projection[:-1](features).detach()
            if split == "val":
                validation_probabilities = projection(features).softmax(1).numpy()
    reference = {r["filename"]: r for r in read_csv(inputs / "original_validation_predictions.csv")}
    assert set(reference) == {r["filename"] for r in rows["val"]}
    expected = np.array([[float(reference[r["filename"]][f"probability_{label}"]) for label in LABELS]
                         for r in rows["val"]])
    for row in rows["val"]:
        assert int(reference[row["filename"]]["true_label"]) == LABELS[row["target_class"]]
    reproduction = dict(maximum_probability_difference=float(np.abs(expected - validation_probabilities).max()),
                        prediction_agreement=float((expected.argmax(1) == validation_probabilities.argmax(1)).mean()),
                        note="Historical reference only cloud library and fresh extraction differences are reported")
    save_json(output / "backbone_reproduction_audit.json", reproduction)
    return embeddings


def prepare(raw, inputs, output, device):
    input_hashes = {path.name: digest(path) for path in inputs.iterdir() if path.is_file()}
    rows, hashes, audit = read_original_rows(raw, inputs / "split_assignments.csv")
    weather, mean, std = sequences(raw, rows, hashes, audit)
    old = json.loads((inputs / "original_run_config.json").read_text())
    scaler_difference = max(float(np.abs(mean - old["scaler_mean"]).max()), float(np.abs(std - old["scaler_std"]).max()))
    assert scaler_difference < 1e-6
    save_json(output / "preprocessing.json", dict(features=["daily_mean_temperature_c", "daily_derived_rh_pct"],
              sequence_order="Capture day minus thirty through minus one", mean=mean.tolist(), std=std.tolist(),
              historical_scaler_max_difference=scaler_difference, fit_split="train", ddof=0,
              image="RGB full frame longest side resize to 384 mean padding ImageNet normalization without augmentation",
              field_rules=dict(temperature="Original ERA5 mean_2m_air_temperature minus 273.15",
                               rh="Clip daily 100 exp 17.625 Td over 243.04 plus Td minus 17.625 T over 243.04 plus T to zero through one hundred",
                               intended_use="Only temperature and derived RH are weather inputs no growth stage input")))
    save_json(output / "data_audit.json", audit)
    for split, selected in rows.items():
        save_csv(output / f"samples_{split}.csv", list(selected[0]), selected)
    embeddings = image_embeddings(raw, rows, inputs, output, hashes, device)
    save_json(output / "original_source_hashes.json", hashes)
    data = {split: (embeddings[split], weather[split], torch.tensor([LABELS[r["target_class"]] for r in selected]))
            for split, selected in rows.items()}
    provenance = dict(input_sha256=input_hashes, train_samples=len(rows["train"]), validation_samples=len(rows["val"]),
                      frozen_image_pathway=True, data_source="Publisher originals only with existing identity to split assignments")
    return data, rows, provenance
