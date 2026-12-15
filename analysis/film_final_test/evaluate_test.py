import argparse
import hashlib
import json
import math
import subprocess
from collections import Counter
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from analysis.era5_integration_statistics.analyze_era5 import source_records
from experiments.film_f1.data import FEATURES, MANUAL_LABELS, Images, environment_matrix, read_csv
from experiments.film_f1.model import FilmResNet
from src.dataset import LABELS

SEEDS = (42, 123, 2024, 3407, 9999)
MODELS = ("F1", "F_prime")
LIMITS = dict(min_argmax_agreement=0.995, max_probability_difference=0.01)


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_rows(raw, assignments, split):
    rows = []
    for fixed in read_csv(assignments):
        if fixed["split"] != split:
            continue
        label = json.loads((raw / "labels" / Path(fixed["filename"]).with_suffix(".json")).read_bytes())[0]
        if label["filename"] != fixed["filename"] or label["crop_name"] != "maize" or label["damage"] not in MANUAL_LABELS:
            raise ValueError("Unexpected original label")
        rows.append(dict(sample_id=Path(fixed["filename"]).stem, filename=fixed["filename"], split=split,
                         image_relpath="images/" + fixed["filename"], target_class=MANUAL_LABELS[label["damage"]],
                         farmer_unique_id=str(label["farmer_unique_id"]), site_id=str(label["site_id"]),
                         date=label["date"], growth_stage=label["growth_stage"],
                         extent=int(label.get("extent") or 0)))
    return rows


def add_weather(rows, raw):
    archives = {}
    for path in sorted((raw / "ancillary_data/era5").glob("*.zip")):
        farmer, site, product = path.stem.rsplit("_", 2)
        archives[(farmer, site)] = path
    cache, audit = {}, Counter()
    for row in rows:
        key = (row["farmer_unique_id"], row["site_id"])
        if key not in cache:
            cache[key] = source_records(archives[key], *key, audit)[0]
        rain, humidity = [], []
        day = date.fromisoformat(row["date"][:10])
        for lag in range(1, 31):
            record = cache[key].get(day - timedelta(days=lag), {})
            temperature = record.get("mean_2m_air_temperature", math.nan)
            dewpoint = record.get("dewpoint_2m_temperature", math.nan)
            rain.append(record.get("total_precipitation", math.nan))
            rh = math.nan
            if all(math.isfinite(v) and abs(243.04 + v) > 1e-8 for v in (temperature, dewpoint)):
                rh = min(100, max(0, 100 * math.exp(17.625 * dewpoint / (243.04 + dewpoint)
                                                    - 17.625 * temperature / (243.04 + temperature))))
            humidity.append(rh)
        if not (all(math.isfinite(v) for v in rain) and all(math.isfinite(v) for v in humidity)):
            raise ValueError("Missing daily weather value for " + row["filename"])
        row[FEATURES[0]], row[FEATURES[1]] = float(np.mean(rain)), float(np.mean(humidity))
    return dict(audit)


def frozen_features(model, rows, raw, batch_size):
    loader = DataLoader(Images(rows, raw, 384), batch_size=batch_size, shuffle=False, num_workers=0)
    parts = []
    for image in loader:
        with torch.no_grad(), torch.autocast(device_type="cuda"):
            parts.append(model.frozen_features(image.cuda()).cpu().numpy())
    return torch.from_numpy(np.concatenate(parts))


def build_model(checkpoint):
    model = FilmResNet(6, checkpoint["model"] == "F1", checkpoint["config"]["film_hidden_size"],
                       checkpoint["config"]["dropout"])
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    return model.requires_grad_(False).eval().cuda()


@torch.inference_mode()
def probabilities(model, features, environment, batch_size):
    parts = []
    for start in range(0, len(features), batch_size):
        with torch.autocast(device_type="cuda"):
            logits = model.forward_features(features[start:start + batch_size].cuda(),
                                            environment[start:start + batch_size].cuda())
        parts.append(logits.float().softmax(1).cpu())
    return torch.cat(parts).numpy()


def state_hash(model):
    value = hashlib.sha256()
    for name, tensor in model.state_dict().items():
        value.update(name.encode())
        value.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return value.hexdigest()


def verify_validation(models, features, rows, preprocessing, runs):
    environment = environment_matrix(rows, preprocessing)
    result = {}
    for (seed, name), model in models.items():
        stored = read_csv(runs[seed] / name / "validation_predictions.csv")
        if [r["filename"] for r in stored] != [r["filename"] for r in rows]:
            raise ValueError("Validation order differs")
        reference = np.array([[float(r[f"probability_{c}"]) for c in LABELS] for r in stored])
        current = probabilities(model, features, environment, 64)
        result[f"{name}_seed_{seed}"] = dict(
            argmax_agreement=float((reference.argmax(1) == current.argmax(1)).mean()),
            max_probability_difference=float(np.abs(reference - current).max()))
    failed = {k: v for k, v in result.items() if v["argmax_agreement"] < LIMITS["min_argmax_agreement"]
              or v["max_probability_difference"] >= LIMITS["max_probability_difference"]}
    if failed:
        raise RuntimeError(f"Validation not reproduced {failed}")
    return result


def main(args):
    raw, out = args.raw.resolve(), args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    runs = {s: args.results / f"film_f1_seed{s}_20261130_run1" for s in SEEDS}
    summary = json.loads((runs[42] / "experiment_summary.json").read_text())
    if digest(args.assignments) != summary["source_hashes"]["split_assignments.csv"]:
        raise ValueError("Split assignments differ from the training input")
    checkpoints = {(s, m): torch.load(runs[s] / m / "best.pt", map_location="cpu", weights_only=True)
                   for s in SEEDS for m in MODELS}
    preprocessing = checkpoints[(42, "F1")]["preprocessing"]
    if any(c["preprocessing"] != preprocessing for c in checkpoints.values()):
        raise ValueError("Preprocessing constants differ across checkpoints")
    models = {key: build_model(c) for key, c in checkpoints.items()}
    hashes_before = {key: state_hash(m) for key, m in models.items()}
    val = read_rows(raw, args.assignments, "val")
    stored_val = {r["filename"]: r for r in read_csv(runs[42] / "samples_val.csv")}
    add_weather(val, raw)
    if any(abs(float(stored_val[r["filename"]][name]) - r[name]) > 1e-9 for r in val for name in FEATURES):
        raise RuntimeError("Weather inputs differ from the stored validation inputs")
    base = models[(42, "F_prime")]
    val_features = frozen_features(base, val, raw, 32)
    validation = verify_validation(models, val_features, val, preprocessing, runs)
    print("VALIDATION_REPRODUCED", json.dumps(validation), flush=True)
    del val_features
    test = read_rows(raw, args.assignments, "test")
    if len(test) != 2017:
        raise ValueError("Unexpected test size")
    weather_audit = add_weather(test, raw)
    test_features = frozen_features(base, test, raw, 32)
    environment = environment_matrix(test, preprocessing)
    y = np.array([LABELS[r["target_class"]] for r in test])
    for (seed, name), model in models.items():
        p = probabilities(model, test_features, environment, 64)
        folder = out / f"FiLM_{'F1' if name == 'F1' else 'Fprime'}_seed_{seed}"
        folder.mkdir()
        lines = ["filename,farmer_unique_id,growth_stage,extent,true_label,predicted_label,"
                 + ",".join(f"probability_{c}" for c in LABELS)]
        lines += [",".join([r["filename"], r["farmer_unique_id"], r["growth_stage"], str(r["extent"]),
                            str(int(t)), str(int(q.argmax()))] + [repr(float(v)) for v in q])
                  for r, t, q in zip(test, y, p)]
        (folder / "test_predictions.csv").write_text("\n".join(lines) + "\n", encoding="utf-8")
        print("TEST_WRITTEN", name, seed, flush=True)
    if any(state_hash(m) != hashes_before[key] for key, m in models.items()):
        raise RuntimeError("Weights changed during evaluation")
    commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    (out / "audit.json").write_text(json.dumps(dict(
        git_commit=commit, training_performed=False, weights_unchanged=True, test_images=len(test),
        test_farmers=len({r["farmer_unique_id"] for r in test}), test_classes=dict(Counter(r["target_class"] for r in test)),
        weather_archive_audit=weather_audit, validation_reproduction=validation, device=torch.cuda.get_device_name(0),
        torch=torch.__version__, checkpoint_sha256={f"{n}_seed_{s}": digest(runs[s] / n / "best.pt") for s in SEEDS for n in MODELS},
        assignments_sha256=digest(args.assignments), preprocessing=preprocessing), indent=2), encoding="utf-8")
    print("COMPLETE", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name in ("raw", "assignments", "results", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    main(parser.parse_args())
