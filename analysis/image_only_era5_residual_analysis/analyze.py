import csv
import json
import math
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from scipy.stats import kruskal, mannwhitneyu
from torch.utils.data import DataLoader, Dataset
from torchvision.models import ResNet50_Weights, resnet50


ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
PREDICTIONS = ROOT / "results/image_only/validation_predictions.csv"
CHECKPOINT = ROOT / "results/image_only/best_model.pt"
SAMPLES = ROOT / "processed/sample.csv"
ERA5 = ROOT / "analysis/era5_integration_statistics/outputs/era5_enriched_samples.csv"
FEATURES = [
    "era5_precipitation_sum_30d_mm",
    "era5_precipitation_sum_10d_mm",
    "era5_dewpoint_mean_30d_c",
    "era5_dewpoint_mean_10d_c",
    "era5_temperature_min_30d_c",
]
CLASSES = ["healthy", "drought", "weed"]
LABELS = {name: i for i, name in enumerate(CLASSES)}


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path, rows, columns=None):
    if columns is None:
        columns = list(rows[0]) if rows else []
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def bh_adjust(p_values):
    n = len(p_values)
    order = np.argsort(p_values)
    adjusted = np.empty(n, dtype=float)
    running = 1.0
    for rank_index in range(n - 1, -1, -1):
        index = order[rank_index]
        running = min(running, p_values[index] * n / (rank_index + 1))
        adjusted[index] = min(1.0, running)
    return adjusted


def summarize(values):
    x = np.asarray(values, dtype=float)
    if not len(x):
        return {"n": 0, "mean": "", "median": "", "std": "", "q25": "", "q75": ""}
    return {
        "n": len(x), "mean": float(np.mean(x)), "median": float(np.median(x)),
        "std": float(np.std(x, ddof=1)) if len(x) > 1 else 0.0,
        "q25": float(np.percentile(x, 25)), "q75": float(np.percentile(x, 75)),
    }


class ValidationImages(Dataset):
    def __init__(self, rows, transform):
        self.rows = rows
        self.transform = transform

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        with Image.open(ROOT / row["image_relpath"]) as im:
            return self.transform(im.convert("RGB")), row["filename"]


def infer_probabilities(sample_rows, saved_predictions):
    expected = {r["filename"]: r for r in saved_predictions}
    val_rows = [r for r in sample_rows if r["split"] == "val"]
    if len(val_rows) != len(expected) or {r["filename"] for r in val_rows} != set(expected):
        raise ValueError("Validation sample and saved prediction filenames do not match exactly")
    if any(expected[r["filename"]]["split"] != "validation" for r in val_rows):
        raise ValueError("Saved predictions contain unexpected split values")
    weights = ResNet50_Weights.DEFAULT
    loader = DataLoader(ValidationImages(val_rows, weights.transforms()), batch_size=32, shuffle=False, num_workers=0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = resnet50(weights=None)
    model.fc = torch.nn.Linear(model.fc.in_features, 3)
    checkpoint = torch.load(CHECKPOINT, map_location="cpu", weights_only=True)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device).eval()
    result = {}
    with torch.inference_mode():
        for images, filenames in loader:
            with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
                logits = model(images.to(device))
            probs = torch.softmax(logits.float(), dim=1).cpu().numpy()
            for filename, p in zip(filenames, probs):
                result[filename] = p.tolist()
    if result.keys() != expected.keys():
        raise ValueError("Inference output filenames do not match saved validation predictions")
    for filename, probability in result.items():
        predicted = int(np.argmax(probability))
        saved = expected[filename]
        if predicted != int(saved["predicted_label"]):
            raise ValueError("Checkpoint inference disagrees with saved prediction for " + filename)
    return val_rows, result, device


def load_era5_for_validation(val_filenames):
    joined = {}
    with ERA5.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        missing = set(FEATURES) - set(reader.fieldnames or [])
        if missing:
            raise ValueError("Missing ERA5 features: " + ", ".join(sorted(missing)))
        for row in reader:
            filename = row["filename"]
            if filename not in val_filenames:
                continue
            if row.get("existing_split") not in {"val", "validation"}:
                raise ValueError("Validation filename has non-validation ERA5 split: " + filename)
            joined[filename] = row
    if joined.keys() != val_filenames:
        raise ValueError("ERA5 and validation prediction filename sets differ")
    return joined


def svg_boxplot(path, title, groups, feature):
    width, height = 1000, 450
    left, right, top, bottom = 80, 30, 60, 100
    usable_w, usable_h = width - left - right, height - top - bottom
    arrays = [(name, np.asarray(vals, dtype=float)) for name, vals in groups if len(vals)]
    vals = np.concatenate([v for _, v in arrays]) if arrays else np.array([0.0, 1.0])
    low, high = float(np.min(vals)), float(np.max(vals))
    if low == high:
        low -= 1
        high += 1
    margin = (high - low) * 0.08
    low -= margin
    high += margin
    def y(v):
        return top + (high - v) / (high - low) * usable_h
    colors = ["#4C78A8", "#E45756", "#72B7B2", "#F2CF5B", "#B279A2"]
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
             '<rect width="100%" height="100%" fill="white"/>',
             f'<text x="{width/2}" y="30" text-anchor="middle" font-family="Arial" font-size="20">{title}</text>']
    for tick in range(5):
        value = low + (high - low) * tick / 4
        yy = y(value)
        parts.append(f'<line x1="{left}" y1="{yy:.1f}" x2="{width-right}" y2="{yy:.1f}" stroke="#ddd"/>')
        parts.append(f'<text x="{left-10}" y="{yy+4:.1f}" text-anchor="end" font-family="Arial" font-size="12">{value:.2f}</text>')
    step = usable_w / max(1, len(arrays))
    for i, (name, data) in enumerate(arrays):
        q1, med, q3 = np.percentile(data, [25, 50, 75])
        lo, hi = np.percentile(data, [5, 95])
        cx = left + step * (i + 0.5)
        bw = min(90, step * 0.45)
        color = colors[i % len(colors)]
        parts.append(f'<line x1="{cx:.1f}" y1="{y(hi):.1f}" x2="{cx:.1f}" y2="{y(lo):.1f}" stroke="#333"/>')
        parts.append(f'<line x1="{cx-bw/4:.1f}" y1="{y(hi):.1f}" x2="{cx+bw/4:.1f}" y2="{y(hi):.1f}" stroke="#333"/>')
        parts.append(f'<line x1="{cx-bw/4:.1f}" y1="{y(lo):.1f}" x2="{cx+bw/4:.1f}" y2="{y(lo):.1f}" stroke="#333"/>')
        parts.append(f'<rect x="{cx-bw/2:.1f}" y="{y(q3):.1f}" width="{bw:.1f}" height="{max(1,y(q1)-y(q3)):.1f}" fill="{color}" fill-opacity="0.7" stroke="#333"/>')
        parts.append(f'<line x1="{cx-bw/2:.1f}" y1="{y(med):.1f}" x2="{cx+bw/2:.1f}" y2="{y(med):.1f}" stroke="#111" stroke-width="2"/>')
        label = name.replace("&", "&amp;")
        parts.append(f'<text x="{cx:.1f}" y="{height-bottom+24}" text-anchor="middle" font-family="Arial" font-size="13">{label}</text>')
        parts.append(f'<text x="{cx:.1f}" y="{height-bottom+45}" text-anchor="middle" font-family="Arial" font-size="12">n={len(data)}</text>')
    parts.append(f'<text transform="translate(20 {height/2}) rotate(-90)" text-anchor="middle" font-family="Arial" font-size="13">{feature}</text>')
    parts.append("</svg>")
    path.write_text("\n".join(parts), encoding="utf-8")


def run():
    if OUT.exists() and any(p.name != "analyze.py" for p in OUT.iterdir()):
        raise FileExistsError("Output directory must be new and empty")
    OUT.mkdir(parents=True, exist_ok=True)
    saved = read_csv(PREDICTIONS)
    sample_rows = read_csv(SAMPLES)
    val_rows, probs, device = infer_probabilities(sample_rows, saved)
    val_names = {r["filename"] for r in val_rows}
    era = load_era5_for_validation(val_names)
    saved_by_name = {r["filename"]: r for r in saved}
    joined = []
    for r in val_rows:
        p = probs[r["filename"]]
        old = saved_by_name[r["filename"]]
        er = era[r["filename"]]
        if r["target_class"] != old["true_class"]:
            raise ValueError("True class mismatch for " + r["filename"])
        item = {
            "filename": r["filename"], "farmer_unique_id": r["farmer_unique_id"], "site_id": r["site_id"],
            "true_class": r["target_class"], "predicted_class": CLASSES[int(np.argmax(p))],
            "p_healthy": p[0], "p_drought": p[1], "p_weed": p[2],
            "extent_raw": er.get("extent_raw", ""), "growth_stage": er.get("growth_stage", ""),
        }
        for feature in FEATURES:
            item[feature] = float(er[feature]) if er.get(feature, "") != "" else ""
        joined.append(item)

    confusion = []
    for truth in CLASSES:
        row = {"true_class": truth}
        for pred in CLASSES:
            row[pred] = sum(x["true_class"] == truth and x["predicted_class"] == pred for x in joined)
        row["support"] = sum(row[c] for c in CLASSES)
        confusion.append(row)
    write_csv(OUT / "validation_confusion_matrix.csv", confusion)
    write_csv(OUT / "validation_predictions_era5.csv", joined)

    for name, value in [("Healthy→Healthy", "healthy>healthy"), ("Drought→Healthy", "drought>healthy"),
                        ("Drought→Drought", "drought>drought"), ("Healthy→Drought", "healthy>drought")]:
        truth, pred = value.split(">")
        for x in joined:
            if x["true_class"] == truth and x["predicted_class"] == pred:
                x["key_group"] = name
    key_groups = ["Healthy→Healthy", "Drought→Healthy", "Drought→Drought", "Healthy→Drought"]
    for feature in FEATURES:
        series = [(g, [x[feature] for x in joined if x.get("key_group") == g]) for g in key_groups]
        svg_boxplot(OUT / f"key_30d_rainfall_{feature}.svg" if feature == FEATURES[0] else OUT / f"key_{feature}.svg",
                    "Four confusion cells: " + feature, series, feature)

    pair_specs = [
        ("drought_to_healthy_vs_healthy_to_healthy", lambda x: x["true_class"] == "drought" and x["predicted_class"] == "healthy", lambda x: x["true_class"] == "healthy" and x["predicted_class"] == "healthy"),
        ("drought_to_weed_vs_weed_to_weed", lambda x: x["true_class"] == "drought" and x["predicted_class"] == "weed", lambda x: x["true_class"] == "weed" and x["predicted_class"] == "weed"),
        ("healthy_to_drought_vs_drought_to_drought", lambda x: x["true_class"] == "healthy" and x["predicted_class"] == "drought", lambda x: x["true_class"] == "drought" and x["predicted_class"] == "drought"),
        ("weed_to_drought_vs_drought_to_drought", lambda x: x["true_class"] == "weed" and x["predicted_class"] == "drought", lambda x: x["true_class"] == "drought" and x["predicted_class"] == "drought"),
    ]
    comparisons = []
    for comp, ga, gb in pair_specs:
        selected = [x for x in joined if ga(x) or gb(x)]
        svg_boxplot(OUT / (comp + ".svg"), comp.replace("_", " "),
                    [("Group A", [x[FEATURES[0]] for x in selected if ga(x)]), ("Group B", [x[FEATURES[0]] for x in selected if gb(x)])], FEATURES[0])
        for feature in FEATURES:
            a = np.array([x[feature] for x in selected if ga(x) and x[feature] != ""], dtype=float)
            b = np.array([x[feature] for x in selected if gb(x) and x[feature] != ""], dtype=float)
            try:
                u, p = mannwhitneyu(a, b, alternative="two-sided", method="asymptotic") if len(a) and len(b) else (math.nan, math.nan)
            except ValueError:
                u, p = math.nan, math.nan
            effect = 2 * u / (len(a) * len(b)) - 1 if len(a) and len(b) and np.isfinite(u) else math.nan
            sa, sb = summarize(a), summarize(b)
            comparisons.append({"analysis": comp, "feature": feature, "group_a_n": sa["n"], "group_a_median": sa["median"], "group_a_q25": sa["q25"], "group_a_q75": sa["q75"],
                                "group_b_n": sb["n"], "group_b_median": sb["median"], "group_b_q25": sb["q25"], "group_b_q75": sb["q75"],
                                "mann_whitney_u": float(u), "p_value": float(p), "rank_biserial_a_minus_b": float(effect), "bh_q_value": ""})

    for cls in CLASSES:
        for feature in FEATURES:
            groups = [("correct", [x[feature] for x in joined if x["true_class"] == cls and x["predicted_class"] == cls]),
                      ("misclassified", [x[feature] for x in joined if x["true_class"] == cls and x["predicted_class"] != cls])]
            svg_boxplot(OUT / f"within_{cls}_correct_vs_misclassified_{feature}.svg", cls + " correct vs misclassified", groups, feature)
            a = np.asarray(groups[0][1], dtype=float); b = np.asarray(groups[1][1], dtype=float)
            u, p = mannwhitneyu(a, b, alternative="two-sided", method="asymptotic")
            sa, sb = summarize(a), summarize(b)
            comparisons.append({"analysis": f"within_{cls}_correct_vs_misclassified", "feature": feature, "group_a_n": sa["n"], "group_a_median": sa["median"], "group_a_q25": sa["q25"], "group_a_q75": sa["q75"],
                                "group_b_n": sb["n"], "group_b_median": sb["median"], "group_b_q25": sb["q25"], "group_b_q75": sb["q75"],
                                "mann_whitney_u": float(u), "p_value": float(p), "rank_biserial_a_minus_b": float(2*u/(len(a)*len(b))-1), "bh_q_value": ""})
    for subgroup, pred in [("drought_to_healthy_vs_drought_correct", "healthy"), ("drought_to_weed_vs_drought_correct", "weed")]:
        for feature in FEATURES:
            a = np.asarray([x[feature] for x in joined if x["true_class"] == "drought" and x["predicted_class"] == pred], dtype=float)
            b = np.asarray([x[feature] for x in joined if x["true_class"] == "drought" and x["predicted_class"] == "drought"], dtype=float)
            u, p = mannwhitneyu(a, b, alternative="two-sided", method="asymptotic")
            sa, sb = summarize(a), summarize(b)
            comparisons.append({"analysis": subgroup, "feature": feature, "group_a_n": sa["n"], "group_a_median": sa["median"], "group_a_q25": sa["q25"], "group_a_q75": sa["q75"],
                                "group_b_n": sb["n"], "group_b_median": sb["median"], "group_b_q25": sb["q25"], "group_b_q75": sb["q75"],
                                "mann_whitney_u": float(u), "p_value": float(p), "rank_biserial_a_minus_b": float(2*u/(len(a)*len(b))-1), "bh_q_value": ""})
    valid_indices = [i for i, r in enumerate(comparisons) if np.isfinite(r["p_value"])]
    q = bh_adjust([comparisons[i]["p_value"] for i in valid_indices])
    for i, v in zip(valid_indices, q):
        comparisons[i]["bh_q_value"] = float(v)
    write_csv(OUT / "pairwise_comparison_statistics.csv", comparisons)

    conditional = []
    for pred in CLASSES:
        for feature in FEATURES:
            groups = [(truth, [x[feature] for x in joined if x["predicted_class"] == pred and x["true_class"] == truth]) for truth in CLASSES]
            groups = [(truth, vals) for truth, vals in groups if vals]
            for truth, vals in groups:
                s = summarize(vals)
                conditional.append({"predicted_class": pred, "feature": feature, "true_class": truth, **s, "kruskal_statistic": "", "p_value": "", "epsilon_squared": "", "bh_q_value": ""})
            if len(groups) > 1:
                stat, p = kruskal(*[v for _, v in groups])
                n = sum(len(v) for _, v in groups); k = len(groups)
                eps = max(0.0, (stat - k + 1) / (n - k)) if n > k else 0.0
                for row in conditional[-len(groups):]:
                    row["kruskal_statistic"], row["p_value"], row["epsilon_squared"] = float(stat), float(p), float(eps)
    cond_tests = []
    seen = set()
    for row in conditional:
        key = row["predicted_class"], row["feature"]
        if row["p_value"] != "" and key not in seen:
            seen.add(key); cond_tests.append(row)
    q = bh_adjust([r["p_value"] for r in cond_tests]) if cond_tests else []
    for row, value in zip(cond_tests, q):
        row["bh_q_value"] = float(value)
    lookup = {(r["predicted_class"], r["feature"]): r["bh_q_value"] for r in cond_tests}
    for row in conditional:
        row["bh_q_value"] = lookup.get((row["predicted_class"], row["feature"]), "")
    write_csv(OUT / "conditional_true_class_by_prediction.csv", conditional)

    extent_rows = []
    for title, predicate in [("extent_10", lambda x: str(x["extent_raw"]) == "10"), ("extent_20", lambda x: str(x["extent_raw"]) == "20"), ("extent_le_20", lambda x: str(x["extent_raw"]) in {"10", "20"})]:
        for comp, ga, gb in [pair_specs[0], pair_specs[2]]:
            a_rows = [x for x in joined if predicate(x) and ga(x)]
            b_rows = [x for x in joined if predicate(x) and gb(x)]
            for feature in FEATURES:
                a = np.asarray([x[feature] for x in a_rows], dtype=float); b = np.asarray([x[feature] for x in b_rows], dtype=float)
                if not len(a) or not len(b):
                    u = p = effect = math.nan
                else:
                    u, p = mannwhitneyu(a, b, alternative="two-sided", method="asymptotic")
                    effect = 2*u/(len(a)*len(b))-1
                sa, sb = summarize(a), summarize(b)
                extent_rows.append({"extent_subset": title, "comparison": comp, "feature": feature, "group_a_n": sa["n"], "group_a_median": sa["median"], "group_a_q25": sa["q25"], "group_a_q75": sa["q75"], "group_b_n": sb["n"], "group_b_median": sb["median"], "group_b_q25": sb["q25"], "group_b_q75": sb["q75"], "mann_whitney_u": u, "p_value": p, "rank_biserial_a_minus_b": effect, "bh_q_value": ""})
    idxs = [i for i, r in enumerate(extent_rows) if np.isfinite(r["p_value"])]
    q = bh_adjust([extent_rows[i]["p_value"] for i in idxs])
    for i, v in zip(idxs, q): extent_rows[i]["bh_q_value"] = float(v)
    write_csv(OUT / "low_extent_comparison_statistics.csv", extent_rows)

    matrix_text = "\n".join(["| True \\ Predicted | Healthy | Drought | Weed | Support |", "|---|---:|---:|---:|---:|"] +
                             [f"| {r['true_class']} | {r['healthy']} | {r['drought']} | {r['weed']} | {r['support']} |" for r in confusion])
    rainfall_groups = [(g, [x[FEATURES[0]] for x in joined if x.get("key_group") == g]) for g in key_groups]
    report = ["# Validation-only image and ERA5 residual analysis", "", "## Scope and verification", "",
              f"Used the saved original M1 best checkpoint (epoch 20) for inference only on {len(val_rows)} validation images. Validation preprocessing is the configured ResNet50 ImageNet weights transform (resize 232, center crop 224, ImageNet normalization). No training or test rows were used.",
              f"The checkpoint predictions matched the saved M1 validation predicted class for every filename. Filenames, true labels and split were checked against `processed/sample.csv`; ERA5 rows were joined by exact filename and `existing_split=val`. Inference ran on {device}. Saved probabilities are included in `validation_predictions_era5.csv`.",
              "", "## Validation confusion matrix", "", matrix_text, "", "## Four-cell 30-day rainfall comparison", "",
              "The figure compares the four exact confusion cells requested. Box plots show median, interquartile range and 5th–95th percentile whiskers. Group sizes and medians:", ""]
    for g, vals in rainfall_groups:
        s = summarize(vals)
        report.append(f"- {g}: n={s['n']}, median={s['median'] if s['n'] else 'NA'} mm, IQR=[{s['q25'] if s['n'] else 'NA'}, {s['q75'] if s['n'] else 'NA'}] mm")
    report += ["", "![Four confusion cells for 30-day rainfall](key_30d_rainfall_era5_precipitation_sum_30d_mm.svg)", "",
               "## Prespecified pairwise comparisons", "",
               "Pairwise rows report each group's n, median and Q25–Q75, Mann–Whitney U, raw p, rank-biserial effect (positive means group A tends higher), and BH q. The BH family includes all prespecified pairwise and within-class feature comparisons. Exact group definitions use samples with the same predicted class for the true-class confusion contrasts.", "",
               "## True class conditional on predicted class", "",
               "For each predicted class, Kruskal–Wallis tests compare true classes within that prediction; epsilon-squared and BH q-values are reported in `conditional_true_class_by_prediction.csv`. These tests address residual association within the model's predicted class, not whether a weather-only rule would improve decisions.", "",
               "## Interpretation limits", "",
               "Differences can indicate residual environmental structure among confusions, but cannot establish incremental value conditional on image pixels or guarantee error correction. Groups may be small and share farmers/sites; tests do not account for clustering. BH-adjusted results and effect sizes should be read with the group distributions.", "",
               "## Files", "",
               "- `validation_confusion_matrix.csv`", "- `validation_predictions_era5.csv`", "- `pairwise_comparison_statistics.csv`", "- `conditional_true_class_by_prediction.csv`", "- `low_extent_comparison_statistics.csv`", "- SVG figures in this directory", ""]
    (OUT / "summary.md").write_text("\n".join(report), encoding="utf-8")
    print(json.dumps({"output": str(OUT), "validation_n": len(val_rows), "class_counts": dict(Counter(r["true_class"] for r in joined)), "confusion_matrix": confusion, "device": str(device), "checkpoint_prediction_match": True}, indent=2))


if __name__ == "__main__":
    run()
