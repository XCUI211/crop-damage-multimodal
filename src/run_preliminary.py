import argparse
import json
import os
from datetime import datetime, timezone
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import torch
import torchvision

from src.preliminary_data import (WEATHER_FEATURES, SAR_FEATURES, prepare, assert_allowed, fit_scaler,
                                  apply_scaler, save_json, save_csv, read_allowed)
from src.preliminary_mlp import CONFIG, MODEL_INPUTS, set_seed, extract_features, train_model


def main(args):
    root = args.root.resolve()
    output = root / args.output
    output.mkdir(parents=True, exist_ok=False)
    config = dict(CONFIG)
    torch.set_num_threads(config["cpu_threads"])
    set_seed(config["random_seed"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    matched, weather, sar, quality = prepare(root, output)
    rows = {split: [r for r in matched if r["split"] == split] for split in ("train", "val")}
    for split in rows:
        assert_allowed(rows[split], split)
    record = {
        "experiment_name": "preliminary frozen image weather SAR MLP comparison",
        "timestamp": datetime.now(timezone.utc).isoformat(), **config,
        "split_source": "processed/sample.csv checked against processed/split_assignments.csv",
        "checkpoint_source": args.checkpoint.as_posix(), "train_sample_count": len(rows["train"]),
        "validation_sample_count": len(rows["val"]),
        "train_farmer_count": len({r["farmer_unique_id"] for r in rows["train"]}),
        "validation_farmer_count": len({r["farmer_unique_id"] for r in rows["val"]}),
        "weather_feature_names": WEATHER_FEATURES, "weather_feature_dimension": 20,
        "sar_feature_names": SAR_FEATURES, "sar_feature_dimension": 3,
        "temperature_unit": "Kelvin assumed from ERA5 field and observed scale but not verified in source unit metadata",
        "rainfall_unit": "mm/day",
        "rainfall_unit_source": "User supplied TAMSAT daily rainfall unit statement",
        "unit_evidence": "Local project metadata does not specify units and the user subsequently confirmed TAMSAT rainfall in millimetres per day",
        "unit_conversion": "none", "MLP_architecture": "Input Linear512 ReLU Dropout0.3 Linear128 ReLU Dropout0.3 Linear3",
        "optimizer": "AdamW", "loss_function": "CrossEntropyLoss without class weighting",
        "selection_metric": "validation macro F1 only", "device": str(device),
        "torch_version": str(torch.__version__), "torchvision_version": str(torchvision.__version__),
        "test_evaluations": 0, "test_data_accessed": False,
        "split_gate_note": "The split selector of mixed CSV records is necessarily inspected before rejecting forbidden rows and no test sample payload is retained or used",
        "source_read_policy": "Only allowlisted CSV paths train and val images the saved checkpoint and original validation metrics are opened",
        "validation_limitation": "The frozen backbone checkpoint was previously selected on this validation set so these exploratory comparisons reuse validation and are not an independent confirmatory estimate",
        "best_epoch_per_model": {}, "best_validation_macro_f1_per_model": {}, "status": "prepared",
    }
    save_json(output / "run_config.json", record)
    print("QUALITY " + json.dumps(quality), flush=True)
    arrays = {}
    for name, mapping, columns in (("weather", weather, WEATHER_FEATURES), ("sar", sar, SAR_FEATURES)):
        raw = {split: [mapping[r["filename"]] for r in selected] for split, selected in rows.items()}
        scaler = fit_scaler(raw["train"], rows["train"], columns)
        save_json(output / f"scaler_{name}.json", scaler)
        arrays[name] = {split: apply_scaler(raw[split], scaler) for split in rows}
        print("SCALER " + name + " zero_variance " + json.dumps(scaler["zero_variance_features"]), flush=True)
    arrays["image"], feature_record = extract_features(rows, root, root / args.checkpoint, output, device, config)
    record.update(feature_record)
    record["status"] = "features_cached"
    save_json(output / "run_config.json", record)
    baseline_path = root / "results/image_only/validation_metrics.json"
    baseline = json.loads(baseline_path.read_text(encoding="utf-8"))
    save_json(output / "original_image_only_baseline.json", {
        "model": "original_image_only_baseline", "source": "results/image_only/validation_metrics.json",
        "scope": "Original validation cohort and original ResNet classifier kept separate from matched subset MLP ablations",
        "validation_metrics": baseline})
    comparisons = []
    for name in MODEL_INPUTS:
        result = train_model(name, arrays, rows, output, device, config)
        comparisons.append(result)
        save_csv(output / "comparison_table.csv", list(result), comparisons)
        record["best_epoch_per_model"][name] = result["best_epoch"]
        record["best_validation_macro_f1_per_model"][name] = result["macro_f1"]
        save_json(output / "run_config.json", record)
    reference = comparisons[0]
    deltas = [{"model": r["model"], **{f"delta_{metric}": r[metric] - reference[metric]
               for metric in ("macro_f1", "healthy_f1", "drought_f1", "weed_f1")}} for r in comparisons]
    save_csv(output / "validation_deltas.csv", list(deltas[0]), deltas)
    for key, name in (("sample", "sample.csv"), ("weather", "weather_daily.csv"), ("sar", "sar_features.csv"), ("assignments", "split_assignments.csv")):
        _, after = read_allowed(root / "processed" / name)
        assert after["allowed_rows_sha256"] == quality["input_audit"][key]["allowed_rows_sha256"]
    record.update(status="completed", allowed_input_rows_unchanged=True)
    save_json(output / "run_config.json", record)
    print("VALIDATION_ONLY_COMPARISON " + json.dumps(comparisons), flush=True)
    print("VALIDATION_ONLY_DELTAS " + json.dumps(deltas), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Preliminary train and validation only frozen feature MLP comparison")
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--output", type=Path, default=Path("results/mlp_multimodal_preliminary"))
    parser.add_argument("--checkpoint", type=Path, default=Path("results/image_only/best_model.pt"))
    main(parser.parse_args())
