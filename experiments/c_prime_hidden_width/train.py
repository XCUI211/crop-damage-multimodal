import argparse
import json
import os
from functools import partial
from pathlib import Path

import torch
from torch import nn

from experiments.film_f1.data import read_csv
from experiments.film_f1.train import digest, seed_everything
from experiments.linear_c1_i1 import train as shared
from experiments.linear_c1_i1.data import prepare
from src.preliminary_data import save_csv, save_json


class WidthFusion(nn.Module):
    def __init__(self, conditioned, hidden):
        super().__init__()
        if conditioned:
            raise ValueError("This experiment trains image only models")
        self.classifier = nn.Sequential(nn.Linear(144, hidden), nn.ReLU(),
                                        nn.Dropout(0.3), nn.Linear(hidden, 3))

    def forward(self, image, weather):
        return self.classifier(torch.cat((image, image.new_zeros((len(image), 16))), dim=1))


def main(args):
    if not os.environ.get("SLURM_JOB_ID") or not torch.cuda.is_available():
        raise RuntimeError("Training requires a cloud Slurm GPU allocation")
    args.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(4)
    seed_everything(42)
    device = torch.device("cuda")
    data, rows, provenance = prepare(args.raw, args.inputs, args.output, device)
    config = dict(shared.CONFIG, seeds=[42], hidden_widths=[64, 32], dropout=0.3,
                  classifier="Linear 144 to hidden ReLU Dropout 0.3 Linear hidden to 3",
                  initialization="New heads trained from scratch on the frozen inherited C prime image representation",
                  comparison_scope="Only classifier hidden width changes between the two new runs")
    shared.CONFIG = config
    save_json(args.output / "run_config.json", dict(config, **provenance,
              device=torch.cuda.get_device_name(0), torch_version=str(torch.__version__),
              slurm_job_id=os.environ["SLURM_JOB_ID"]))
    results, orders = [], []
    for width in config["hidden_widths"]:
        shared.LinearFusion = partial(WidthFusion, hidden=width)
        config["hidden_dimension"] = width
        result, _, order = shared.train_one(f"C_prime_h{width}", 42, data, rows, args.output, device, None)
        result["hidden_dimension"] = width
        results.append(result)
        orders.append(order)
        save_csv(args.output / "comparison_results.csv", list(result), results)
    assert orders[0][:min(map(len, orders))] == orders[1][:min(map(len, orders))]
    original = next(r for r in read_csv(args.inputs / "original_per_seed_results.csv")
                    if r["model"] == "C_prime" and int(r["seed"]) == 42)
    comparison = [dict(model="Historical C_prime_h128", hidden_dimension=128, seed=42,
                       accuracy=float(original["accuracy"]), macro_f1=float(original["macro_f1"]),
                       best_epoch=int(original["best_epoch"]), epochs_run=int(original["epochs_run"]),
                       delta_macro_f1=0.0)]
    comparison += [dict(model=r["model"], hidden_dimension=r["hidden_dimension"], seed=42,
                        accuracy=r["accuracy"], macro_f1=r["macro_f1"], best_epoch=r["best_epoch"],
                        epochs_run=r["epochs_run"], delta_macro_f1=r["macro_f1"] - float(original["macro_f1"]))
                   for r in results]
    save_csv(args.output / "comparison_with_original.csv", list(comparison[0]), comparison)
    lines = ["C prime classifier hidden width ablation", "========================================", "",
             "Seed forty two only with hidden widths sixty four and thirty two. Original C prime process files and results remain unchanged.",
             "Both new models preserve the frozen 128 dimensional image embedding and append sixteen zeros. Only the new classifier hidden width differs. ReLU and Dropout 0.3 are retained.",
             "New classifiers are trained from scratch. The old trained 128 width classifier is not used to initialize incompatible smaller heads.",
             "AdamW learning rate 0.001 weight decay 0.0001 batch 128 maximum thirty epochs patience five unweighted cross entropy no scheduler and no weighted sampling.", "",
             "| Model | Hidden width | Validation Macro F1 | Accuracy | Best epoch | Epochs run |",
             "|---|---:|---:|---:|---:|---:|"]
    for r in comparison:
        lines.append(f"| {r['model']} | {r['hidden_dimension']} | {r['macro_f1']:.6f} | {r['accuracy']:.6f} | {r['best_epoch']} | {r['epochs_run']} |")
    lines += ["", "Fresh original image and ERA5 inputs are reconstructed with unchanged assignments. No prior feature cache or master table is a data source. Historical files are evaluation references only.",
              "The original C final classifier is only a numerical reproduction check and is not used to initialize the new classifiers.",
              "Historical comparisons involve a different compute environment and fresh feature extraction. Observed differences are recorded in backbone_reproduction_audit.json.",
              "Initialization random number consumption changes with layer shapes. Same seed does not imply matching weight tensors or dropout masks across different widths.",
              "One seed on a previously explored validation split cannot establish an optimal width or statistically reliable superiority. The upstream image embedding remains unchanged so its width is not tested. No test payload is loaded."]
    (args.output / "interpretation.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    assert all(digest(args.inputs / name) == value for name, value in provenance["input_sha256"].items())
    hashes = json.loads((args.output / "original_source_hashes.json").read_text())
    assert all(digest(args.raw / name) == value for name, value in hashes.items())
    save_json(args.output / "experiment_summary.json", dict(status="completed", seed=42,
              models=results, input_files_unchanged=True, original_sources_unchanged=True,
              matched_batch_orders=True, test_evaluations=0))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name in ("raw", "inputs", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    main(parser.parse_args())
