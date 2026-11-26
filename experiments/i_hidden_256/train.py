import argparse
import json
import os
from pathlib import Path

import torch
from torch import nn

from experiments.film_f1.data import read_csv
from experiments.film_f1.train import digest, seed_everything
from experiments.linear_c1_i1 import train as shared
from experiments.linear_c1_i1.data import prepare
from experiments.linear_c1_i1.model import LinearFusion
from src.preliminary_data import save_csv, save_json


class WideWeather(LinearFusion):
    def __init__(self):
        nn.Module.__init__(self)
        self.conditioned = True
        self.classifier = nn.Sequential(nn.Linear(144, 256), nn.ReLU(),
                                        nn.Dropout(0.3), nn.Linear(256, 3))
        with torch.random.fork_rng(devices=[]):
            self.lstm = nn.LSTM(2, 32, num_layers=1, batch_first=True)
            self.projection = nn.Linear(32, 16)


def main(args):
    if not os.environ.get("SLURM_JOB_ID") or not torch.cuda.is_available():
        raise RuntimeError("Training requires a cloud Slurm GPU allocation")
    args.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(4)
    seed_everything(42)
    device = torch.device("cuda")
    data, rows, provenance = prepare(args.raw, args.inputs, args.output, device)
    config = dict(shared.CONFIG, seeds=[42], hidden_dimension=256, dropout=0.3,
                  classifier="Linear 144 to 256 ReLU Dropout 0.3 Linear 256 to 3",
                  initialization="New classifier and LSTM trained from scratch on the inherited frozen image embedding",
                  model="I_prime_h256", conditioning="Thirty daily mean temperature and derived RH pairs through LSTM",
                  comparison_scope="Historical I uses hidden width 128 with the same ReLU and dropout recipe")
    shared.CONFIG = config
    shared.LinearFusion = lambda conditioned: WideWeather()
    save_json(args.output / "run_config.json", dict(config, **provenance,
              device=torch.cuda.get_device_name(0), torch_version=str(torch.__version__),
              slurm_job_id=os.environ["SLURM_JOB_ID"]))
    result, _, _ = shared.train_one("I_prime_h256", 42, data, rows, args.output, device, None)
    result["hidden_dimension"] = 256
    save_csv(args.output / "comparison_results.csv", list(result), [result])
    original = next(r for r in read_csv(args.inputs / "original_per_seed_results.csv")
                    if r["model"] == "I" and int(r["seed"]) == 42)
    comparison = [dict(model="Historical I_h128", hidden_dimension=128, seed=42,
                       accuracy=float(original["accuracy"]), macro_f1=float(original["macro_f1"]),
                       best_epoch=int(original["best_epoch"]), epochs_run=int(original["epochs_run"]),
                       delta_macro_f1=0.0),
                  dict(model=result["model"], hidden_dimension=256, seed=42,
                       accuracy=result["accuracy"], macro_f1=result["macro_f1"],
                       best_epoch=result["best_epoch"], epochs_run=result["epochs_run"],
                       delta_macro_f1=result["macro_f1"] - float(original["macro_f1"]))]
    save_csv(args.output / "comparison_with_original.csv", list(comparison[0]), comparison)
    lines = ["I prime classifier expansion to 256", "==================================", "",
             "I prime here means the weather LSTM model I with an expanded classification head rather than an image only C prime model.",
             "The classifier is Linear 144 to 256 ReLU Dropout 0.3 Linear 256 to 3. ReLU is added after the hidden linear layer and the original dropout probability is retained.",
             "The frozen image embedding stays at 128 dimensions. A one layer LSTM with hidden size 32 and Linear 32 to 16 encodes thirty temperature and derived humidity pairs. Concatenation yields 144 dimensions.",
             "The new classifier and weather branch are trained from scratch with seed 42. Original trained I weights are not loaded into the new trainable branches.",
             "AdamW learning rate 0.001 weight decay 0.0001 batch 128 maximum thirty epochs patience five unweighted cross entropy no scheduler and natural sampling are retained.", "",
             "| Model | Hidden width | Validation Macro F1 | Accuracy | Best epoch | Epochs run |",
             "|---|---:|---:|---:|---:|---:|"]
    for r in comparison:
        lines.append(f"| {r['model']} | {r['hidden_dimension']} | {r['macro_f1']:.6f} | {r['accuracy']:.6f} | {r['best_epoch']} | {r['epochs_run']} |")
    lines += ["", "Only original publisher images labels and ERA5 archives supply sample data with the existing identity to split map. Historical predictions and metrics are evaluation references only.",
              "No original results are overwritten. Fresh extraction and cloud library differences are recorded by the reproduction audit. Historical comparisons are not bitwise identical input reruns.",
              "Layer shape changes also change random number consumption despite the same seed. This single seed on a previously explored validation split cannot establish reliable superiority or optimal width. No test payloads are loaded."]
    (args.output / "interpretation.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    assert all(digest(args.inputs / name) == value for name, value in provenance["input_sha256"].items())
    hashes = json.loads((args.output / "original_source_hashes.json").read_text())
    assert all(digest(args.raw / name) == value for name, value in hashes.items())
    save_json(args.output / "experiment_summary.json", dict(status="completed", seed=42, models=[result],
              input_files_unchanged=True, original_sources_unchanged=True, test_evaluations=0))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name in ("raw", "inputs", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    main(parser.parse_args())
