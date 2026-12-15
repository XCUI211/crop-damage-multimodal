# Multimodal crop damage classification

Code for classifying maize damage (healthy, drought, weed) in smallholder smartphone photographs from Kenya, and for testing whether low-cost environmental data (ERA5 weather, TAMSAT rainfall, Sentinel-1 backscatter, days after sowing) adds information to the image. It accompanies the ECPA 2027 paper and the bachelor thesis.

## Data

The photographs, manual labels and environmental point extracts come from the Eyes on the Ground dataset (Waithaka et al., 2022, https://doi.org/10.34911/rdnt.1bs2jw, licence CC-BY-SA-4.0). They are not redistributed here. Download the archive `EotG_data_final.tar.gz` (about 2.5 GB) from https://source.coop/lacuna/eyes-on-the-ground and place it at `downloads/EotG_data_final.tar.gz`.

The only data file in this repository is `processed/split_assignments.csv`, the farmer-grouped train, validation and test assignment of every photograph used. No farmer appears in more than one split.

## Environment

Run everything from the repository root.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

The results were produced in two environments, and each run records its versions in its `run_config.json`:

- Frozen ResNet-50 experiments (data preparation, image baseline, C′ and the matched fusion models I, G, L, D, E′): Python 3.13, PyTorch 2.14.1 with CUDA 13.0, one NVIDIA GeForce RTX 4050 Laptop GPU.
- End-to-end fine-tuning (DINOv2, ResNet-50), cross-fitting, late fusion, FiLM and the final test: Python 3.11.3, PyTorch 2.1.2, torchvision 0.16.0, timm 1.0.15, NVIDIA L4 or A100 GPUs on a Slurm cluster. `requirements.txt` pins this environment.

GPU training is not bit-for-bit deterministic across hardware and library versions, so small differences in the third decimal of macro F1 are expected.

## Step 1: data preparation

```bash
python scripts/inspect_and_extract.py           # extracts to raw/EotG_data_final.tar/
python scripts/build_multimodal_master.py
python scripts/build_sample_table.py
python scripts/build_weather_daily.py
python scripts/build_sar_features.py
python scripts/create_farmer_splits.py
git diff --exit-code processed/split_assignments.csv   # the split must match the committed file
```

The build scripts take `--root` (default `.`) and `--raw-root` (default `raw/EotG_data_final.tar/EotG_data_final_no_git`). `create_farmer_splits.py` adds the split column to the processed tables, which later steps need. Its assignment is deterministic, so it reproduces the committed `processed/split_assignments.csv`, and the `git diff` check confirms it. The damage label mapping is in `src/process/damage_mapping.json`.

The later commands use

```bash
RAW=raw/EotG_data_final.tar/EotG_data_final_no_git
SPLIT=processed/split_assignments.csv
COMMIT=$(git rev-parse HEAD)
```

## Step 2: frozen ResNet-50 image model and matched fusion comparisons

These scripts read and write fixed paths under `results/` and must run in this order.

```bash
python -m src.train_image                       # results/image_only, ResNet-50 image baseline
python -m src.run_preliminary                   # results/mlp_multimodal_preliminary, matched sample lists
python -m src.run_image_resolution              # results/image_resolution_ablation/C_full_image_384, frozen features and image head
python analysis/era5_integration_statistics/analyze_era5.py

python experiments/matched_comparisons/c_frozen_era5_mlp/run_experiment.py
python experiments/matched_comparisons/c_prime_d_controlled/run_experiment.py
python experiments/matched_comparisons/c_prime_e_controlled/run_experiment.py
python experiments/matched_comparisons/c_prime_g_controlled/run_experiment.py
python experiments/matched_comparisons/c_prime_i_lstm_controlled/build_daily.py
python experiments/matched_comparisons/c_prime_i_lstm_controlled/run_experiment.py
python experiments/matched_comparisons/c_prime_i_five_seeds/run_experiment.py        # C′ and I, five seeds
python experiments/matched_comparisons/c_prime_g_five_seeds/run_experiment.py
python experiments/matched_comparisons/c_prime_l_das_five_seeds/prepare_das.py
python experiments/matched_comparisons/c_prime_l_das_five_seeds/run_experiment.py
python experiments/matched_comparisons/i_shuffled_weather_control/run_experiment.py

for c in d e shuffled; do
  python experiments/seed_repeats/run_seed_repeats.py --comparison $c --out results/seed_repeats_$c
done
```

Each five-seed run uses the seeds 42, 123, 2024, 3407 and 9999. Within a seed, the control and the fusion model share the frozen image embedding, the classifier initial weights and the data order, and the scripts under `experiments/matched_comparisons` write a `control_audit.json` that checks this.

FiLM on the fine-tuned ResNet layer 4 (F1 against its image-only control F′), five seeds. Put `results/image_only/best_model.pt` as `backbone.pt`, `results/image_resolution_ablation/C_full_image_384/best_matched_image_only.pt` as `projection.pt`, `results/c_prime_i_five_seeds/C_prime_seed_42/best.pt` as `c_prime.pt` and the split file as `split_assignments.csv` into one inputs folder, then run

```bash
python -m experiments.film_f1.train --raw $RAW --inputs <inputs folder> --output results/film_f1_seed<seed>_20261130_run1 --cache <cache folder> --seed <seed>
```

The FiLM test evaluation and the validation summary look for runs under exactly these folder names.

## Step 3: end-to-end fine-tuning and late fusion

```bash
for s in 42 123 2024 3407 9999; do
  python -m src.cropdamage.backbones.finetune --config configs/finetune_dinov2_512_es_seed$s.json \
    --raw $RAW --assignments $SPLIT --output results/finetune_dinov2_512_es_seed$s --git-commit $COMMIT
  python -m src.cropdamage.backbones.finetune --config configs/finetune_resnet50_512_es_seed$s.json \
    --raw $RAW --assignments $SPLIT --output results/finetune_resnet50_512_es_seed$s --git-commit $COMMIT
done

for k in 0 1 2 3 4; do
  python -m src.cropdamage.backbones.crossfit --config configs/crossfit_dinov2_512_es_fold$k.json \
    --raw $RAW --assignments $SPLIT --output results/crossfit_dinov2_512_es_fold$k --git-commit $COMMIT
done

python -m src.cropdamage.backbones.late_fusion --config configs/late_fusion_dinov2_crossfit_v1.json \
  --raw $RAW --assignments $SPLIT --predictions results --output results/late_fusion_dinov2_crossfit_v1 --git-commit $COMMIT
python -m src.cropdamage.backbones.late_fusion_grouping --config configs/late_fusion_grouping_check_v1.json \
  --raw $RAW --assignments $SPLIT --predictions results --output results/late_fusion_grouping_check_v1 --git-commit $COMMIT
```

The output folder names must match the run names in the configs, because the late fusion and final test configs refer to runs by those names. Each fine-tuning run stops itself after `--time-budget-minutes` (default 215). No script in this step reads the test split.

## Step 4: final test

The test split is read only in this step. The models were fixed on validation before any test read.

```bash
python analysis/c_prime_i_final_test/prepare_test.py
python analysis/c_prime_i_final_test/evaluate_test.py      # C′ and I test predictions, five seeds
python analysis/film_final_test/evaluate_test.py --raw $RAW --assignments $SPLIT --results results --output analysis/film_final_test/results_v2
python analysis/final_test_v2/make_validation_summary.py --existing analysis/c_prime_i_final_test/summary_mean_std.csv \
  --results results --output analysis/final_test_v2/validation_summary.csv
```

`final_test` reloads every new model, checks that it reproduces its stored validation predictions, and only then predicts the test split. Models evaluated earlier enter through an `--existing` folder holding each file listed under `existing_models` in the config, renamed to `<model name>.csv`, together with the file named in `existing_validation_summary`. The script below builds that folder.

```bash
stage() { python - "$1" "$2" <<'EOF'
import json, shutil, sys
from pathlib import Path
config, target = json.loads(Path(sys.argv[1]).read_text()), Path(sys.argv[2])
target.mkdir(parents=True, exist_ok=True)
for name, source in config["existing_models"].items():
    shutil.copyfile(source, target / f"{name}.csv")
summary = Path(config["existing_validation_summary"])
shutil.copyfile(summary, target / summary.name)
EOF
}

stage configs/final_test_v1.json results/existing_v1
python -m src.cropdamage.backbones.final_test --config configs/final_test_v1.json --raw $RAW --assignments $SPLIT \
  --predictions results --existing results/existing_v1 --output results/final_test_v1 --git-commit $COMMIT
stage configs/final_test_v2.json results/existing_v2
python -m src.cropdamage.backbones.final_test --config configs/final_test_v2.json --raw $RAW --assignments $SPLIT \
  --predictions results --existing results/existing_v2 --output results/final_test_v2 --git-commit $COMMIT
```

Version 2 adds the remaining DINOv2 and ResNet-50 seeds and the FiLM models to version 1, and reads the version 1 test predictions of the first seeds.

## Where the paper results come from

| ECPA 2027 paper | Produced by | Output |
|---|---|---|
| Table 1, data set counts | Step 1 | printed by `create_farmer_splits.py`, also in `data_audit.json` of every Step 3 run |
| Figure 2, matched validation differences | Step 2 | `results/c_prime_*_five_seeds`, `results/seed_repeats_*`, `results/i_shuffled_weather_control`, `results/film_f1_seed*` |
| Table 3, test results | Steps 2 to 4 | `results/final_test_v2` |
| Table 4, late fusion log loss changes | Step 3 | `results/late_fusion_dinov2_crossfit_v1` |
| Figure 3, cross-fitting grouping check | Step 3 | `results/late_fusion_grouping_check_v1` |

The `analysis/` folders contain the descriptive and diagnostic analyses of the thesis. Each runs from the repository root after the steps whose outputs it reads.

## Reference

Waithaka, L., Kramer, B., Hufkens, K., Kivuva, B. and Mansabdar, S. 2022. Eyes on the Ground image data, version 1.0. Radiant MLHub. https://doi.org/10.34911/rdnt.1bs2jw
