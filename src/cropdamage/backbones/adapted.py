import argparse
from pathlib import Path

import torch

from ..io import read_json, sha256, write_json
from . import finetune
from .models import create


def loader_of(weights):
    def adapted_create(key, num_classes=0, drop_path=0.0):
        model, mean, std = create(key, num_classes, drop_path)
        missing, unexpected = model.load_state_dict(torch.load(weights, map_location="cpu"), strict=False)
        if unexpected or any(not name.startswith("head.") for name in missing):
            raise ValueError(f"Adapted weights do not match the backbone missing {missing} unexpected {unexpected}")
        return model, mean, std
    return adapted_create


def main(args):
    config = read_json(args.config)
    weights = args.output.parent / config["adapted_from"] / "adapted_backbone.pt"
    args.output.mkdir(parents=True, exist_ok=True)
    write_json(args.output / "adaptation_source.json", dict(
        adapted_from=config["adapted_from"], weights_sha256=sha256(weights),
        rule="Same fine tuning recipe and code as step 1 with only the initial backbone weights replaced"))
    # The step 1 fine tuning loop is reused unchanged and only its model constructor is swapped
    finetune.create = loader_of(weights)
    finetune.main(args)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name in ("config", "raw", "assignments", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--git-commit", required=True)
    parser.add_argument("--time-budget-minutes", type=float, default=215)
    main(parser.parse_args())
