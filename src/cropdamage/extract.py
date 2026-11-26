import argparse
import platform
from pathlib import Path

import numpy as np
import torch
import torchvision

from .data.cohort import read_cohort
from .features.images import TRANSFORM_RULE, extract, load_backbone, save_cache
from .io import sha256, write_json
from .rng import deterministic


def main(args):
    deterministic()
    if not torch.cuda.is_available():
        raise RuntimeError("Feature extraction requires a CUDA device")
    args.output.mkdir(parents=True, exist_ok=False)
    device = torch.device("cuda")
    rows, audit = read_cohort(args.raw, args.assignments, tuple(args.splits))
    backbone = load_backbone(args.backbone)
    caches = {}
    for split in args.splits:
        selected = [r for r in rows if r["split"] == split]
        path = args.output / f"features_{split}.npz"
        save_cache(path, selected, extract(selected, args.raw, backbone, args.size, device, args.batch_size, args.workers))
        caches[split] = dict(file=path.name, samples=len(selected), sha256=sha256(path))
    write_json(args.output / "cohort_audit.json", audit)
    write_json(args.output / "manifest.json", dict(
        caches=caches, image_size=args.size, transform=TRANSFORM_RULE, batch_size=args.batch_size,
        autocast="CUDA autocast float16 forward then float32 storage", backbone_sha256=sha256(args.backbone),
        assignments_sha256=sha256(args.assignments), upstream_training_splits=args.upstream_splits,
        upstream_note="Splits whose images trained the frozen backbone or C head and must not be evaluation data",
        git_commit=args.git_commit, python=platform.python_version(), torch=torch.__version__,
        torchvision=torchvision.__version__, numpy=np.__version__, device=torch.cuda.get_device_name(0)))
    print("FEATURES_COMPLETE", args.output, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name in ("raw", "assignments", "backbone", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--splits", nargs="+", default=["train", "val"])
    parser.add_argument("--upstream-splits", nargs="+", default=["train"])
    parser.add_argument("--size", type=int, default=384)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--git-commit", required=True)
    main(parser.parse_args())
