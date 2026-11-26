import argparse
import copy
import math
import platform
import time
from pathlib import Path

import timm
import torch
import torchvision.transforms as T
from PIL import Image
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset

from ..io import read_json, sha256, write_csv, write_json
from .data import worker_init
from .finetune import lr_factor, setup
from .models import create
from .pool import build_pool


class MultiCrop(Dataset):
    def __init__(self, raw, filenames, mean, std, config):
        normalize = T.Compose([T.ToTensor(), T.Normalize(mean, std)])
        # Mild photometric changes only because colour such as yellowing is itself evidence of drought
        color = T.RandomApply([T.ColorJitter(0.2, 0.2, 0.1, 0.0)], p=0.8)
        blur = T.RandomApply([T.GaussianBlur(9, (0.1, 2.0))], p=0.5)
        self.views = [T.Compose([T.RandomResizedCrop(config["global_size"], scale=(0.32, 1.0)),
                                 T.RandomHorizontalFlip(), color, blur, normalize])] * 2 + \
                     [T.Compose([T.RandomResizedCrop(config["local_size"], scale=(0.05, 0.32)),
                                 T.RandomHorizontalFlip(), color, blur, normalize])] * config["local_crops"]
        self.raw, self.filenames, self.draft = Path(raw), filenames, tuple(config["decode_size"])

    def __len__(self):
        return len(self.filenames)

    def __getitem__(self, index):
        with Image.open(self.raw / "images" / self.filenames[index]) as source:
            source.draft("RGB", self.draft)
            image = source.convert("RGB")
        return [view(image) for view in self.views]


class Head(nn.Module):
    # Projection head whose last layer compares normalised codes with normalised prototypes as in DINO
    def __init__(self, dim, prototypes, hidden=2048, bottleneck=256):
        super().__init__()
        self.mlp = nn.Sequential(nn.Linear(dim, hidden), nn.GELU(), nn.Linear(hidden, hidden), nn.GELU(),
                                 nn.Linear(hidden, bottleneck))
        self.prototypes = nn.Parameter(torch.randn(prototypes, bottleneck) * 0.02)

    def forward(self, x):
        return F.normalize(self.mlp(x), dim=-1) @ F.normalize(self.prototypes, dim=-1).T


def trainable(backbone, blocks):
    for parameter in backbone.parameters():
        parameter.requires_grad = False
    for module in list(backbone.blocks[-blocks:]) + [backbone.norm]:
        for parameter in module.parameters():
            parameter.requires_grad = True


def dino_loss(student, teacher, center, config, teacher_temp):
    targets = F.softmax((teacher - center) / teacher_temp, dim=-1).chunk(2)
    logs = F.log_softmax(student / config["student_temp"], dim=-1).chunk(2 + config["local_crops"])
    terms = [-(t * s).sum(-1).mean() for i, t in enumerate(targets) for j, s in enumerate(logs) if i != j]
    return sum(terms) / len(terms)


def schedules(config, step, total, steps_per_epoch):
    warm = config["teacher_temp_warmup_epochs"] * steps_per_epoch
    low, high = config["teacher_temp"]
    teacher_temp = low + (high - low) * min(1.0, step / warm)
    momentum = 1 - (1 - config["teacher_momentum"]) * (math.cos(math.pi * step / total) + 1) / 2
    return teacher_temp, momentum


def main(args):
    config = read_json(args.config)
    setup(config["seed"])
    args.output.mkdir(parents=True, exist_ok=True)
    started, checkpoint = time.time(), args.output / "checkpoint.pt"
    pool, _, audit = build_pool(args.raw, args.assignments)
    write_json(args.output / "pool_audit.json", audit)
    write_csv(args.output / "pool.csv", [dict(filename=r["filename"], farmer_unique_id=r["farmer_unique_id"],
                                              status=r["status"]) for r in pool])
    student, mean, std = create(config["backbone"], 0, config["drop_path"])
    trainable(student, config["trainable_blocks"])
    teacher = copy.deepcopy(student).eval()
    for parameter in teacher.parameters():
        parameter.requires_grad = False
    head = Head(student.num_features, config["prototypes"])
    teacher_head = copy.deepcopy(head)
    for parameter in teacher_head.parameters():
        parameter.requires_grad = False
    student, teacher, head, teacher_head = student.cuda(), teacher.cuda(), head.cuda(), teacher_head.cuda()
    center = torch.zeros(1, config["prototypes"], device="cuda")
    blocks = [p for p in student.parameters() if p.requires_grad]
    groups = [dict(params=[p for p in blocks if p.ndim > 1], lr=config["lr_blocks"], weight_decay=config["weight_decay"]),
              dict(params=[p for p in blocks if p.ndim <= 1], lr=config["lr_blocks"], weight_decay=0.0),
              dict(params=[p for p in head.parameters() if p.ndim > 1], lr=config["lr_head"], weight_decay=config["weight_decay"]),
              dict(params=[p for p in head.parameters() if p.ndim <= 1], lr=config["lr_head"], weight_decay=0.0)]
    for group in groups:
        group["base_lr"] = group["lr"]
    optimizer = torch.optim.AdamW(groups)
    data = DataLoader(MultiCrop(args.raw, [r["filename"] for r in pool], mean, std, config),
                      batch_size=config["batch_size"], shuffle=True, drop_last=True, num_workers=config["workers"],
                      worker_init_fn=worker_init, pin_memory=True, persistent_workers=True,
                      generator=torch.Generator().manual_seed(config["seed"]))
    steps_per_epoch = len(data)
    total, warmup = config["epochs"] * steps_per_epoch, config["warmup_epochs"] * steps_per_epoch
    history, start = [], 1
    if checkpoint.exists():
        state = torch.load(checkpoint, map_location="cpu")
        for module, key in ((student, "student"), (teacher, "teacher"), (head, "head"), (teacher_head, "teacher_head")):
            module.load_state_dict(state[key])
        optimizer.load_state_dict(state["optimizer"])
        center.copy_(state["center"])
        history, start = state["history"], state["epoch"] + 1
        del state
        print("RESUME", start, flush=True)
    for epoch in range(start, config["epochs"] + 1):
        student.train()
        head.train()
        sums = dict(loss=0.0, teacher_entropy=0.0, usage_entropy=0.0)
        step = (epoch - 1) * steps_per_epoch
        for views in data:
            factor = lr_factor(step, total, warmup)
            teacher_temp, momentum = schedules(config, step, total, steps_per_epoch)
            for group in optimizer.param_groups:
                group["lr"] = group["base_lr"] * factor
            views = [v.cuda(non_blocking=True) for v in views]
            with torch.autocast("cuda", dtype=torch.bfloat16):
                with torch.no_grad():
                    teacher_out = teacher_head(teacher(torch.cat(views[:2]))).float()
                student_out = head(torch.cat([student(torch.cat(views[:2])), student(torch.cat(views[2:]))])).float()
            loss = dino_loss(student_out, teacher_out, center, config, teacher_temp)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            if epoch <= config["freeze_prototypes_epochs"]:
                head.prototypes.grad = None
            optimizer.step()
            with torch.no_grad():
                for source, target in zip(list(student.parameters()) + list(head.parameters()),
                                          list(teacher.parameters()) + list(teacher_head.parameters())):
                    target.mul_(momentum).add_(source.detach(), alpha=1 - momentum)
                probabilities = F.softmax((teacher_out - center) / teacher_temp, dim=-1)
                center.mul_(config["center_momentum"]).add_(teacher_out.mean(0, keepdim=True),
                                                             alpha=1 - config["center_momentum"])
                usage = probabilities.mean(0)
                sums["loss"] += loss.item()
                sums["teacher_entropy"] += float(-(probabilities * probabilities.clamp_min(1e-12).log()).sum(-1).mean())
                sums["usage_entropy"] += float(-(usage * usage.clamp_min(1e-12).log()).sum())
            step += 1
        scale = math.log(config["prototypes"])
        record = dict(epoch=epoch, loss=sums["loss"] / steps_per_epoch,
                      teacher_entropy_fraction=sums["teacher_entropy"] / steps_per_epoch / scale,
                      prototype_usage_entropy_fraction=sums["usage_entropy"] / steps_per_epoch / scale,
                      teacher_temp=teacher_temp, momentum=momentum, minutes=round((time.time() - started) / 60, 1))
        history.append(record)
        print("EPOCH", epoch, round(record["loss"], 4), round(record["teacher_entropy_fraction"], 3),
              round(record["prototype_usage_entropy_fraction"], 3), flush=True)
        torch.save(dict(student=student.state_dict(), teacher=teacher.state_dict(), head=head.state_dict(),
                        teacher_head=teacher_head.state_dict(), optimizer=optimizer.state_dict(), center=center.cpu(),
                        history=history, epoch=epoch), checkpoint)
        write_csv(args.output / "history.csv", history)
        if epoch < config["epochs"] and (time.time() - started) / 60 > args.time_budget_minutes:
            print("PAUSED_FOR_RESUBMISSION", epoch, flush=True)
            return
    torch.save(teacher.state_dict(), args.output / "adapted_backbone.pt")
    checkpoint.unlink()
    write_json(args.output / "run_config.json", dict(
        config=config, mean=list(mean), std=list(std), git_commit=args.git_commit,
        config_sha256=sha256(args.config), assignments_sha256=sha256(args.assignments),
        trainable_backbone_parameters=sum(p.numel() for p in blocks), python=platform.python_version(),
        torch=torch.__version__, timm=timm.__version__, device=torch.cuda.get_device_name(0),
        exported="Teacher backbone weights after the last epoch with the projection head discarded",
        labels_used="None of the manual labels or publisher automatic predictions are read for training"))
    write_json(args.output / "experiment_summary.json", dict(status="completed", test_evaluations=0))
    print("RUN_COMPLETE", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name in ("config", "raw", "assignments", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--git-commit", required=True)
    parser.add_argument("--time-budget-minutes", type=float, default=215)
    main(parser.parse_args())
