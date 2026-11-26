import timm
import torch

from ..features.images import IMAGENET_MEAN, IMAGENET_STD, load_backbone
from .data import BACKBONES

HISTORICAL = "resnet50_eotg_finetuned224"


def create(key, num_classes=0, drop_path=0.0, historical_path=None):
    if key == HISTORICAL:
        return load_backbone(historical_path), IMAGENET_MEAN, IMAGENET_STD
    spec = BACKBONES[key]
    options = dict(pretrained=True, num_classes=num_classes, drop_path_rate=drop_path)
    if spec["patch"]:
        options["dynamic_img_size"] = True
    model = timm.create_model(spec["timm"], **options)
    return model, tuple(model.pretrained_cfg["mean"]), tuple(model.pretrained_cfg["std"])


def embed(model, images):
    if hasattr(model, "num_prefix_tokens"):
        tokens = model.forward_features(images)
        return torch.cat([tokens[:, 0], tokens[:, model.num_prefix_tokens:].mean(1)], dim=1)
    return model(images)
