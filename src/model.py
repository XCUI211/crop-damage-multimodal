from torch import nn
from torchvision.models import resnet50, ResNet50_Weights


def build_model():
    weights = ResNet50_Weights.DEFAULT
    model = resnet50(weights=weights)
    # Keep the pretrained feature extractor and replace only its final classifier
    model.fc = nn.Linear(model.fc.in_features, 3)
    return model, weights


def configure_stage(model, stage):
    for parameter in model.parameters():
        parameter.requires_grad = stage == "finetune"
    for parameter in model.fc.parameters():
        parameter.requires_grad = True
    if stage == "head":
        # Evaluation mode also freezes the running statistics in batch normalization
        model.eval()
        model.fc.train()
    else:
        model.train()
