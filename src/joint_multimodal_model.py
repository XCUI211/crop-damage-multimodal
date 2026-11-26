import torch
from torch import nn
from torchvision.models import ResNet50_Weights, resnet50


class JointMultimodalModel(nn.Module):
    def __init__(self, use_weather, use_sar, weights=ResNet50_Weights.DEFAULT, dropout=0.3):
        super().__init__()
        self.use_weather = use_weather
        self.use_sar = use_sar
        self.backbone = resnet50(weights=weights)
        self.backbone.fc = nn.Identity()
        self.image_projection = nn.Sequential(
            nn.Linear(2048, 256), nn.ReLU(), nn.LayerNorm(256), nn.Dropout(dropout)
        )
        self.weather_projection = (
            nn.Sequential(nn.Linear(20, 64), nn.ReLU(), nn.LayerNorm(64), nn.Dropout(dropout))
            if use_weather else None
        )
        self.sar_projection = (
            nn.Sequential(nn.Linear(3, 16), nn.ReLU(), nn.LayerNorm(16), nn.Dropout(dropout))
            if use_sar else None
        )
        fusion_width = 256 + (64 if use_weather else 0) + (16 if use_sar else 0)
        self.fusion_classifier = nn.Sequential(
            nn.Linear(fusion_width, 128), nn.ReLU(), nn.Dropout(dropout), nn.Linear(128, 3)
        )

    def forward(self, images, weather=None, sar=None):
        encoded = [self.image_projection(self.backbone(images))]
        if self.use_weather:
            if weather is None:
                raise ValueError('Weather features are required for this model')
            encoded.append(self.weather_projection(weather))
        if self.use_sar:
            if sar is None:
                raise ValueError('SAR features are required for this model')
            encoded.append(self.sar_projection(sar))
        return self.fusion_classifier(torch.cat(encoded, dim=1))

    def configure_stage(self, stage):
        if stage not in {'warmup', 'joint'}:
            raise ValueError(f'Unknown training stage: {stage}')
        for parameter in self.backbone.parameters():
            parameter.requires_grad = False
        if stage == 'joint':
            for parameter in self.backbone.layer4.parameters():
                parameter.requires_grad = True
        self.backbone.eval()
        if stage == 'joint':
            self.backbone.layer4.train()
        for module in (self.image_projection, self.weather_projection, self.sar_projection, self.fusion_classifier):
            if module is not None:
                module.train()

    def new_parameters(self):
        modules = [self.image_projection, self.weather_projection, self.sar_projection, self.fusion_classifier]
        return [parameter for module in modules if module is not None for parameter in module.parameters()]

    def layer4_parameters(self):
        return list(self.backbone.layer4.parameters())
