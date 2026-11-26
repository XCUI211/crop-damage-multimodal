import torch
from torch import nn


MODALITIES = {"matched_image_only": ("image",), "image_weather": ("image", "weather"),
              "image_weather_sar": ("image", "weather", "sar")}
PROJECTION_DIMENSIONS = {"image": 256, "weather": 64, "sar": 16}


class BranchClassifier(nn.Module):
    def __init__(self, model_name, input_dimensions, dropout=0.3):
        super().__init__()
        self.modalities = MODALITIES[model_name]
        self.encoders = nn.ModuleDict({
            name: nn.Sequential(nn.Linear(input_dimensions[name], PROJECTION_DIMENSIONS[name]),
                                nn.ReLU(), nn.LayerNorm(PROJECTION_DIMENSIONS[name]), nn.Dropout(dropout))
            for name in self.modalities
        })
        dimension = sum(PROJECTION_DIMENSIONS[name] for name in self.modalities)
        self.classifier = nn.Sequential(nn.Linear(dimension, 128), nn.ReLU(), nn.Dropout(dropout), nn.Linear(128, 3))

    def forward(self, *inputs):
        assert len(inputs) == len(self.modalities)
        # Each modality is projected separately before the first fusion operation
        encoded = [self.encoders[name](value) for name, value in zip(self.modalities, inputs)]
        fused = torch.cat(encoded, dim=1) if len(encoded) > 1 else encoded[0]
        return self.classifier(fused)
