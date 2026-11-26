import torch
from torch import nn
from torchvision.models import resnet50


class FilmResNet(nn.Module):
    def __init__(self, environment_size, conditioned=True, hidden_size=64, dropout=0.3):
        super().__init__()
        self.backbone = resnet50(weights=None)
        self.backbone.fc = nn.Identity()
        self.embedding = nn.Sequential(
            nn.Linear(2048, 512), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(512, 128), nn.ReLU(), nn.Dropout(dropout),
        )
        self.classifier = nn.Sequential(
            nn.Linear(128, 128), nn.ReLU(), nn.Dropout(dropout), nn.Linear(128, 3),
        )
        self.conditioned = conditioned
        with torch.random.fork_rng(devices=[]):
            self.generator = nn.Sequential(
                nn.Linear(environment_size, hidden_size), nn.ReLU(),
                nn.Linear(hidden_size, 2048),
            )
        nn.init.zeros_(self.generator[-1].weight)
        nn.init.zeros_(self.generator[-1].bias)
        self.backbone.requires_grad_(False)
        self.backbone.layer4.requires_grad_(True)
        self.generator.requires_grad_(conditioned)

    def load_c_prime(self, backbone_path, projection_path, classifier_path):
        backbone = torch.load(backbone_path, map_location="cpu", weights_only=True)
        projection = torch.load(projection_path, map_location="cpu", weights_only=True)
        classifier = torch.load(classifier_path, map_location="cpu", weights_only=True)
        expected = {"healthy": 0, "drought": 1, "weed": 2}
        if backbone["label_mapping"] != expected or projection["label_mapping"] != expected:
            raise ValueError("Checkpoint label mapping mismatch")
        if not classifier["zero_environment"]:
            raise ValueError("Expected the image only C prime checkpoint")
        state = {k: v for k, v in backbone["model_state_dict"].items() if not k.startswith("fc.")}
        self.backbone.load_state_dict(state, strict=True)
        state = {k: v for k, v in projection["model_state_dict"].items() if not k.startswith("6.")}
        self.embedding.load_state_dict(state, strict=True)
        state = classifier["model_state_dict"]
        self.classifier.load_state_dict({
            "0.weight": state["classifier.0.weight"][:, :128],
            "0.bias": state["classifier.0.bias"],
            "3.weight": state["classifier.3.weight"],
            "3.bias": state["classifier.3.bias"],
        }, strict=True)

    def train(self, mode=True):
        super().train(mode)
        self.backbone.conv1.eval()
        self.backbone.bn1.eval()
        self.backbone.layer1.eval()
        self.backbone.layer2.eval()
        self.backbone.layer3.eval()
        return self

    def frozen_features(self, image):
        with torch.no_grad():
            x = self.backbone.maxpool(self.backbone.relu(self.backbone.bn1(self.backbone.conv1(image))))
            x = self.backbone.layer1(x)
            x = self.backbone.layer2(x)
            return self.backbone.layer3(x)

    def modulate(self, features, environment):
        delta_gamma, delta_beta = self.generator(environment).chunk(2, dim=1)
        return (1 + delta_gamma[:, :, None, None]) * features + delta_beta[:, :, None, None]

    def forward(self, image, environment):
        x = self.frozen_features(image)
        return self.forward_features(x, environment)

    def forward_features(self, x, environment):
        if self.conditioned:
            x = self.modulate(x, environment)
        x = self.backbone.layer4(x)
        x = self.backbone.avgpool(x).flatten(1)
        return self.classifier(self.embedding(x))
