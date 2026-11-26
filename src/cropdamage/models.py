import torch
from torch import nn

from .data.cohort import CLASSES
from .rng import seeded

FUSIONS = ("zero", "concat", "film", "residual")


def c_head():
    return nn.Sequential(nn.Linear(2048, 512), nn.ReLU(), nn.Dropout(0.3), nn.Linear(512, 128), nn.ReLU(),
                         nn.Dropout(0.3), nn.Linear(128, len(CLASSES)))


def load_c_head(path):
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    if checkpoint["label_mapping"] != {c: i for i, c in enumerate(CLASSES)}:
        raise ValueError("C head label mapping differs from CLASSES")
    head = c_head()
    head.load_state_dict(checkpoint["model_state_dict"], strict=True)
    return head.requires_grad_(False).eval()


@torch.no_grad()
def c_outputs(head, features, batch_size=4096):
    embeddings, logits = [], []
    for start in range(0, len(features), batch_size):
        block = torch.as_tensor(features[start:start + batch_size], dtype=torch.float32)
        embeddings.append(head[:-1](block))
        logits.append(head(block))
    return torch.cat(embeddings), torch.cat(logits)


def classifier(inputs, hidden, dropout):
    if not hidden:
        return nn.Linear(inputs, len(CLASSES))
    return nn.Sequential(nn.Linear(inputs, hidden), nn.ReLU(), nn.Dropout(dropout), nn.Linear(hidden, len(CLASSES)))


class Recurrent(nn.Module):
    def __init__(self, kind, channels, hidden, width):
        super().__init__()
        self.cell = {"lstm": nn.LSTM, "gru": nn.GRU}[kind](channels, hidden, batch_first=True)
        self.projection = nn.Linear(hidden, width)

    def forward(self, sequence):
        with torch.backends.cudnn.flags(enabled=False):
            _, state = self.cell(sequence)
        hidden = state[0] if isinstance(state, tuple) else state
        return self.projection(hidden[-1])


def encoder(spec, width):
    kind = spec["kind"]
    if kind == "mlp":
        return nn.Sequential(nn.Linear(spec["inputs"], width), nn.ReLU())
    if kind in ("lstm", "gru"):
        return Recurrent(kind, spec["inputs"], spec["hidden"], width)
    raise ValueError(f"Unknown environment encoder {kind}")


def legacy_classifier(seed, inputs, hidden, dropout, environment_width, fusion):
    if fusion != "zero":
        raise ValueError("Legacy random number handling is only defined for the historical C prime control")
    torch.manual_seed(seed)
    nn.Sequential(nn.Linear(1, environment_width), nn.ReLU())
    return classifier(inputs, hidden, dropout)


class FusionModel(nn.Module):
    def __init__(self, seed, image_width=128, environment_width=16, hidden=128, dropout=0.3, fusion="zero",
                 environment=None, legacy_rng=False):
        super().__init__()
        if fusion not in FUSIONS or (fusion == "zero") != (environment is None):
            raise ValueError("Zero fusion requires no environment encoder and other fusions require one")
        self.fusion, self.environment_width = fusion, environment_width
        inputs = image_width if fusion == "film" else image_width + environment_width
        if legacy_rng:
            self.classifier = legacy_classifier(seed, inputs, hidden, dropout, environment_width, fusion)
        else:
            with seeded(seed, "classifier"):
                self.classifier = classifier(inputs, hidden, dropout)
        self.encoder = self.modulation = None
        if environment is not None:
            with seeded(seed, "environment"):
                self.encoder = encoder(environment, environment_width)
                if fusion in ("film", "residual"):
                    outputs = 2 * image_width if fusion == "film" else len(CLASSES)
                    self.modulation = nn.Linear(environment_width, outputs)
                    nn.init.zeros_(self.modulation.weight)
                    nn.init.zeros_(self.modulation.bias)

    def forward(self, image, environment):
        if self.fusion == "zero":
            return self.classifier(torch.cat((image, image.new_zeros(len(image), self.environment_width)), 1))
        code = self.encoder(environment)
        if self.fusion == "concat":
            return self.classifier(torch.cat((image, code), 1))
        if self.fusion == "film":
            gamma, beta = self.modulation(code).chunk(2, dim=1)
            return self.classifier((1 + gamma) * image + beta)
        base = self.classifier(torch.cat((image, image.new_zeros(len(image), self.environment_width)), 1))
        return base + self.modulation(code)
