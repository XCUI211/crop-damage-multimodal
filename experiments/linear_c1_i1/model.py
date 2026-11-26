import torch
from torch import nn


class LinearFusion(nn.Module):
    def __init__(self, conditioned):
        super().__init__()
        self.classifier = nn.Linear(144, 3)
        self.conditioned = conditioned
        with torch.random.fork_rng(devices=[]):
            self.lstm = nn.LSTM(2, 32, num_layers=1, batch_first=True)
            self.projection = nn.Linear(32, 16)
        self.lstm.requires_grad_(conditioned)
        self.projection.requires_grad_(conditioned)

    def forward(self, image, weather):
        if self.conditioned:
            with torch.backends.cudnn.flags(enabled=False):
                _, (hidden, _) = self.lstm(weather)
            environment = self.projection(hidden[-1])
        else:
            environment = image.new_zeros((len(image), 16))
        return self.classifier(torch.cat((image, environment), dim=1))
