import torch
from torch import nn
from typing import Union, Sequence
from jaxtyping import Float

from src.modules.components.blocks import LinearBlock


class DenseNet(nn.Module):

    def __init__(self, in_features, out_features, time_dim=64, steps=1000):
        super().__init__()

        features = [in_features + time_dim] * 2
        self.model = nn.Sequential(
            *[nn.Sequential(
                nn.Linear(i, o),
                nn.SiLU()
            ) for i, o in zip(features[:-1], features[1:])],

            nn.Linear(features[-1], out_features),
        )

    def forward(self, x):
        x = x.view(x.size(0), -1)
        return self.model(x)


class DenseNetWithSkip(nn.Module):

    def __init__(self, in_features, out_features, hidden_features=256, depth=3):
        super().__init__()
        self.proj_in = nn.Linear(in_features, hidden_features)
        self.blocks = nn.ModuleList([
            nn.Sequential(
                nn.LayerNorm(hidden_features),
                nn.Linear(hidden_features, hidden_features),
                nn.SiLU(),
                nn.Linear(hidden_features, hidden_features),
            ) for _ in range(depth)
        ])
        self.proj_out = nn.Linear(hidden_features, out_features)

    def forward(self, x):
        x = x.view(x.size(0), -1)
        x = self.proj_in(x)
        for block in self.blocks:
            x = x + block(x)
        return self.proj_out(x)
