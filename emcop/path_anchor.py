from __future__ import annotations

from emcop.metrics import HORIZON
from emcop.metrics import INPUT_CHANNELS
import torch
import torch.nn as nn


class TaskOutputPlanner(nn.Module):

    def __init__(
        self, *, channels: int = INPUT_CHANNELS, horizon: int = HORIZON
    ) -> None:
        super().__init__()
        self.horizon = int(horizon)
        self.encoder = nn.Sequential(
            nn.Conv2d(channels, 32, 3, padding=1),
            nn.GroupNorm(8, 32),
            nn.SiLU(),
            nn.Conv2d(32, 64, 3, stride=2, padding=1),
            nn.GroupNorm(8, 64),
            nn.SiLU(),
            nn.Conv2d(64, 128, 3, stride=2, padding=1),
            nn.GroupNorm(8, 128),
            nn.SiLU(),
            nn.AdaptiveAvgPool2d(1),
        )
        self.head = nn.Sequential(
            nn.Linear(128 + 1 + 3, 256),
            nn.SiLU(),
            nn.Dropout(0.1),
            nn.Linear(256, horizon * 2),
        )

    def forward(
        self, features: torch.Tensor, speed_mps: torch.Tensor, command: torch.Tensor
    ) -> torch.Tensor:
        encoded = self.encoder(features).flatten(1)
        command_one_hot = torch.nn.functional.one_hot(command.long(), 3).to(
            encoded.dtype
        )
        metadata = torch.cat((speed_mps.reshape(-1, 1) / 20.0, command_one_hot), dim=1)
        residual_steps = self.head(torch.cat((encoded, metadata), dim=1)).view(
            -1, self.horizon, 2
        )
        residual = 0.5 * torch.tanh(residual_steps).cumsum(dim=1)
        time = torch.arange(
            1, self.horizon + 1, device=features.device, dtype=features.dtype
        )
        baseline = torch.zeros_like(residual)
        baseline[..., 0] = speed_mps.reshape(-1, 1) * 0.2 * time.reshape(1, -1)
        return baseline + residual
