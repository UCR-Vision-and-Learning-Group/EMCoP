from __future__ import annotations

from dataclasses import dataclass
from emcop.metrics import HORIZON
from emcop.path_anchor import TaskOutputPlanner
import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class RobustPlannerOutput:
    trajectory: torch.Tensor
    anchor_trajectory: torch.Tensor
    residual: torch.Tensor
    gate_weights: torch.Tensor
    candidate_trajectories: torch.Tensor | None = None
    candidate_logits: torch.Tensor | None = None


class BEVTokenEncoder(nn.Module):

    def __init__(
        self, channels: int, *, multiscale: bool = False, embed_dims: int = 256
    ) -> None:
        super().__init__()
        self.multiscale = bool(multiscale)
        self.stem = nn.Sequential(
            nn.Conv2d(channels + 2, 64, 3, padding=1),
            nn.GroupNorm(8, 64),
            nn.SiLU(),
            nn.Conv2d(64, 128, 3, stride=2, padding=1),
            nn.GroupNorm(8, 128),
            nn.SiLU(),
        )
        self.fine = nn.Sequential(
            nn.Conv2d(128, 128, 3, stride=2, padding=1),
            nn.GroupNorm(8, 128),
            nn.SiLU(),
            nn.Conv2d(128, embed_dims, 1),
        )
        self.coarse = nn.Conv2d(128, embed_dims, 1) if multiscale else None
        token_count = 64 + (16 if multiscale else 0)
        self.position = nn.Parameter(torch.randn(1, token_count, embed_dims) * 0.01)

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        batch, _channels, height, width = value.shape
        y = torch.linspace(-1.0, 1.0, height, device=value.device, dtype=value.dtype)
        x = torch.linspace(-1.0, 1.0, width, device=value.device, dtype=value.dtype)
        yy, xx = torch.meshgrid(y, x, indexing="ij")
        coordinates = torch.stack((xx, yy)).expand(batch, -1, -1, -1)
        stem = self.stem(torch.cat((value, coordinates), dim=1))
        fine = self.fine(stem).flatten(2).transpose(1, 2)
        if self.coarse is None:
            tokens = fine
        else:
            coarse = (
                F.adaptive_avg_pool2d(self.coarse(stem), 4).flatten(2).transpose(1, 2)
            )
            tokens = torch.cat((fine, coarse), dim=1)
        return tokens + self.position[:, : tokens.shape[1]]


class UniV2XQueryCore(nn.Module):

    def __init__(self, *, embed_dims: int = 256) -> None:
        super().__init__()
        self.navigation = nn.Embedding(3, embed_dims)
        self.speed = nn.Sequential(
            nn.Linear(1, embed_dims), nn.LayerNorm(embed_dims), nn.SiLU()
        )
        self.query = nn.Parameter(torch.randn(1, 1, embed_dims) * 0.01)
        layer = nn.TransformerDecoderLayer(
            d_model=embed_dims,
            nhead=8,
            dim_feedforward=embed_dims * 2,
            dropout=0.1,
            activation="relu",
            batch_first=True,
            norm_first=False,
        )
        self.attention = nn.TransformerDecoder(layer, num_layers=3)

    def forward(
        self, tokens: torch.Tensor, speed_mps: torch.Tensor, command: torch.Tensor
    ) -> torch.Tensor:
        query = (
            self.query.expand(len(tokens), -1, -1)
            + self.navigation(command.long()).unsqueeze(1)
            + self.speed(speed_mps.reshape(-1, 1) / 20.0).unsqueeze(1)
        )
        return self.attention(query, tokens).squeeze(1)


class IncrementalTrajectoryHead(nn.Module):

    def __init__(
        self, *, embed_dims: int, horizon: int, candidates: int = 1, scale: float = 0.15
    ) -> None:
        super().__init__()
        self.horizon = int(horizon)
        self.candidates = int(candidates)
        self.scale = float(scale)
        self.net = nn.Sequential(
            nn.Linear(embed_dims, embed_dims),
            nn.ReLU(),
            nn.Linear(embed_dims, candidates * horizon * 2),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        steps = self.scale * torch.tanh(
            self.net(value).view(-1, self.candidates, self.horizon, 2)
        )
        trajectories = steps.cumsum(dim=2)
        return trajectories[:, 0] if self.candidates == 1 else trajectories


class AdaptedUniV2XPlanner(nn.Module):

    def __init__(self, architecture: str, *, horizon: int) -> None:
        super().__init__()
        self.metadata = nn.Sequential(nn.Linear(4, 64), nn.LayerNorm(64), nn.SiLU())
        self.encoder = BEVTokenEncoder(13)
        self.core = UniV2XQueryCore()
        self.head = IncrementalTrajectoryHead(
            embed_dims=256, horizon=horizon, candidates=3, scale=0.15
        )
        self.candidate_selector = nn.Sequential(
            nn.Linear(256 + 64 + 3 * horizon * 2, 384),
            nn.LayerNorm(384),
            nn.SiLU(),
            nn.Dropout(0.1),
            nn.Linear(384, 3),
        )

    @staticmethod
    def raw_metadata(speed_mps: torch.Tensor, command: torch.Tensor) -> torch.Tensor:
        command_one_hot = F.one_hot(command.long(), 3).to(speed_mps.dtype)
        return torch.cat((speed_mps.reshape(-1, 1) / 20.0, command_one_hot), dim=1)

    def forward_detailed(
        self,
        features: torch.Tensor,
        speed_mps: torch.Tensor,
        command: torch.Tensor,
        anchor: torch.Tensor,
    ) -> RobustPlannerOutput:
        meta = self.metadata(self.raw_metadata(speed_mps, command))
        context = self.core(self.encoder(features), speed_mps, command)
        candidates = anchor[:, None] + self.head(context)
        logits = self.candidate_selector(
            torch.cat((context, meta, candidates.flatten(1)), dim=1)
        )
        trajectory = candidates[
            torch.arange(len(candidates), device=features.device), logits.argmax(1)
        ]
        return RobustPlannerOutput(
            trajectory,
            anchor,
            trajectory - anchor,
            torch.softmax(logits, dim=1),
            candidates,
            logits,
        )


class RobustMultiTaskPlanner(nn.Module):

    def __init__(self, architecture: str, *, horizon: int = HORIZON) -> None:
        super().__init__()
        self.anchor = TaskOutputPlanner(horizon=horizon)
        self.metadata = nn.Sequential(nn.Linear(4, 64), nn.LayerNorm(64), nn.SiLU())
        self.query_planner = AdaptedUniV2XPlanner(architecture, horizon=horizon)

    @staticmethod
    def raw_metadata(speed_mps: torch.Tensor, command: torch.Tensor) -> torch.Tensor:
        command_one_hot = F.one_hot(command.long(), 3).to(speed_mps.dtype)
        return torch.cat((speed_mps.reshape(-1, 1) / 20.0, command_one_hot), dim=1)

    def forward_detailed(
        self, features: torch.Tensor, speed_mps: torch.Tensor, command: torch.Tensor
    ) -> RobustPlannerOutput:
        anchor = self.anchor(features, speed_mps, command)
        return self.query_planner.forward_detailed(features, speed_mps, command, anchor)

    def forward(
        self, features: torch.Tensor, speed_mps: torch.Tensor, command: torch.Tensor
    ) -> torch.Tensor:
        return self.forward_detailed(features, speed_mps, command).trajectory
