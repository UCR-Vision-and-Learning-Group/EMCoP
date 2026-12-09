from __future__ import annotations

from dataclasses import dataclass
from emcop.metrics import HORIZON
from emcop.path_query import RobustMultiTaskPlanner
from emcop.path_query import RobustPlannerOutput
from emcop.planner_config import GRID_SIZE
from emcop.planner_config import MOTION_CHANNELS
import torch
import torch.nn as nn
import torch.nn.functional as F

MODEL_ARCHITECTURE = "univ2x_candidate_query_plus_cmp_v1"


@dataclass
class ThreeTaskOutput:
    trajectory: torch.Tensor
    base: RobustPlannerOutput
    motion_residual: torch.Tensor


class CMPResidualBranch(nn.Module):

    def __init__(self, *, horizon: int = HORIZON, residual_scale: float = 0.2) -> None:
        super().__init__()
        self.horizon = int(horizon)
        self.residual_scale = float(residual_scale)
        self.encoder = nn.Sequential(
            nn.Conv2d(MOTION_CHANNELS + 2, 64, 3, padding=1),
            nn.GroupNorm(8, 64),
            nn.SiLU(),
            nn.Conv2d(64, 128, 3, stride=2, padding=1),
            nn.GroupNorm(8, 128),
            nn.SiLU(),
            nn.Conv2d(128, 192, 3, stride=2, padding=1),
            nn.GroupNorm(8, 192),
            nn.SiLU(),
        )
        self.position = nn.Parameter(torch.randn(1, 64, 192) * 0.01)
        self.query = nn.Sequential(
            nn.Linear(horizon * 2 + 6, 192), nn.LayerNorm(192), nn.SiLU()
        )
        layer = nn.TransformerDecoderLayer(
            d_model=192,
            nhead=6,
            dim_feedforward=384,
            dropout=0.1,
            activation="gelu",
            batch_first=True,
        )
        self.attention = nn.TransformerDecoder(layer, num_layers=2)
        self.head = nn.Sequential(
            nn.Linear(192, 256),
            nn.LayerNorm(256),
            nn.SiLU(),
            nn.Linear(256, horizon * 2),
        )
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)

    @staticmethod
    def metadata(
        speed_mps: torch.Tensor, command: torch.Tensor, base_task_mask: torch.Tensor
    ) -> torch.Tensor:
        command_one_hot = F.one_hot(command.long(), 3).to(speed_mps.dtype)
        return torch.cat(
            (
                speed_mps.reshape(-1, 1) / 20.0,
                command_one_hot,
                base_task_mask.to(speed_mps.dtype),
            ),
            dim=1,
        )

    def forward(
        self,
        motion_features: torch.Tensor,
        base_trajectory: torch.Tensor,
        speed_mps: torch.Tensor,
        command: torch.Tensor,
        base_task_mask: torch.Tensor,
    ) -> torch.Tensor:
        if motion_features.shape[1:] != (MOTION_CHANNELS, GRID_SIZE, GRID_SIZE):
            raise ValueError("CMP planner motion feature shape changed")
        if base_task_mask.shape != (len(motion_features), 2):
            raise ValueError("CMP planner base-task mask shape changed")
        batch, _channels, height, width = motion_features.shape
        y = torch.linspace(-1.0, 1.0, height, device=motion_features.device)
        x = torch.linspace(-1.0, 1.0, width, device=motion_features.device)
        yy, xx = torch.meshgrid(y, x, indexing="ij")
        coordinates = (
            torch.stack((xx, yy)).to(motion_features.dtype).expand(batch, -1, -1, -1)
        )
        tokens = self.encoder(torch.cat((motion_features, coordinates), dim=1))
        tokens = tokens.flatten(2).transpose(1, 2) + self.position
        query = self.query(
            torch.cat(
                (
                    base_trajectory.flatten(1),
                    self.metadata(speed_mps, command, base_task_mask),
                ),
                dim=1,
            )
        ).unsqueeze(1)
        context = self.attention(query, tokens).squeeze(1)
        steps = self.residual_scale * torch.tanh(
            self.head(context).view(-1, self.horizon, 2)
        )
        return steps.cumsum(dim=1)


class ThreeTaskCMPPlanner(nn.Module):

    def __init__(self, *, horizon: int = HORIZON, residual_scale: float = 0.2) -> None:
        super().__init__()
        self.base = RobustMultiTaskPlanner("univ2x_candidate_query", horizon=horizon)
        self.motion = CMPResidualBranch(horizon=horizon, residual_scale=residual_scale)

    def freeze_base(self) -> None:
        for parameter in self.base.parameters():
            parameter.requires_grad_(False)
        self.base.eval()

    def train(self, mode: bool = True):
        super().train(mode)
        self.base.eval()
        return self

    def forward_base_detailed(
        self, features: torch.Tensor, speed_mps: torch.Tensor, command: torch.Tensor
    ) -> RobustPlannerOutput:
        return self.base.forward_detailed(features, speed_mps, command)

    def forward_from_base(
        self,
        base: RobustPlannerOutput,
        motion_features: torch.Tensor,
        speed_mps: torch.Tensor,
        command: torch.Tensor,
        base_task_mask: torch.Tensor,
        motion_enabled: torch.Tensor,
    ) -> ThreeTaskOutput:
        if not motion_enabled.any():
            return ThreeTaskOutput(
                trajectory=base.trajectory,
                base=base,
                motion_residual=torch.zeros_like(base.trajectory),
            )
        residual = self.motion(
            motion_features, base.trajectory, speed_mps, command, base_task_mask
        )
        signal = motion_features.abs().amax(dim=(1, 2, 3)) > 0
        gate = (motion_enabled.bool() & signal).to(residual.dtype).reshape(-1, 1, 1)
        residual = residual * gate
        return ThreeTaskOutput(base.trajectory + residual, base, residual)


def load_three_task_planner(path, device: torch.device) -> ThreeTaskCMPPlanner:
    saved = torch.load(path, map_location="cpu", weights_only=True)
    contract = saved["contract"]
    if contract.get("architecture") != MODEL_ARCHITECTURE:
        raise RuntimeError("CMP planner checkpoint architecture changed")
    model = ThreeTaskCMPPlanner(residual_scale=float(contract["residual_scale"]))
    model.load_state_dict(saved["model"], strict=True)
    model.freeze_base()
    return model.to(device).eval()
