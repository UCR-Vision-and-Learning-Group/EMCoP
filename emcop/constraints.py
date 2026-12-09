from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Mapping
import numpy as np
import torch


@dataclass
class ConstraintPrices:
    trajectory: float = 5.0
    collision: float = 5.0
    learning_rate: float = 0.1

    def update(
        self,
        *,
        trajectory_error: float,
        trajectory_limit: float,
        collision: float,
        collision_limit: float,
    ):
        self.trajectory = max(
            0.0,
            self.trajectory
            + self.learning_rate * (trajectory_error - trajectory_limit),
        )
        self.collision = max(
            0.0, self.collision + self.learning_rate * (collision - collision_limit)
        )

    def as_dict(self) -> dict[str, float]:
        return {"trajectory": self.trajectory, "collision": self.collision}


def load_target(path: Path, device: torch.device) -> dict[str, torch.Tensor]:
    with np.load(path, allow_pickle=False) as value:
        return {
            "command": torch.as_tensor(
                value["command"], device=device, dtype=torch.long
            ),
            "future_obstacle_valid": torch.as_tensor(
                value["future_obstacle_valid"], device=device, dtype=torch.bool
            ),
            "future_obstacles": torch.as_tensor(
                value["future_obstacles"], device=device, dtype=torch.float32
            ),
            "future_trajectory": torch.as_tensor(
                value["future_trajectory"], device=device, dtype=torch.float32
            ),
            "future_valid": torch.as_tensor(
                value["future_valid"], device=device, dtype=torch.bool
            ),
            "speed_mps": torch.as_tensor(
                value["speed_mps"], device=device, dtype=torch.float32
            ),
        }


def condition_limits(
    local: Mapping[str, float],
    all_on: Mapping[str, float],
    target: float,
    collision_margin: float,
):
    opportunity = max(local["ade"] - all_on["ade"], 0.0)
    trajectory_limit = all_on["ade"] + (1.0 - target) * opportunity
    if opportunity <= 1e-09:
        trajectory_limit = all_on["ade"] + 0.02
    return (trajectory_limit, all_on["collision_rate"] + collision_margin)


def selection_score(report, config):
    local, all_on, policy = (report[k] for k in ("local", "all_on", "policy"))
    opportunity = local["ade"] - all_on["ade"]
    if opportunity > 1e-9:
        retained = (local["ade"] - policy["ade"]) / opportunity
    else:
        retained = 1.0 if policy["ade"] <= all_on["ade"] + 0.02 else -1.0
    violation = max(0.0, config["planning_gain_retention_target"] - retained)
    violation += max(
        0.0,
        policy["collision_rate"]
        - all_on["collision_rate"]
        - config["collision_rate_margin"],
    )
    return 1_000_000.0 * violation + report["mean_fraction_of_all_on_volume"]
