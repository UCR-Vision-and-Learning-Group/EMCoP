from __future__ import annotations

from typing import Sequence
import math
import numpy as np
import torch

HORIZON = 15


FRAME_PERIOD_SECONDS = 0.2


MAX_OBSTACLES = 64


INPUT_CHANNELS = 13


def yaw_from_matrix(matrix: np.ndarray) -> float:
    return float(math.atan2(float(matrix[1, 0]), float(matrix[0, 0])))


def yaw_from_quaternion_wxyz(quaternion: Sequence[float]) -> float:
    w, x, y, z = (float(value) for value in quaternion)
    return math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def global_to_local(points: np.ndarray, pose: np.ndarray) -> np.ndarray:
    points = np.asarray(points, dtype=np.float32)
    rotation = np.asarray(pose[:2, :2], dtype=np.float32)
    translation = np.asarray(pose[:2, 3], dtype=np.float32)
    return (points[..., :2] - translation) @ rotation


def route_command(relative_endpoint: np.ndarray) -> int:
    x, y = (float(value) for value in relative_endpoint[:2])
    angle = math.atan2(y, max(abs(x), 1e-06))
    threshold = math.radians(15.0)
    if angle > threshold:
        return 0
    if angle < -threshold:
        return 2
    return 1


def collision_scores(
    trajectory: torch.Tensor,
    obstacles: torch.Tensor,
    obstacle_valid: torch.Tensor,
    *,
    ego_half_width: float = 1.0,
    ego_half_length: float = 2.3,
    temperature: float = 0.25,
) -> torch.Tensor:
    if trajectory.ndim != 3 or trajectory.shape[-1] != 2:
        raise ValueError("trajectory must have shape [batch, horizon, 2]")
    if obstacles.ndim != 4 or obstacles.shape[-1] != 5:
        raise ValueError("obstacles must have shape [batch, horizon, object, 5]")
    point = trajectory.unsqueeze(2)
    delta = point - obstacles[..., :2]
    yaw = obstacles[..., 4]
    cosine = torch.cos(yaw)
    sine = torch.sin(yaw)
    local_x = cosine * delta[..., 0] + sine * delta[..., 1]
    local_y = -sine * delta[..., 0] + cosine * delta[..., 1]
    margin_x = obstacles[..., 3] * 0.5 + ego_half_length - local_x.abs()
    margin_y = obstacles[..., 2] * 0.5 + ego_half_width - local_y.abs()
    signed_margin = torch.minimum(margin_x, margin_y)
    probabilities = torch.sigmoid(signed_margin / temperature)
    probabilities = torch.where(
        obstacle_valid, probabilities, torch.zeros_like(probabilities)
    )
    return probabilities.amax(dim=2)


def planning_metrics(
    trajectory: torch.Tensor,
    target: torch.Tensor,
    valid: torch.Tensor,
    obstacles: torch.Tensor,
    obstacle_valid: torch.Tensor,
) -> dict[str, float]:
    distance = torch.linalg.vector_norm(trajectory - target, dim=-1)
    valid_float = valid.to(distance.dtype)
    result: dict[str, float] = {
        "ade": float((distance * valid_float).sum() / valid_float.sum().clamp_min(1.0)),
        "collision_rate": float(
            ((collision_scores(trajectory, obstacles, obstacle_valid) >= 0.5) & valid)
            .any(dim=1)
            .float()
            .mean()
        ),
    }
    for seconds, step in ((1, 5), (2, 10), (3, 15)):
        mask = valid[:, step - 1]
        value = distance[:, step - 1][mask]
        result[f"l2_{seconds}s"] = (
            float(value.mean()) if value.numel() else float("nan")
        )
    return result
