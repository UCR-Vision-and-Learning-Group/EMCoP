from __future__ import annotations

from dataclasses import dataclass
from emcop.bev_grid import GRID_EXTENT_METERS
from emcop.messages import motion_message_bytes
from emcop.metrics import global_to_local
from emcop.raster import raster_boxes
from emcop.raster import raster_values
import math
import numpy as np
import torch


@dataclass
class MotionPreparedFrame:
    frame: int
    object_indices: np.ndarray
    object_ids: np.ndarray
    history: torch.Tensor
    metadata: torch.Tensor
    full_mask: torch.Tensor
    tile_ids: torch.Tensor
    current_global: np.ndarray
    sizes: np.ndarray
    headings: np.ndarray
    ego_pose: np.ndarray
    candidates: torch.Tensor
    sender_ids: torch.Tensor
    group_ids: torch.Tensor
    local_feature: torch.Tensor
    delayed_all_on_feature: torch.Tensor
    all_on_bytes: int


@dataclass
class MotionPolicyResult:
    feature: torch.Tensor
    enabled: bool
    selected_bytes: int
    selected_records: int
    stale_records: int


@dataclass
class _StalePrediction:
    sent_frame: int
    future_global: np.ndarray
    size: np.ndarray
    confidence: float


def spatial_group(points: np.ndarray) -> np.ndarray:
    value = np.asarray(points, np.float32)
    if value.ndim != 2 or value.shape[1] != 2:
        raise ValueError("motion positions must have shape [N,2]")
    width = 2.0 * GRID_EXTENT_METERS / 4.0
    column = np.floor((value[:, 0] + GRID_EXTENT_METERS) / width).astype(np.int64)
    row = np.floor((value[:, 1] + GRID_EXTENT_METERS) / width).astype(np.int64)
    column = np.clip(column, 0, 3)
    row = np.clip(row, 0, 3)
    return row * 4 + column


def selected_motion_bytes(
    full_mask: torch.Tensor, tile_ids: torch.Tensor, selections: torch.Tensor
) -> tuple[int, int]:
    records = 0
    total = 0
    for sender in range(1, min(full_mask.shape[1], selections.shape[0])):
        chosen = selections[sender, tile_ids]
        count = int((full_mask[:, sender] & chosen).sum())
        records += count
        total += motion_message_bytes(count)
    return (total, records)


def _trajectory_to_global(
    trajectory: np.ndarray, current_global: np.ndarray, heading: float
) -> np.ndarray:
    cosine, sine = (math.cos(heading), math.sin(heading))
    rotation = np.asarray(((cosine, -sine), (sine, cosine)), np.float32)
    return np.asarray(trajectory, np.float32) @ rotation.T + current_global


def _rasterize(
    records: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray, float]],
    ego_pose: np.ndarray,
) -> np.ndarray:
    feature = np.zeros((8, 32, 32), np.float32)
    usable = [value for value in records.values() if len(value[1]) >= 15]
    if not usable:
        return feature
    current_global = np.stack([value[0] for value in usable])
    future_global = np.stack([value[1][:15] for value in usable])
    sizes = np.stack([value[2] for value in usable])
    confidence = np.asarray([value[3] for value in usable], np.float32)
    current_local = global_to_local(current_global, ego_pose)
    future_local = np.stack(
        [global_to_local(value, ego_pose) for value in future_global]
    )
    for channel, step in enumerate((4, 9, 14)):
        feature[channel] = raster_boxes(future_local[:, step], sizes)
    for pair, step in enumerate((4, 14)):
        displacement = future_local[:, step] - current_local
        feature[3 + pair * 2], _ = raster_values(
            current_local, displacement[:, 0] / 40.0
        )
        feature[4 + pair * 2], _ = raster_values(
            current_local, displacement[:, 1] / 40.0
        )
    feature[7], _ = raster_values(current_local, confidence)
    return feature
