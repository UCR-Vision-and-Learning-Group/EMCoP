from __future__ import annotations

from dataclasses import dataclass
from emcop.delivery import CausalFeatureRuntime
from emcop.dense_decoder import decode_dense_features
from emcop.dimensions import DENSE_CANDIDATE_DIM
from emcop.dimensions import GROUP_COUNT
from emcop.dimensions import OBSERVATION_DIM
from emcop.layouts import FeatureLayout
from emcop.metrics import global_to_local
from emcop.motion_model_io import pose_matrix
from emcop.tracking import AB3ReceiverTracker
from typing import Any
from typing import Mapping
import math
import numpy as np
import torch
import torch.nn.functional as F

STATIC_NAMES = (
    "group_uncertainty",
    "object_confidence",
    "object_proximity",
    "object_speed",
    "object_approach",
    "object_footprint",
    "observability_support",
    "occlusion_risk",
    "first_order_semantic_influence",
    "first_order_geometry_influence",
)


@dataclass(frozen=True)
class RichPolicyInputs:
    observation: torch.Tensor
    candidates: torch.Tensor
    keys: list[tuple[int, str, int]]


def causal_agent_geometry(
    poses: np.ndarray, frame: int, active: int, *, device: torch.device
) -> torch.Tensor:
    result = torch.zeros((5, 5), dtype=torch.float32, device=device)
    ego = pose_matrix(poses[frame, 0])
    relative = global_to_local(poses[frame, :active, :2], ego)
    yaw = poses[frame, :active, 2] - poses[frame, 0, 2]
    distance = np.linalg.norm(relative, axis=1)
    result[:active] = torch.from_numpy(
        np.stack(
            (
                np.clip(relative[:, 0] / 80.0, -1.0, 1.0),
                np.clip(relative[:, 1] / 80.0, -1.0, 1.0),
                np.clip(distance / 80.0, 0.0, 1.0),
                np.sin(yaw),
                np.cos(yaw),
            ),
            axis=1,
        ).astype(np.float32)
    ).to(device)
    return result


def _unit_range(value: torch.Tensor, *, dim: int = -1) -> torch.Tensor:
    low = value.amin(dim=dim, keepdim=True)
    high = value.amax(dim=dim, keepdim=True)
    return (value - low) / (high - low).clamp_min(1e-06)


def _standardize(value: torch.Tensor) -> torch.Tensor:
    if value.numel() < 2:
        return torch.zeros_like(value)
    return (value - value.mean()) / value.std(unbiased=False).clamp_min(1e-06)


def _resize(value: torch.Tensor, shape: tuple[int, int]) -> torch.Tensor:
    if tuple(value.shape[-2:]) == shape:
        return value
    return F.interpolate(
        value[:, None], size=shape, mode="bilinear", align_corners=False
    )[:, 0]


def _grid_indices(points: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    points = np.asarray(points, np.float32)
    x = np.floor((points[:, 0] + 40.0) * (32.0 / 80.0)).astype(np.int64)
    y = np.floor((points[:, 1] + 40.0) * (32.0 / 80.0)).astype(np.int64)
    valid = (x >= 0) & (x < 32) & (y >= 0) & (y < 32)
    return (x, y, valid)


def _raster_values(points: np.ndarray, values: np.ndarray) -> np.ndarray:
    total = np.zeros((32, 32), np.float32)
    count = np.zeros_like(total)
    x, y, valid = _grid_indices(points)
    for px, py, value in zip(x[valid], y[valid], np.asarray(values)[valid]):
        total[py, px] += float(value)
        count[py, px] += 1.0
    present = count > 0
    total[present] /= count[present]
    return total


def _raster_boxes(points: np.ndarray, sizes: np.ndarray) -> np.ndarray:
    result = np.zeros((32, 32), np.float32)
    x, y, valid = _grid_indices(points)
    for px, py, size in zip(x[valid], y[valid], np.asarray(sizes)[valid]):
        radius_x = max(0, int(math.ceil(float(size[0]) / 5.0)))
        radius_y = max(0, int(math.ceil(float(size[1]) / 5.0)))
        result[
            max(0, py - radius_y) : min(32, py + radius_y + 1),
            max(0, px - radius_x) : min(32, px + radius_x + 1),
        ] = 1.0
    return result


def task_maps(
    output: Any, task: str, active: int, shape: tuple[int, int]
) -> tuple[torch.Tensor, torch.Tensor]:
    if task == "detection":
        probabilities = output["cls"][:active].softmax(dim=-1)
        locations = output["loc"][:active]
        height, width, anchors = locations.shape[1:4]
        if probabilities.shape[1] != height * width * anchors:
            raise ValueError("detection logits do not map to the BEV grid")
        classes = probabilities.shape[-1]
        entropy = -(probabilities * probabilities.clamp_min(1e-09).log()).sum(dim=-1)
        entropy = entropy.reshape(active, height, width, anchors).mean(dim=-1)
        uncertainty = entropy / max(float(np.log(classes)), 1e-06)
        if classes > 1:
            confidence = probabilities[..., 1:].amax(dim=-1)
        else:
            confidence = probabilities[..., 0]
        confidence = confidence.reshape(active, height, width, anchors).amax(dim=-1)
    elif task == "segmentation":
        probabilities = output[:active].softmax(dim=1)
        classes = probabilities.shape[1]
        uncertainty = -(probabilities * probabilities.clamp_min(1e-09).log()).sum(dim=1)
        uncertainty = uncertainty / max(float(np.log(classes)), 1e-06)
        confidence = (
            probabilities[:, 1:].amax(dim=1) if classes > 1 else probabilities[:, 0]
        )
    else:
        raise ValueError(f"unsupported dense task: {task}")
    return (_resize(uncertainty, shape), _resize(confidence, shape))


def _track_maps(
    trackers: list[AB3ReceiverTracker],
    poses: np.ndarray,
    frame: int,
    active: int,
    *,
    device: torch.device,
) -> dict[str, torch.Tensor]:
    result = {
        name: torch.zeros((active, 32, 32), dtype=torch.float32, device=device)
        for name in ("confidence", "proximity", "speed", "approach", "footprint")
    }
    for sender in range(active):
        tracker = trackers[sender]
        states = list(tracker.current.values())
        if not states:
            continue
        current_global = np.stack([state.center for state in states]).astype(np.float32)
        sizes = np.stack([state.size for state in states]).astype(np.float32)
        local = global_to_local(current_global, pose_matrix(poses[frame, sender]))
        confidence = np.asarray([state.confidence for state in states], np.float32)
        distance = np.linalg.norm(local, axis=1)
        proximity = 1.0 - np.clip(distance / 60.0, 0.0, 1.0)
        speed = np.zeros(len(states), np.float32)
        approach = np.zeros(len(states), np.float32)
        rotation = pose_matrix(poses[frame, sender])[:2, :2]
        for index, state in enumerate(states):
            previous = tracker.history.get(state.track_id, {}).get(frame - 1)
            if previous is None:
                continue
            velocity_global = (state.center - previous.center) / 0.2
            velocity_local = velocity_global @ rotation
            speed[index] = np.clip(np.linalg.norm(velocity_local) / 20.0, 0.0, 1.0)
            norm = max(float(distance[index]), 1e-06)
            toward_sender = -float(np.dot(velocity_local, local[index])) / norm
            approach[index] = np.clip(toward_sender / 20.0, 0.0, 1.0)
        values = {
            "confidence": _raster_values(local, confidence),
            "proximity": _raster_values(local, proximity),
            "speed": _raster_values(local, speed),
            "approach": _raster_values(local, approach),
            "footprint": _raster_boxes(local, sizes),
        }
        for name, value in values.items():
            result[name][sender] = torch.from_numpy(np.asarray(value, np.float32)).to(
                device
            )
    return result


def _project_map(
    feature: torch.Tensor, layout: FeatureLayout, value: torch.Tensor
) -> torch.Tensor:
    if feature.ndim != 4 or value.ndim != 3 or len(feature) != len(value):
        raise ValueError("group projection tensor shapes changed")
    value = _resize(value, tuple(feature.shape[-2:]))
    rows = []
    for group in range(layout.group_count):
        bounds = layout.bounds(group)
        activation = (
            feature[
                :,
                bounds.channel_start : bounds.channel_stop,
                bounds.row_start : bounds.row_stop,
                bounds.col_start : bounds.col_stop,
            ]
            .abs()
            .mean(dim=1)
        )
        weights = activation / activation.flatten(1).sum(dim=1)[
            :, None, None
        ].clamp_min(1e-06)
        rows.append((weights * value).flatten(1).sum(dim=1))
    return torch.stack(rows, dim=1)


def first_order_decoder_influence(
    study: Any,
    prepared: tuple[Any, ...],
    task: str,
    layout: FeatureLayout,
    local_output: Any,
    *,
    active: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    del local_output
    with torch.inference_mode(False), torch.enable_grad():
        feature = prepared[-1].local_features[0].detach().clone().requires_grad_(True)
        output = decode_dense_features(study, prepared, feature, task)
        if task == "detection":
            probability = output["cls"][:active].softmax(dim=-1)
            semantic_objective = probability[..., 1:].amax(dim=-1).mean()
            geometry_objective = output["loc"][:active].square().mean()
        else:
            probability = output[:active].softmax(dim=1)
            semantic_objective = probability[:, 1:].amax(dim=1).mean()
            dx = probability[:, :, :, 1:] - probability[:, :, :, :-1]
            dy = probability[:, :, 1:, :] - probability[:, :, :-1, :]
            geometry_objective = dx.abs().mean() + dy.abs().mean()
        semantic_gradient = torch.autograd.grad(
            semantic_objective, feature, retain_graph=True
        )[0]
        geometry_gradient = torch.autograd.grad(geometry_objective, feature)[0]

    def aggregate(gradient: torch.Tensor) -> torch.Tensor:
        values = []
        influence = (feature.detach() * gradient.detach()).abs()
        for group in range(layout.group_count):
            bounds = layout.bounds(group)
            values.append(
                influence[
                    :active,
                    bounds.channel_start : bounds.channel_stop,
                    bounds.row_start : bounds.row_stop,
                    bounds.col_start : bounds.col_stop,
                ].mean(dim=(1, 2, 3))
            )
        return _unit_range(torch.stack(values, dim=1))

    return (aggregate(semantic_gradient), aggregate(geometry_gradient))


def static_dense_descriptors(
    studies: Mapping[str, Any],
    prepared: Mapping[str, tuple[Any, ...]],
    outputs: Mapping[str, Any],
    layouts: Mapping[str, FeatureLayout],
    trackers: list[AB3ReceiverTracker],
    poses: np.ndarray,
    frame: int,
    active: int,
) -> torch.Tensor:
    device = prepared["detection"][-1].local_features.device
    track_maps = _track_maps(trackers, poses, frame, active, device=device)
    result = torch.zeros(
        (2, 5, GROUP_COUNT, len(STATIC_NAMES)), dtype=torch.float32, device=device
    )
    for task_index, task in enumerate(("detection", "segmentation")):
        feature = prepared[task][-1].local_features[0, :active].detach()
        uncertainty, _task_confidence = task_maps(
            outputs[task], task, active, tuple(feature.shape[-2:])
        )
        support = feature.abs().mean(dim=1)
        support = support / support.flatten(1).amax(dim=1)[:, None, None].clamp_min(
            1e-06
        )
        occlusion = (1.0 - support).clamp(0.0, 1.0) * uncertainty
        maps = (
            uncertainty,
            track_maps["confidence"],
            track_maps["proximity"],
            track_maps["speed"],
            track_maps["approach"],
            track_maps["footprint"],
            support,
            occlusion,
        )
        projected = [_project_map(feature, layouts[task], value) for value in maps]
        semantic, geometry = first_order_decoder_influence(
            studies[task],
            prepared[task],
            task,
            layouts[task],
            outputs[task],
            active=active,
        )
        values = torch.stack((*projected, semantic, geometry), dim=-1)
        result[task_index, :active] = values
    return result


def receiver_cache_descriptors(
    runtime: CausalFeatureRuntime,
    layouts: Mapping[str, FeatureLayout],
    *,
    frame: int,
    active: int,
    device: torch.device,
) -> dict[str, torch.Tensor]:
    result = {}
    for task, layout in layouts.items():
        valid_count = torch.zeros((active, GROUP_COUNT), device=device)
        age_sum = torch.zeros_like(valid_count)
        age_max = torch.zeros_like(valid_count)
        receiver_count = max(active - 1, 1)
        for receiver in range(active):
            _values, valid, ages = runtime.reconstruct(
                receiver=receiver,
                task=task,
                now_frame=frame,
                device=device,
                dtype=torch.float32,
            )
            valid = valid[:active]
            ages = ages[:active].to(torch.float32)
            valid[receiver] = False
            valid_float = valid.to(torch.float32)
            valid_count += valid_float
            age_sum += ages.clamp_max(runtime.max_age_frames + 1) * valid_float
            age_max = torch.maximum(age_max, ages * valid_float)
        fraction = valid_count / receiver_count
        mean_age = age_sum / valid_count.clamp_min(1.0)
        missing_age = torch.full_like(mean_age, runtime.max_age_frames + 1)
        mean_age = torch.where(valid_count > 0, mean_age, missing_age)
        result[task] = torch.stack(
            (
                fraction,
                mean_age / max(runtime.max_age_frames + 1, 1),
                age_max / max(runtime.max_age_frames + 1, 1),
            ),
            dim=-1,
        )
    return result


def build_rich_policy_inputs(
    layouts: Mapping[str, FeatureLayout],
    features: Mapping[str, torch.Tensor],
    previous_features: Mapping[str, torch.Tensor | None],
    static: torch.Tensor,
    cache: Mapping[str, torch.Tensor],
    last_sent_age: Mapping[str, torch.Tensor],
    agent_geometry: torch.Tensor,
    global_uncertainties: Mapping[str, torch.Tensor],
    shadow_prices: Mapping[str, float],
    *,
    active_agents: int,
    frame_fraction: float,
    previous_volume_fraction: float,
    target_retention: float,
    ego_speed_mps: float,
    command: int,
    pending_fraction: float,
) -> RichPolicyInputs:
    device = next(iter(features.values())).device
    candidates: list[torch.Tensor] = []
    keys: list[tuple[int, str, int]] = []
    for task_index, task in enumerate(("detection", "segmentation")):
        layout = layouts[task]
        current = features[task][0, :active_agents]
        energy = _standardize(layout.score_groups(current))
        previous = previous_features.get(task)
        temporal = (
            torch.zeros_like(energy)
            if previous is None
            else _standardize(
                layout.score_groups(current, previous=previous[0, :active_agents])
            )
        )
        for sender in range(active_agents):
            for group in range(layout.group_count):
                bounds = layout.bounds(group)
                cost = (
                    layout.serialized_bytes((group,)) / layout.all_on_serialized_bytes
                )
                channel_center = 0.5 * (bounds.channel_start + bounds.channel_stop)
                channel_center = 2.0 * channel_center / layout.shape[0] - 1.0
                row = 0.5 * (bounds.row_start + bounds.row_stop) / layout.shape[1]
                column = 0.5 * (bounds.col_start + bounds.col_stop) / layout.shape[2]
                values = torch.cat(
                    (
                        torch.tensor(
                            [
                                float(energy[sender, group]),
                                float(temporal[sender, group]),
                                float(global_uncertainties[task][sender]),
                                float(cost),
                                sender / max(active_agents - 1, 1),
                                row,
                                column,
                                float(task_index == 0),
                                float(task_index == 1),
                                float(shadow_prices[task] / 10.0),
                                float(previous_volume_fraction),
                            ],
                            dtype=torch.float32,
                            device=device,
                        ),
                        static[task_index, sender, group],
                        cache[task][sender, group],
                        last_sent_age[task][sender, group : group + 1],
                        agent_geometry[sender],
                        torch.tensor(
                            [channel_center], dtype=torch.float32, device=device
                        ),
                    )
                )
                if values.numel() != DENSE_CANDIDATE_DIM:
                    raise RuntimeError(f"candidate dimension changed: {values.numel()}")
                candidates.append(values)
                keys.append((sender, task, group))
    peer_static = static[:, 1:active_agents]
    peer_cache = torch.cat([cache[task][1:active_agents] for task in layouts], dim=0)
    observation = torch.tensor(
        [
            active_agents / 5.0,
            frame_fraction,
            previous_volume_fraction,
            target_retention,
            shadow_prices["detection"] / 10.0,
            shadow_prices["segmentation"] / 10.0,
            float(global_uncertainties["detection"].mean()),
            float(global_uncertainties["detection"].amax()),
            float(global_uncertainties["segmentation"].mean()),
            float(global_uncertainties["segmentation"].amax()),
            float(peer_static[..., 1].mean()),
            float(peer_static[..., 1].amax()),
            float(peer_static[..., 3].amax()),
            float(peer_static[..., 4].amax()),
            float(peer_static[..., 6].mean()),
            float(peer_static[..., 7].mean()),
            float(peer_static[..., 8].amax()),
            float(peer_static[..., 9].amax()),
            float(peer_cache[..., 0].mean()),
            float(peer_cache[..., 1].mean()),
            float(np.clip(ego_speed_mps / 20.0, 0.0, 2.0)),
            float(command == 0),
            float(command == 1),
            float(command == 2),
            float(np.clip(pending_fraction, 0.0, 1.0)),
            1.0,
        ],
        dtype=torch.float32,
        device=device,
    )
    if observation.numel() != OBSERVATION_DIM:
        raise RuntimeError("observation dimension changed")
    return RichPolicyInputs(observation, torch.stack(candidates), keys)
