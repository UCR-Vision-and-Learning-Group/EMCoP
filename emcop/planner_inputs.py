from __future__ import annotations

from emcop.delivery import CausalFeatureRuntime
from emcop.metrics import INPUT_CHANNELS
from typing import Any
from typing import Mapping
import math
import torch
import torch.nn.functional as F


def compact_segmentation(output: torch.Tensor) -> torch.Tensor:
    if output.ndim != 4 or output.shape[0] < 1 or output.shape[1] != 8:
        raise ValueError(f"unexpected segmentation output shape: {tuple(output.shape)}")
    probabilities = output[0:1].softmax(dim=1)
    return F.adaptive_avg_pool2d(probabilities, (32, 32))[0]


def compact_detection(output: Mapping[str, torch.Tensor]) -> torch.Tensor:
    logits = output["cls"]
    if logits.shape[0] < 1 or logits.shape[-1] != 2:
        raise ValueError(f"unexpected detection output shape: {tuple(logits.shape)}")
    scores = logits[0].reshape(-1, 2).softmax(dim=-1)[:, 1]
    cells = 256 * 256
    if scores.numel() % cells:
        raise ValueError(f"detection anchors do not map to 256x256: {scores.numel()}")
    anchors = scores.numel() // cells
    scores = scores.reshape(256, 256, anchors).amax(dim=-1)
    return F.adaptive_max_pool2d(scores[None, None], (32, 32))[0]


def runtime_maps(
    runtime: CausalFeatureRuntime | None,
    *,
    task: str,
    frame: int,
    active: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    valid_map = torch.zeros((32, 32), dtype=torch.float32, device=device)
    age_map = torch.ones((32, 32), dtype=torch.float32, device=device)
    if runtime is None or active <= 1:
        return (valid_map, age_map)
    _, valid, ages = runtime.reconstruct(
        receiver=0, task=task, now_frame=frame, device=device, dtype=torch.float32
    )
    peers = torch.arange(active, device=device) != 0
    valid = valid[:active][peers]
    ages = ages[:active][peers]
    side = int(math.isqrt(valid.shape[-1]))
    if side * side != valid.shape[-1] or 32 % side:
        raise ValueError("spatial runtime groups do not tile the compact map")
    valid_fraction = valid.float().mean(dim=0)
    masked_ages = torch.where(
        valid, ages, torch.full_like(ages, runtime.max_age_frames + 1)
    )
    mean_age = masked_ages.float().mean(dim=0) / float(runtime.max_age_frames + 1)
    tile = 32 // side
    return (
        valid_fraction.reshape(side, side)
        .repeat_interleave(tile, 0)
        .repeat_interleave(tile, 1),
        mean_age.reshape(side, side)
        .repeat_interleave(tile, 0)
        .repeat_interleave(tile, 1),
    )


def compact_features(
    outputs: Mapping[str, Any],
    runtime: CausalFeatureRuntime | None,
    *,
    frame: int,
    active: int,
    device: torch.device,
) -> torch.Tensor:
    detection = compact_detection(outputs["detection"])
    segmentation = compact_segmentation(outputs["segmentation"])
    det_valid, det_age = runtime_maps(
        runtime, task="detection", frame=frame, active=active, device=device
    )
    seg_valid, seg_age = runtime_maps(
        runtime, task="segmentation", frame=frame, active=active, device=device
    )
    result = torch.cat(
        (
            detection,
            segmentation,
            det_valid[None],
            det_age[None],
            seg_valid[None],
            seg_age[None],
        ),
        dim=0,
    )
    if result.shape != (INPUT_CHANNELS, 32, 32):
        raise RuntimeError(
            f"compact planner feature shape changed: {tuple(result.shape)}"
        )
    return result
