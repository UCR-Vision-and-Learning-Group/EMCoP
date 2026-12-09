from __future__ import annotations

from emcop.motion_config import CHECKPOINT_SCHEMA as CMP_CHECKPOINT_SCHEMA
from emcop.motion_predictor import CMPMotionPredictor
from pathlib import Path
import math
import numpy as np
import torch


def pose_matrix(pose: np.ndarray) -> np.ndarray:
    x, y, yaw = (float(value) for value in pose)
    cosine, sine = (math.cos(yaw), math.sin(yaw))
    result = np.eye(4, dtype=np.float32)
    result[:2, :2] = ((cosine, -sine), (sine, cosine))
    result[:2, 3] = (x, y)
    return result


def load_cmp_model(
    checkpoint: Path, config: dict, device: torch.device
) -> CMPMotionPredictor:
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if (
        saved.get("schema") != CMP_CHECKPOINT_SCHEMA
        or saved.get("phase") != "aggregation"
    ):
        raise RuntimeError("selected CMP checkpoint contract changed")
    model = CMPMotionPredictor(
        hidden_dim=int(config["hidden_dim"]),
        history_layers=int(config["history_layers"]),
        aggregation_layers=int(config["aggregation_layers"]),
        attention_heads=int(config["attention_heads"]),
        motion_modes=int(config["motion_modes"]),
        dropout=float(config["dropout"]),
    )
    model.load_state_dict(saved["model"], strict=True)
    return model.to(device).eval()
