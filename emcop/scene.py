from __future__ import annotations

from emcop.delivery import CausalFeatureRuntime
from emcop.layouts import FeatureLayout
from emcop.perception import DetectionStudy
from emcop.perception import SegmentationStudy
from types import SimpleNamespace
from typing import Any
from typing import Mapping
from typing import Sequence
import argparse
import math
import numpy as np
import torch
import torch.nn as nn

GROUP_COUNT = 16


class RecurrentMultiHeadCritic(nn.Module):

    def __init__(
        self, state_dim: int, task_names: Sequence[str], *, hidden_dim: int = 256
    ) -> None:
        super().__init__()
        self.task_names = tuple(task_names)
        if not self.task_names or len(set(self.task_names)) != len(self.task_names):
            raise ValueError("task names must be non-empty and unique")
        self.gru = nn.GRUCell(state_dim, hidden_dim)
        self.task_heads = nn.ModuleDict(
            {task: nn.Linear(hidden_dim, 1) for task in self.task_names}
        )
        self.volume_head = nn.Linear(hidden_dim, 1)

    def initial_state(self, device: torch.device | str) -> torch.Tensor:
        return torch.zeros(1, self.gru.hidden_size, device=device)

    def forward(
        self, state: torch.Tensor, hidden: torch.Tensor
    ) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
        next_hidden = self.gru(state.unsqueeze(0), hidden)
        values = {
            task: self.task_heads[task](next_hidden).reshape(())
            for task in self.task_names
        }
        values["communication_volume"] = self.volume_head(next_hidden).reshape(())
        return (values, next_hidden)


def task_uncertainty(output: Any, task: str, active: int) -> torch.Tensor:
    if task == "segmentation":
        probabilities = output[:active].softmax(dim=1)
        entropy = -(probabilities * probabilities.clamp_min(1e-09).log()).sum(dim=1)
        return entropy.flatten(1).mean(1) / math.log(output.shape[1])
    probabilities = output["cls"][:active].softmax(dim=-1)
    entropy = -(probabilities * probabilities.clamp_min(1e-09).log()).sum(dim=-1)
    return entropy.flatten(1).mean(1) / math.log(output["cls"].shape[-1])


def _receiver_payloads(
    runtime: CausalFeatureRuntime,
    task: str,
    *,
    frame: int,
    active: int,
    device: torch.device,
    dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor]:
    values = []
    enabled = []
    for receiver in range(active):
        receiver_values, valid, _ = runtime.reconstruct(
            receiver=receiver, task=task, now_frame=frame, device=device, dtype=dtype
        )
        values.append(receiver_values)
        enabled.append(valid.any(dim=-1))
    return (torch.stack(values).unsqueeze(0), torch.stack(enabled).unsqueeze(0))


def predict_segmentation_receiver_specific(
    model: nn.Module,
    encoding: Any,
    trans_matrices: torch.Tensor,
    num_agent_tensor: torch.Tensor,
    broadcast: torch.Tensor,
    enabled: torch.Tensor,
) -> torch.Tensor:
    local = encoding.local_features
    updated = local.clone()
    active = int(num_agent_tensor[0, 0].item())
    if broadcast.shape[:3] != (1, active, local.shape[1]):
        raise ValueError("segmentation receiver payload shape changed")
    warp_size = (1, *local.shape[-3:])
    for receiver in range(active):
        model.tg_agent = local[0, receiver]
        model.neighbor_feat_list = [model.tg_agent]
        for sender in range(active):
            if sender == receiver or not bool(enabled[0, receiver, sender]):
                continue
            matrix = local.new_zeros((1, active, *local.shape[-3:]))
            matrix[0, sender] = broadcast[0, receiver, sender]
            model.neighbor_feat_list.append(
                model.feature_transformation(
                    0, sender, receiver, matrix, warp_size, trans_matrices
                )
            )
        updated[0, receiver] = model.fusion()
    fused = model.agents_to_batch(updated)
    x5 = model.down4(fused)
    x6 = model.up1(x5, fused)
    x7 = model.up2(x6, encoding.x3)
    x8 = model.up3(x7, encoding.x2)
    x9 = model.up4(x8, encoding.x1)
    return model.outc(x9)


def predict_detection_receiver_specific(
    model: nn.Module,
    encoding: Any,
    trans_matrices: torch.Tensor,
    num_agent_tensor: torch.Tensor,
    broadcast: torch.Tensor,
    enabled: torch.Tensor,
) -> Mapping[str, torch.Tensor]:
    local = encoding.local_features
    updated = local.clone()
    active = int(num_agent_tensor[0, 0].item())
    if broadcast.shape[:3] != (1, active, local.shape[1]):
        raise ValueError("detection receiver payload shape changed")
    for receiver in range(active):
        target = local[0, receiver]
        neighbors = [target]
        for sender in range(active):
            if sender == receiver or not bool(enabled[0, receiver, sender]):
                continue
            matrix = local.new_zeros((1, active, *local.shape[-3:]))
            matrix[0, sender] = broadcast[0, receiver, sender]
            neighbors.append(
                model.feature_transformation(
                    0,
                    sender,
                    receiver,
                    matrix,
                    trans_matrices[0, receiver],
                    local.device,
                    encoding.warp_size,
                    trans_matrices,
                )
            )
        unnormalized = [
            torch.exp(
                torch.squeeze(
                    model.pixel_weighted_fusion(
                        torch.cat((target, neighbor), dim=0).unsqueeze(0)
                    )
                )
            )
            for neighbor in neighbors
        ]
        denominator = sum(unnormalized)
        updated[0, receiver] = sum(
            (
                weight / denominator * neighbor
                for (weight, neighbor) in zip(unnormalized, neighbors)
            )
        )
    fused = model.agents_to_batch(updated)
    decoded = model.get_decoded_layers(
        list(encoding.encoded_layers), fused, encoding.batch_size
    )
    return model.get_cls_loc_result(decoded[0])[2]


def _predict(
    study: Any,
    prepared: tuple[Any, ...],
    runtime: CausalFeatureRuntime | None,
    *,
    task: str,
    frame: int,
) -> Any:
    trans, sensors, active, encoding = prepared[-4:]
    local = encoding.local_features
    if runtime is None:
        enabled = torch.zeros(local.shape[:2], dtype=torch.bool, device=local.device)
        output = study.model.predict_from_encoding(
            encoding,
            trans,
            sensors,
            broadcast_features=torch.zeros_like(local),
            broadcast_enabled=enabled,
        )
        return output[0] if isinstance(output, tuple) else output
    broadcast, enabled = _receiver_payloads(
        runtime,
        task,
        frame=frame,
        active=active,
        device=local.device,
        dtype=local.dtype,
    )
    if task == "segmentation":
        return predict_segmentation_receiver_specific(
            study.model, encoding, trans, sensors, broadcast, enabled
        )
    return predict_detection_receiver_specific(
        study.model, encoding, trans, sensors, broadcast, enabled
    )


def deterministic_arrival(
    seed: int, scene: int, frame_period_ms: float, maximum_delay_ms: float
):

    def arrival(sent: int, receiver: int, sender: int) -> int:
        sequence = np.random.SeedSequence([seed, scene, sent, receiver, sender])
        delay = float(np.random.default_rng(sequence).uniform(0.0, maximum_delay_ms))
        return sent + 1 + int(math.floor(delay / frame_period_ms))

    return arrival


def compute_gae(
    rewards: torch.Tensor, values: torch.Tensor, *, gamma: float, gae_lambda: float
) -> tuple[torch.Tensor, torch.Tensor]:
    if rewards.shape != values.shape or rewards.ndim != 1:
        raise ValueError("rewards and values must be equal one-dimensional tensors")
    advantages = torch.zeros_like(rewards)
    carry = rewards.new_zeros(())
    next_value = rewards.new_zeros(())
    for index in range(len(rewards) - 1, -1, -1):
        delta = rewards[index] + gamma * next_value - values[index]
        carry = delta + gamma * gae_lambda * carry
        advantages[index] = carry
        next_value = values[index]
    return (advantages, advantages + values)


def _study_args(args: argparse.Namespace, task: str) -> SimpleNamespace:
    return SimpleNamespace(
        dataset_root=(
            args.det_dataset_root if task == "detection" else args.seg_dataset_root
        ),
        split=args.split,
        checkpoint=args.det_checkpoint if task == "detection" else args.seg_checkpoint,
        device=args.device,
    )


def build_studies(args: argparse.Namespace, layouts: Mapping[str, FeatureLayout]):
    return {
        "detection": DetectionStudy(
            _study_args(args, "detection"), layouts["detection"]
        ),
        "segmentation": SegmentationStudy(
            _study_args(args, "segmentation"), layouts["segmentation"]
        ),
    }
