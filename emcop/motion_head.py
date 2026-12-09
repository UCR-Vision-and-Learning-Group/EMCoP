from __future__ import annotations

from emcop.dimensions import MOTION_CANDIDATE_DIM
from emcop.messages import MOTION_GROUP_COUNT
from emcop.messages import MOTION_RATES
from emcop.motion_records import MotionPreparedFrame
from torch import nn
import torch


def _mlp(input_dim: int, hidden_dim: int, output_dim: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(input_dim, hidden_dim),
        nn.Tanh(),
        nn.Linear(hidden_dim, hidden_dim),
        nn.Tanh(),
        nn.Linear(hidden_dim, output_dim),
    )


class MotionSpatialHead(nn.Module):

    def __init__(self, context_dim: int = 128, hidden_dim: int = 128) -> None:
        super().__init__()
        self.utility = _mlp(context_dim + MOTION_CANDIDATE_DIM, hidden_dim, 1)
        self.rate = _mlp(
            context_dim + MOTION_CANDIDATE_DIM, hidden_dim, len(MOTION_RATES)
        )

    def forward(self, context, candidates, sender_ids):
        if context.shape != (1, 128):
            raise ValueError("actor context shape changed")
        if candidates.ndim != 2 or candidates.shape[1] != MOTION_CANDIDATE_DIM:
            raise ValueError("motion candidate shape changed")
        peers = tuple(sorted(set((int(value) for value in sender_ids.tolist()))))
        if not peers:
            raise ValueError("motion action requires a peer")
        combined = torch.cat((context.expand(len(candidates), -1), candidates), dim=1)
        utility = self.utility(combined).squeeze(-1)
        rates = candidates.new_empty((len(peers), len(MOTION_RATES)))
        for index, sender in enumerate(peers):
            selected = sender_ids == sender
            if int(selected.sum()) != MOTION_GROUP_COUNT:
                raise ValueError("motion peer must expose 16 groups")
            pooled = candidates[selected].mean(dim=0, keepdim=True)
            rates[index] = self.rate(torch.cat((context, pooled), dim=1))[0]
        return (utility, rates)


def enrich_motion_candidates(
    prepared: MotionPreparedFrame, last_sent_age: torch.Tensor, *, ttl: int
) -> torch.Tensor:
    base = prepared.candidates
    rows = []
    for index, (sender, group) in enumerate(
        zip(prepared.sender_ids.tolist(), prepared.group_ids.tolist())
    ):
        selected = prepared.full_mask[:, sender] & (prepared.tile_ids == group)
        history = prepared.history[selected, sender]
        if len(history):
            valid = history[:, :, 8] > 0
            recent = valid[:, -4:].to(torch.float32).mean()
            velocity = history[:, :, 2:4]
            pairs = valid[:, 1:] & valid[:, :-1]
            acceleration = torch.linalg.vector_norm(
                velocity[:, 1:] - velocity[:, :-1], dim=-1
            )
            acceleration = (
                ((acceleration * pairs).sum() / pairs.sum().clamp_min(1))
                .div(10.0)
                .clamp(0.0, 1.0)
            )
            latest_position = history[:, -1, :2]
            latest_velocity = history[:, -1, 2:4]
            approach = (
                (
                    -(latest_position * latest_velocity).sum(dim=-1)
                    / torch.linalg.vector_norm(latest_position, dim=-1).clamp_min(1e-06)
                )
                .div(20.0)
                .clamp(0.0, 1.0)
                .mean()
            )
        else:
            recent = base.new_zeros(())
            acceleration = base.new_zeros(())
            approach = base.new_zeros(())
        rows.append(
            torch.stack(
                (
                    last_sent_age[sender, group].clamp(0.0, 1.0),
                    acceleration,
                    approach,
                    recent,
                )
            )
        )
    rich = torch.cat((base, torch.stack(rows)), dim=1)
    if rich.shape != (len(base), MOTION_CANDIDATE_DIM):
        raise RuntimeError("motion candidate contract changed")
    return rich
