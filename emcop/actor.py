from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence
import torch
import torch.nn as nn

TASKS = ("detection", "segmentation")


RATES = (0.0, 0.25, 0.5, 0.75, 1.0)


def _mlp(input_dim: int, hidden_dim: int, output_dim: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(input_dim, hidden_dim),
        nn.Tanh(),
        nn.Linear(hidden_dim, hidden_dim),
        nn.Tanh(),
        nn.Linear(hidden_dim, output_dim),
    )


@dataclass(frozen=True)
class StructuredSelection:
    rate_indices: torch.Tensor
    ordered_groups: torch.Tensor

    def to(self, device: torch.device | str) -> "StructuredSelection":
        return StructuredSelection(
            self.rate_indices.to(device), self.ordered_groups.to(device)
        )


class StructuredPlanningActor(nn.Module):

    def __init__(
        self,
        observation_dim: int,
        candidate_dim: int,
        *,
        hidden_dim: int = 128,
        group_count: int = 16,
    ) -> None:
        super().__init__()
        if observation_dim < 1 or candidate_dim < 1 or hidden_dim < 1:
            raise ValueError("actor dimensions must be positive")
        if group_count < 1:
            raise ValueError("group_count must be positive")
        self.group_count = int(group_count)
        self.context = nn.GRUCell(observation_dim, hidden_dim)
        self.utility_heads = nn.ModuleDict(
            {task: _mlp(hidden_dim + candidate_dim, hidden_dim, 1) for task in TASKS}
        )
        self.rate_heads = nn.ModuleDict(
            {
                task: _mlp(hidden_dim + candidate_dim, hidden_dim, len(RATES))
                for task in TASKS
            }
        )

    @property
    def hidden_dim(self) -> int:
        return int(self.context.hidden_size)

    def initial_state(self, device: torch.device | str) -> torch.Tensor:
        return torch.zeros(1, self.hidden_dim, device=device)

    def forward(
        self,
        observation: torch.Tensor,
        candidates: torch.Tensor,
        task_ids: torch.Tensor,
        sender_ids: torch.Tensor,
        hidden: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if observation.ndim != 1 or candidates.ndim != 2:
            raise ValueError("expected observation [D] and candidates [N,F]")
        if task_ids.shape != (len(candidates),) or sender_ids.shape != (
            len(candidates),
        ):
            raise ValueError("candidate identity tensors have the wrong shape")
        next_hidden = self.context(observation.unsqueeze(0), hidden)
        context = next_hidden.expand(len(candidates), -1)
        combined = torch.cat((context, candidates), dim=-1)
        tile_logits = candidates.new_empty((len(candidates),))
        peer_senders = tuple(sorted(set((int(value) for value in sender_ids.tolist()))))
        if not peer_senders:
            raise ValueError("structured actor requires at least one peer sender")
        rate_logits = candidates.new_empty((len(TASKS), len(peer_senders), len(RATES)))
        for task_id, task in enumerate(TASKS):
            task_mask = task_ids == task_id
            if not bool(task_mask.any()):
                raise ValueError(f"no candidates for task {task}")
            tile_logits[task_mask] = self.utility_heads[task](
                combined[task_mask]
            ).squeeze(-1)
            for peer_index, sender in enumerate(peer_senders):
                selected = task_mask & (sender_ids == sender)
                if int(selected.sum()) != self.group_count:
                    raise ValueError("each peer-task must expose every spatial group")
                pooled = candidates[selected].mean(dim=0, keepdim=True)
                rate_input = torch.cat((next_hidden, pooled), dim=-1)
                rate_logits[task_id, peer_index] = self.rate_heads[task](rate_input)[0]
        return (tile_logits, rate_logits, next_hidden)


def candidate_identity(
    keys: Sequence[tuple[int, str, int]], *, device: torch.device | str
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    kept = [
        index for (index, (sender, _task, _group)) in enumerate(keys) if sender != 0
    ]
    if not kept:
        raise ValueError("no peer candidates remain after removing the ego sender")
    task_ids = torch.tensor(
        [0 if keys[index][1] == "detection" else 1 for index in kept],
        dtype=torch.long,
        device=device,
    )
    sender_ids = torch.tensor(
        [keys[index][0] for index in kept], dtype=torch.long, device=device
    )
    group_ids = torch.tensor(
        [keys[index][2] for index in kept], dtype=torch.long, device=device
    )
    return (
        torch.tensor(kept, dtype=torch.long, device=device),
        task_ids,
        sender_ids,
        group_ids,
    )
