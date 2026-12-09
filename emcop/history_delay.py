from __future__ import annotations

import torch


def delayed_inputs(
    history: torch.Tensor, source_meta: torch.Tensor, delay: int
) -> tuple[torch.Tensor, torch.Tensor]:
    if delay <= 0:
        return (history, source_meta)
    history = history.clone()
    history[:, 1:, -delay:] = 0.0
    source_meta = source_meta.clone()
    source_meta[:, 1:, 5] = history[:, 1:, :, 8].mean(dim=-1)
    return (history, source_meta)
