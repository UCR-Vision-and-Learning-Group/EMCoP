from __future__ import annotations

from emcop.actor import RATES
from emcop.actor import StructuredSelection
from emcop.actor import TASKS
from emcop.delivery import CausalFeatureRuntime
from emcop.layouts import FeatureLayout
from emcop.layouts import Granularity
from emcop.scene import GROUP_COUNT
from emcop.perception import TASK_SHAPES
from typing import Mapping
import numpy as np
import torch


def channel_layouts() -> dict[str, FeatureLayout]:
    return {
        task: FeatureLayout(task, TASK_SHAPES[task], Granularity.CHANNEL, GROUP_COUNT)
        for task in TASKS
    }


def allowed_rate_mask(
    rate_logits: torch.Tensor, max_rates: Mapping[str, float]
) -> torch.Tensor:
    masked = rate_logits.clone()
    for task_id, task in enumerate(TASKS):
        cap = float(max_rates[task])
        allowed = torch.tensor(
            [rate <= cap + 1e-12 for rate in RATES],
            dtype=torch.bool,
            device=masked.device,
        )
        if not bool(allowed.any()):
            raise ValueError(f"{task} max rate disables every action")
        masked[task_id, :, ~allowed] = torch.finfo(masked.dtype).min
    return masked


def sample_without_replacement(
    logits: torch.Tensor, count: int, *, deterministic: bool
) -> tuple[list[int], torch.Tensor, torch.Tensor]:
    if logits.ndim != 1 or count < 0 or count > len(logits):
        raise ValueError("invalid without-replacement sample")
    available = list(range(len(logits)))
    order: list[int] = []
    log_probability = logits.new_zeros(())
    entropy = logits.new_zeros(())
    for _ in range(count):
        support = logits[available]
        distribution = torch.distributions.Categorical(logits=support)
        choice = (
            int(torch.argmax(support)) if deterministic else int(distribution.sample())
        )
        log_probability = log_probability + distribution.log_prob(
            torch.tensor(choice, device=logits.device)
        )
        entropy = entropy + distribution.entropy()
        order.append(available.pop(choice))
    return (order, log_probability, entropy)


def entropy_value(
    rate_entropy: torch.Tensor, tile_entropy: torch.Tensor, mode: str, count: int
) -> torch.Tensor:
    if mode == "none":
        return rate_entropy.new_zeros(())
    if mode == "rate_only":
        return rate_entropy
    if mode == "normalized":
        return rate_entropy + tile_entropy / max(count, 1)
    if mode == "full":
        return rate_entropy + tile_entropy
    raise ValueError(f"unsupported entropy mode: {mode}")


def sample_volume_selection(
    tile_logits: torch.Tensor,
    rate_logits: torch.Tensor,
    task_ids: torch.Tensor,
    sender_ids: torch.Tensor,
    group_ids: torch.Tensor,
    *,
    group_count: int,
    deterministic: bool,
    entropy_mode: str,
    max_rates: Mapping[str, float],
) -> tuple[StructuredSelection, dict[str, torch.Tensor], torch.Tensor, torch.Tensor]:
    peer_senders = tuple(sorted(set((int(value) for value in sender_ids.tolist()))))
    masked_rates = allowed_rate_mask(rate_logits, max_rates)
    rate_indices = torch.empty(
        (len(TASKS), len(peer_senders)), dtype=torch.long, device=tile_logits.device
    )
    orders = torch.full(
        (len(TASKS), len(peer_senders), group_count),
        -1,
        dtype=torch.long,
        device=tile_logits.device,
    )
    selections = {
        task: torch.zeros(
            (max(peer_senders) + 1, group_count),
            dtype=torch.bool,
            device=tile_logits.device,
        )
        for task in TASKS
    }
    log_probability = tile_logits.new_zeros(())
    entropy = tile_logits.new_zeros(())
    for task_id, task in enumerate(TASKS):
        for peer_index, sender in enumerate(peer_senders):
            distribution = torch.distributions.Categorical(
                logits=masked_rates[task_id, peer_index]
            )
            rate_index = (
                int(torch.argmax(masked_rates[task_id, peer_index]))
                if deterministic
                else int(distribution.sample())
            )
            rate_indices[task_id, peer_index] = rate_index
            log_probability = log_probability + distribution.log_prob(
                torch.tensor(rate_index, device=tile_logits.device)
            )
            count = int(round(RATES[rate_index] * group_count))
            mask = (task_ids == task_id) & (sender_ids == sender)
            indices = torch.nonzero(mask, as_tuple=False).flatten()
            if len(indices) != group_count:
                raise ValueError("each peer-task must expose every channel group")
            local_order, local_logp, tile_entropy = sample_without_replacement(
                tile_logits[indices], count, deterministic=deterministic
            )
            log_probability = log_probability + local_logp
            entropy = entropy + entropy_value(
                distribution.entropy(), tile_entropy, entropy_mode, count
            )
            for position, local_index in enumerate(local_order):
                group = int(group_ids[indices[local_index]])
                orders[task_id, peer_index, position] = group
                selections[task][sender, group] = True
    return (
        StructuredSelection(rate_indices, orders),
        selections,
        log_probability,
        entropy,
    )


def volume_log_probability(
    tile_logits: torch.Tensor,
    rate_logits: torch.Tensor,
    task_ids: torch.Tensor,
    sender_ids: torch.Tensor,
    group_ids: torch.Tensor,
    action: StructuredSelection,
    *,
    group_count: int,
    entropy_mode: str,
    max_rates: Mapping[str, float],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    peer_senders = tuple(sorted(set((int(value) for value in sender_ids.tolist()))))
    masked_rates = allowed_rate_mask(rate_logits, max_rates)
    log_probability = tile_logits.new_zeros(())
    entropy = tile_logits.new_zeros(())
    expected_rates = []
    for task_id, _task in enumerate(TASKS):
        task_expected = []
        for peer_index, sender in enumerate(peer_senders):
            distribution = torch.distributions.Categorical(
                logits=masked_rates[task_id, peer_index]
            )
            rate_index = action.rate_indices[task_id, peer_index]
            log_probability = log_probability + distribution.log_prob(rate_index)
            probabilities = distribution.probs
            task_expected.append(
                (probabilities * probabilities.new_tensor(RATES)).sum()
            )
            count = int(round(RATES[int(rate_index)] * group_count))
            mask = (task_ids == task_id) & (sender_ids == sender)
            indices = torch.nonzero(mask, as_tuple=False).flatten()
            available = list(range(len(indices)))
            tile_entropy = tile_logits.new_zeros(())
            for position in range(count):
                wanted_group = int(action.ordered_groups[task_id, peer_index, position])
                choices = [int(group_ids[indices[index]]) for index in available]
                if wanted_group not in choices:
                    raise ValueError(
                        "stored tile order is outside current action support"
                    )
                local_choice = choices.index(wanted_group)
                support = tile_logits[indices[available]]
                tile_distribution = torch.distributions.Categorical(logits=support)
                log_probability = log_probability + tile_distribution.log_prob(
                    torch.tensor(local_choice, device=tile_logits.device)
                )
                tile_entropy = tile_entropy + tile_distribution.entropy()
                available.pop(local_choice)
            entropy = entropy + entropy_value(
                distribution.entropy(), tile_entropy, entropy_mode, count
            )
        expected_rates.append(torch.stack(task_expected).mean())
    return (log_probability, entropy, torch.stack(expected_rates))


def peer_selected_bytes(
    layouts: Mapping[str, FeatureLayout],
    selections: Mapping[str, torch.Tensor],
    *,
    active_agents: int,
) -> tuple[int, dict[str, int]]:
    by_task = {}
    for task, layout in layouts.items():
        selected = selections[task]
        if selected.shape != (active_agents, layout.group_count):
            raise ValueError(f"invalid {task} selection shape")
        total = 0
        for sender in range(1, active_agents):
            groups = tuple(
                torch.nonzero(selected[sender], as_tuple=False).flatten().tolist()
            )
            total += layout.serialized_bytes(groups)
        by_task[task] = total
    return (sum(by_task.values()), by_task)


def peer_all_on_bytes(
    layouts: Mapping[str, FeatureLayout], active_agents: int
) -> tuple[int, dict[str, int]]:
    by_task = {
        task: max(active_agents - 1, 0) * layout.all_on_serialized_bytes
        for (task, layout) in layouts.items()
    }
    return (sum(by_task.values()), by_task)


def broadcast_peers(
    runtime: CausalFeatureRuntime,
    task: str,
    feature: torch.Tensor,
    selected: torch.Tensor,
    *,
    frame: int,
    active: int,
    arrival,
) -> int:
    present = torch.zeros(runtime.agent_count, dtype=torch.bool)
    present[:active] = True
    charged = 0
    for sender in range(1, active):
        groups = tuple(
            torch.nonzero(selected[sender], as_tuple=False).flatten().tolist()
        )
        charged += runtime.broadcast(
            sent_frame=frame,
            sender=sender,
            task=task,
            groups=groups,
            feature=feature[0, sender],
            present=present,
            arrival_frame=arrival,
        )
    return charged


def project_global_volume_cap(
    layouts: Mapping[str, FeatureLayout],
    selections: Mapping[str, torch.Tensor],
    tile_logits: torch.Tensor,
    task_ids: torch.Tensor,
    sender_ids: torch.Tensor,
    group_ids: torch.Tensor,
    *,
    active: int,
    cap_fraction: float,
) -> dict[str, torch.Tensor]:
    result = {task: selected.clone() for (task, selected) in selections.items()}
    if cap_fraction >= 1.0:
        return result
    ceiling, _ = peer_all_on_bytes(layouts, active)
    cap_bytes = int(np.floor(cap_fraction * ceiling))
    used, _ = peer_selected_bytes(layouts, result, active_agents=active)
    while used > cap_bytes:
        removable = []
        for index in range(len(tile_logits)):
            task = TASKS[int(task_ids[index])]
            sender = int(sender_ids[index])
            group = int(group_ids[index])
            if sender >= active or not bool(result[task][sender, group]):
                continue
            single_group_bytes = layouts[task].serialized_bytes((group,))
            utility_per_byte = float(tile_logits[index].sigmoid()) / single_group_bytes
            removable.append((utility_per_byte, task, sender, group))
        if not removable:
            raise RuntimeError("global volume cap cannot remove any selected group")
        _utility, task, sender, group = min(removable)
        result[task][sender, group] = False
        used, _ = peer_selected_bytes(layouts, result, active_agents=active)
    if used > cap_bytes:
        raise RuntimeError("global exact-volume projection violated its cap")
    return result
