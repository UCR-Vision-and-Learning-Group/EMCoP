from __future__ import annotations
from dataclasses import dataclass
from emcop.messages import MOTION_GROUP_COUNT
from emcop.messages import MOTION_RATES
import torch


@dataclass(frozen=True)
class MotionSpatialSelection:
    rate_indices: torch.Tensor
    ordered_groups: torch.Tensor


def _sample_order(
    logits: torch.Tensor, count: int, *, deterministic: bool
) -> tuple[list[int], torch.Tensor, torch.Tensor]:
    available = list(range(len(logits)))
    order: list[int] = []
    log_probability = logits.new_zeros(())
    entropy = logits.new_zeros(())
    for _ in range(count):
        distribution = torch.distributions.Categorical(logits=logits[available])
        choice = (
            int(torch.argmax(logits[available]))
            if deterministic
            else int(distribution.sample())
        )
        index = torch.tensor(choice, device=logits.device)
        log_probability = log_probability + distribution.log_prob(index)
        entropy = entropy + distribution.entropy()
        order.append(available.pop(choice))
    return (order, log_probability, entropy)


def sample_motion_selection(
    utility_logits: torch.Tensor,
    rate_logits: torch.Tensor,
    sender_ids: torch.Tensor,
    group_ids: torch.Tensor,
    *,
    deterministic: bool,
) -> tuple[MotionSpatialSelection, torch.Tensor, torch.Tensor, torch.Tensor]:
    peer_senders = tuple(sorted(set((int(value) for value in sender_ids.tolist()))))
    rates = torch.empty(
        len(peer_senders), dtype=torch.long, device=utility_logits.device
    )
    orders = torch.full(
        (len(peer_senders), MOTION_GROUP_COUNT),
        -1,
        dtype=torch.long,
        device=utility_logits.device,
    )
    selected = torch.zeros(
        (max(peer_senders) + 1, MOTION_GROUP_COUNT),
        dtype=torch.bool,
        device=utility_logits.device,
    )
    log_probability = utility_logits.new_zeros(())
    entropy = utility_logits.new_zeros(())
    for peer_index, sender in enumerate(peer_senders):
        rate_distribution = torch.distributions.Categorical(
            logits=rate_logits[peer_index]
        )
        rate_index = (
            int(torch.argmax(rate_logits[peer_index]))
            if deterministic
            else int(rate_distribution.sample())
        )
        rates[peer_index] = rate_index
        index = torch.tensor(rate_index, device=utility_logits.device)
        log_probability = log_probability + rate_distribution.log_prob(index)
        entropy = entropy + rate_distribution.entropy()
        count = int(round(MOTION_RATES[rate_index] * MOTION_GROUP_COUNT))
        indices = torch.nonzero(sender_ids == sender, as_tuple=False).flatten()
        if len(indices) != MOTION_GROUP_COUNT:
            raise ValueError("motion peer candidate count changed")
        local_order, local_logp, local_entropy = _sample_order(
            utility_logits[indices], count, deterministic=deterministic
        )
        log_probability = log_probability + local_logp
        entropy = entropy + local_entropy
        for position, local_index in enumerate(local_order):
            group = int(group_ids[indices[local_index]])
            orders[peer_index, position] = group
            selected[sender, group] = True
    return (MotionSpatialSelection(rates, orders), selected, log_probability, entropy)


def motion_log_probability(
    utility_logits: torch.Tensor,
    rate_logits: torch.Tensor,
    sender_ids: torch.Tensor,
    group_ids: torch.Tensor,
    action: MotionSpatialSelection,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    peer_senders = tuple(sorted(set((int(value) for value in sender_ids.tolist()))))
    if action.rate_indices.shape != (len(peer_senders),):
        raise ValueError("stored motion rate action shape changed")
    if action.ordered_groups.shape != (len(peer_senders), MOTION_GROUP_COUNT):
        raise ValueError("stored motion group action shape changed")
    log_probability = utility_logits.new_zeros(())
    entropy = utility_logits.new_zeros(())
    expected_rates = []
    rates = utility_logits.new_tensor(MOTION_RATES)
    for peer_index, sender in enumerate(peer_senders):
        distribution = torch.distributions.Categorical(logits=rate_logits[peer_index])
        rate_index = action.rate_indices[peer_index]
        log_probability = log_probability + distribution.log_prob(rate_index)
        entropy = entropy + distribution.entropy()
        expected_rates.append((distribution.probs * rates).sum())
        count = int(round(MOTION_RATES[int(rate_index)] * MOTION_GROUP_COUNT))
        indices = torch.nonzero(sender_ids == sender, as_tuple=False).flatten()
        available = list(range(len(indices)))
        for position in range(count):
            wanted = int(action.ordered_groups[peer_index, position])
            choices = [int(group_ids[indices[index]]) for index in available]
            if wanted not in choices:
                raise ValueError("stored motion group is outside the action support")
            local_choice = choices.index(wanted)
            distribution = torch.distributions.Categorical(
                logits=utility_logits[indices[available]]
            )
            index = torch.tensor(local_choice, device=utility_logits.device)
            log_probability = log_probability + distribution.log_prob(index)
            entropy = entropy + distribution.entropy()
            available.pop(local_choice)
    return (log_probability, entropy, torch.stack(expected_rates).mean())
