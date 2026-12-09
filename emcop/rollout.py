from __future__ import annotations

from dataclasses import dataclass
from emcop import channel_selection
from emcop.actor import StructuredPlanningActor
from emcop.actor import candidate_identity
from emcop.actor import StructuredSelection
from emcop.constraints import ConstraintPrices
from emcop.delivery import CausalFeatureRuntime
from emcop.descriptors import build_rich_policy_inputs
from emcop.descriptors import causal_agent_geometry
from emcop.descriptors import receiver_cache_descriptors
from emcop.descriptors import static_dense_descriptors
from emcop.messages import BASE_TASKS
from emcop.messages import TASKS
from emcop.metrics import collision_scores
from emcop.metrics import planning_metrics
from emcop.motion_head import enrich_motion_candidates
from emcop.motion_head import MotionSpatialHead
from emcop.motion_selection import MotionSpatialSelection
from emcop.motion_selection import motion_log_probability
from emcop.motion_selection import sample_motion_selection
from emcop.planner import ThreeTaskCMPPlanner
from emcop.planner_inputs import compact_features
from emcop.scene import GROUP_COUNT
from emcop.scene import RecurrentMultiHeadCritic
from emcop.scene import _predict
from emcop.scene import compute_gae
from emcop.scene import deterministic_arrival
from emcop.scene import task_uncertainty
from typing import Any
from typing import Mapping
from typing import Sequence
import numpy as np
import torch
import torch.nn.functional as F

HEADS = ("trajectory", "collision", "communication_volume")


@dataclass
class Transition:
    observation: torch.Tensor
    candidates: torch.Tensor
    task_ids: torch.Tensor
    sender_ids: torch.Tensor
    group_ids: torch.Tensor
    action: StructuredSelection
    motion_candidates: torch.Tensor
    motion_sender_ids: torch.Tensor
    motion_group_ids: torch.Tensor
    motion_action: MotionSpatialSelection
    old_log_probability: torch.Tensor
    actor_hidden: torch.Tensor
    critic_hidden: torch.Tensor
    values: dict[str, torch.Tensor]
    rewards: dict[str, float]


def frame_values(
    planner: ThreeTaskCMPPlanner,
    base_features: torch.Tensor,
    motion_features: torch.Tensor,
    *,
    base_mask: torch.Tensor,
    motion_enabled: bool,
    target: Mapping[str, torch.Tensor],
    frame: int,
) -> tuple[torch.Tensor, float, float]:
    speed = target["speed_mps"][frame : frame + 1]
    command = target["command"][frame : frame + 1]
    base = planner.forward_base_detailed(base_features[None], speed, command)
    output = planner.forward_from_base(
        base,
        motion_features[None],
        speed,
        command,
        base_mask[None].to(base_features),
        torch.tensor([motion_enabled], dtype=torch.bool, device=base_features.device),
    ).trajectory
    valid = target["future_valid"][frame : frame + 1]
    distance = torch.linalg.vector_norm(
        output - target["future_trajectory"][frame : frame + 1], dim=-1
    )
    ade = float((distance * valid).sum() / valid.sum().clamp_min(1))
    collision = collision_scores(
        output,
        target["future_obstacles"][frame : frame + 1],
        target["future_obstacle_valid"][frame : frame + 1],
    )
    collision_value = float((collision * valid).sum() / valid.sum().clamp_min(1))
    return (output, ade, collision_value)


def base_mask(features: torch.Tensor) -> torch.Tensor:
    return features.new_tensor(
        [float(features[9].amax() > 0), float(features[11].amax() > 0)]
    )


def ppo_update(
    actor: StructuredPlanningActor,
    motion_head: MotionSpatialHead,
    critic: RecurrentMultiHeadCritic,
    actor_optimizer: torch.optim.Optimizer,
    critic_optimizer: torch.optim.Optimizer,
    transitions: Sequence[Transition],
    prices: ConstraintPrices,
    *,
    config: Mapping[str, Any],
) -> dict[str, float]:
    advantages, returns = ({}, {})
    for head in HEADS:
        reward = torch.tensor(
            [transition.rewards[head] for transition in transitions],
            dtype=torch.float32,
            device=transitions[0].observation.device,
        )
        value = torch.stack(
            [transition.values[head] for transition in transitions]
        ).detach()
        advantages[head], returns[head] = compute_gae(
            reward,
            value,
            gamma=float(config["gamma"]),
            gae_lambda=float(config["gae_lambda"]),
        )
    combined = (
        float(config["volume_advantage_weight"]) * advantages["communication_volume"]
    )
    combined = combined + prices.trajectory * advantages["trajectory"]
    combined = combined + prices.collision * advantages["collision"]
    combined = (combined - combined.mean()) / combined.std(unbiased=False).clamp_min(
        1e-06
    )
    final_actor = final_critic = final_entropy = 0.0
    max_rates = {task: float(config["max_rates"][task]) for task in BASE_TASKS}
    for _ in range(int(config["ppo_epochs"])):
        log_probabilities, entropies = ([], [])
        predicted = {head: [] for head in HEADS}
        for transition in transitions:
            tile_logits, rate_logits, next_hidden = actor(
                transition.observation,
                transition.candidates,
                transition.task_ids,
                transition.sender_ids,
                transition.actor_hidden,
            )
            base_logp, base_entropy, expected_rates = (
                channel_selection.volume_log_probability(
                    tile_logits,
                    rate_logits,
                    transition.task_ids,
                    transition.sender_ids,
                    transition.group_ids,
                    transition.action,
                    group_count=actor.group_count,
                    entropy_mode=str(config["entropy_mode"]),
                    max_rates=max_rates,
                )
            )
            motion_utility, motion_rates = motion_head(
                next_hidden, transition.motion_candidates, transition.motion_sender_ids
            )
            motion_logp, motion_entropy, expected_motion_rate = motion_log_probability(
                motion_utility,
                motion_rates,
                transition.motion_sender_ids,
                transition.motion_group_ids,
                transition.motion_action,
            )
            log_probabilities.append(base_logp + motion_logp)
            entropies.append(base_entropy + motion_entropy)
            values, _ = critic(transition.observation, transition.critic_hidden)
            for head in HEADS:
                predicted[head].append(values[head])
        new_logp = torch.stack(log_probabilities)
        old_logp = torch.stack(
            [value.old_log_probability for value in transitions]
        ).detach()
        ratio = (new_logp - old_logp).exp()
        clipped = ratio.clamp(
            1.0 - float(config["ppo_clip"]), 1.0 + float(config["ppo_clip"])
        )
        objective = torch.minimum(
            ratio * combined.detach(), clipped * combined.detach()
        )
        entropy_tensor = torch.stack(entropies)
        actor_loss = (
            -objective.mean()
            - float(config["entropy_coefficient"]) * entropy_tensor.mean()
        )
        actor_optimizer.zero_grad(set_to_none=True)
        actor_loss.backward()
        torch.nn.utils.clip_grad_norm_(
            list(actor.parameters()) + list(motion_head.parameters()), 10.0
        )
        actor_optimizer.step()
        critic_loss = sum(
            (
                F.mse_loss(torch.stack(predicted[head]), returns[head].detach())
                for head in HEADS
            )
        )
        critic_optimizer.zero_grad(set_to_none=True)
        (float(config["value_coefficient"]) * critic_loss).backward()
        torch.nn.utils.clip_grad_norm_(critic.parameters(), 10.0)
        critic_optimizer.step()
        final_actor = float(actor_loss.detach())
        final_critic = float(critic_loss.detach())
        final_entropy = float(entropy_tensor.mean().detach())
    return {
        "actor_loss": final_actor,
        "critic_loss": final_critic,
        "entropy": final_entropy,
    }


def rollout_scene(
    *,
    actor: StructuredPlanningActor,
    motion_head: MotionSpatialHead,
    critic: RecurrentMultiHeadCritic | None,
    planner: ThreeTaskCMPPlanner,
    studies: Mapping[str, Any],
    maps: Mapping[str, Mapping[int, list[int]]],
    layouts,
    target: Mapping[str, torch.Tensor],
    motion_store: Any,
    split: str,
    scene: int,
    frames: int,
    seed: int,
    prices: ConstraintPrices,
    config: Mapping[str, Any],
    deterministic: bool,
    device: torch.device,
    rules=None,
) -> tuple[dict[str, Any], list[Transition]]:
    policy_runtime = CausalFeatureRuntime(layouts, agent_count=5, max_age_frames=5)
    all_on_runtime = CausalFeatureRuntime(layouts, agent_count=5, max_age_frames=5)
    motion_scene = motion_store.scene(
        split,
        scene,
        max_age_frames=int(config["motion_max_age_frames"]),
        delay_frames=int(config["motion_delay_frames"]),
    )
    actor_hidden = actor.initial_state(device)
    critic_hidden = None if critic is None else critic.initial_state(device)
    previous_features = {task: None for task in BASE_TASKS}
    last_sent_age = {
        task: torch.ones((5, GROUP_COUNT), dtype=torch.float32, device=device)
        for task in TASKS
    }
    previous_volume = 1.0
    transitions: list[Transition] = []
    predictions = {kind: [] for kind in ("local", "all_on", "policy")}
    volumes, exact_bytes = ([], [])
    task_volumes = {task: [] for task in TASKS}
    task_exact_bytes = {task: [] for task in TASKS}
    requested_rate_counts = {
        "detection": {str(rate): 0 for rate in channel_selection.RATES},
        "segmentation": {str(rate): 0 for rate in channel_selection.RATES},
        "motion": {str(rate): 0 for rate in config["motion_rates"]},
    }
    arrival = deterministic_arrival(seed, scene, 200.0, 300.0)
    all_on_bytes = 0
    for frame in range(frames):
        prepared = {
            task: studies[task].prepare(maps[task][scene][frame]) for task in BASE_TASKS
        }
        active_values = {int(prepared[task][-2]) for task in BASE_TASKS}
        if len(active_values) != 1:
            raise RuntimeError("planning task rosters disagree")
        active = active_values.pop()
        present = torch.zeros(5, dtype=torch.bool)
        present[:active] = True
        policy_runtime.deliver(frame, present)
        all_on_runtime.deliver(frame, present)
        local_output = {
            task: _predict(studies[task], prepared[task], None, task=task, frame=frame)
            for task in BASE_TASKS
        }
        policy_output = {
            task: _predict(
                studies[task], prepared[task], policy_runtime, task=task, frame=frame
            )
            for task in BASE_TASKS
        }
        all_on_output = {
            task: _predict(
                studies[task], prepared[task], all_on_runtime, task=task, frame=frame
            )
            for task in BASE_TASKS
        }
        for kind, output in (
            ("local", local_output),
            ("all_on", all_on_output),
            ("policy", policy_output),
        ):
            motion_scene.runtimes[kind].update(
                frame,
                active,
                studies["detection"],
                prepared["detection"],
                output["detection"],
            )
        motion_prepared = {
            kind: runtime.prepare(frame, active)
            for (kind, runtime) in motion_scene.runtimes.items()
        }
        sender_features = {
            task: prepared[task][-1].local_features.detach() for task in BASE_TASKS
        }
        global_uncertainties = {
            task: task_uncertainty(local_output[task], task, active)
            for task in BASE_TASKS
        }
        shared_price = prices.trajectory + prices.collision
        static = static_dense_descriptors(
            studies,
            prepared,
            local_output,
            layouts,
            motion_scene.local.trackers,
            motion_scene.local.poses,
            frame,
            active,
        )
        cache_features = receiver_cache_descriptors(
            policy_runtime, layouts, frame=frame, active=active, device=device
        )
        agent_geometry = causal_agent_geometry(
            motion_scene.policy.poses, frame, active, device=device
        )
        pending_denominator = max(2 * active * max(active - 1, 1) * 3, 1)
        rich = build_rich_policy_inputs(
            layouts,
            sender_features,
            previous_features,
            static,
            cache_features,
            {task: last_sent_age[task] for task in BASE_TASKS},
            agent_geometry,
            global_uncertainties,
            {task: shared_price for task in BASE_TASKS},
            active_agents=active,
            frame_fraction=frame / max(frames - 1, 1),
            previous_volume_fraction=previous_volume,
            target_retention=float(config["planning_gain_retention_target"]),
            ego_speed_mps=float(target["speed_mps"][frame]),
            command=int(target["command"][frame]),
            pending_fraction=policy_runtime.pending_deliveries / pending_denominator,
        )
        observation, candidates, keys = (rich.observation, rich.candidates, rich.keys)
        kept, task_ids, sender_ids, group_ids = candidate_identity(
            keys, device=device
        )
        peer_candidates = candidates[kept]
        actor_hidden_before = actor_hidden.detach()
        tile_logits, rate_logits, actor_hidden = actor(
            observation, peer_candidates, task_ids, sender_ids, actor_hidden
        )
        action, selections, base_logp, base_entropy = (
            channel_selection.sample_volume_selection(
                tile_logits,
                rate_logits,
                task_ids,
                sender_ids,
                group_ids,
                group_count=actor.group_count,
                deterministic=deterministic,
                entropy_mode=str(config["entropy_mode"]),
                max_rates={
                    task: float(config["max_rates"][task]) for task in BASE_TASKS
                },
            )
        )
        det_seg_ceiling, det_seg_ceiling_by_task = channel_selection.peer_all_on_bytes(
            layouts, active
        )
        rich_motion_candidates = enrich_motion_candidates(
            motion_prepared["policy"],
            last_sent_age["motion"],
            ttl=int(config["motion_max_age_frames"]),
        )
        motion_utility, motion_rates = motion_head(
            actor_hidden, rich_motion_candidates, motion_prepared["policy"].sender_ids
        )
        motion_action, motion_selections, motion_logp, motion_entropy = (
            sample_motion_selection(
                motion_utility,
                motion_rates,
                motion_prepared["policy"].sender_ids,
                motion_prepared["policy"].group_ids,
                deterministic=deterministic,
            )
        )
        actor_hidden = actor_hidden.detach()
        for task_id, task in enumerate(BASE_TASKS):
            for rate_index in action.rate_indices[task_id].tolist():
                requested_rate_counts[task][
                    str(channel_selection.RATES[int(rate_index)])
                ] += 1
        for rate_index in motion_action.rate_indices.tolist():
            requested_rate_counts["motion"][
                str(config["motion_rates"][int(rate_index)])
            ] += 1
        selections = channel_selection.project_global_volume_cap(
            layouts,
            selections,
            tile_logits,
            task_ids,
            sender_ids,
            group_ids,
            active=active,
            cap_fraction=float(config["global_volume_cap"]),
        )
        if rules is not None:
            selections = rules.filter(
                frame,
                observation,
                peer_candidates,
                selections,
                tile_logits,
                task_ids,
                sender_ids,
                group_ids,
                active,
                (
                    motion_utility,
                    motion_rates,
                    motion_prepared["policy"].sender_ids,
                    motion_selections,
                ),
            )
        used_det_seg, used_by_task = channel_selection.peer_selected_bytes(
            layouts, selections, active_agents=active
        )
        charged = 0
        full = torch.ones((active, GROUP_COUNT), dtype=torch.bool, device=device)
        for task in BASE_TASKS:
            charged += channel_selection.broadcast_peers(
                policy_runtime,
                task,
                sender_features[task],
                selections[task],
                frame=frame,
                active=active,
                arrival=arrival,
            )
            channel_selection.broadcast_peers(
                all_on_runtime,
                task,
                sender_features[task],
                full,
                frame=frame,
                active=active,
                arrival=arrival,
            )
        if charged != used_det_seg:
            raise RuntimeError("detection/segmentation byte accounting changed")
        full_motion = torch.ones((active, GROUP_COUNT), dtype=torch.bool, device=device)
        motion_all_on = motion_scene.all_on.predict(
            motion_prepared["all_on"], full_motion
        )
        motion_policy = motion_scene.policy.predict(
            motion_prepared["policy"], motion_selections
        )
        motion_ceiling = int(motion_all_on.selected_bytes)
        ceiling = det_seg_ceiling + motion_ceiling
        motion_used = int(motion_policy.selected_bytes)
        used = used_det_seg + motion_used
        compact = {
            "local": compact_features(
                local_output, None, frame=frame, active=active, device=device
            ),
            "all_on": compact_features(
                all_on_output, all_on_runtime, frame=frame, active=active, device=device
            ),
            "policy": compact_features(
                policy_output, policy_runtime, frame=frame, active=active, device=device
            ),
        }
        zero_motion = compact["local"].new_zeros((8, 32, 32))
        motion_values = {
            "local": (zero_motion, False),
            "all_on": (motion_all_on.feature, motion_all_on.enabled),
            "policy": (motion_policy.feature, motion_policy.enabled),
        }
        values_for_frame = {}
        for kind in compact:
            mask = (
                compact[kind].new_zeros(2)
                if kind == "local"
                else base_mask(compact[kind])
            )
            prediction, ade, collision = frame_values(
                planner,
                compact[kind],
                motion_values[kind][0],
                base_mask=mask,
                motion_enabled=motion_values[kind][1],
                target=target,
                frame=frame,
            )
            predictions[kind].append(prediction.detach().cpu())
            values_for_frame[kind] = {"ade": ade, "collision": collision}
        if critic is not None and critic_hidden is not None:
            critic_hidden_before = critic_hidden.detach()
            values, critic_hidden = critic(observation, critic_hidden)
            critic_hidden = critic_hidden.detach()
            transitions.append(
                Transition(
                    observation.detach(),
                    peer_candidates.detach(),
                    task_ids.detach(),
                    sender_ids.detach(),
                    group_ids.detach(),
                    StructuredSelection(
                        action.rate_indices.detach(), action.ordered_groups.detach()
                    ),
                    rich_motion_candidates.detach(),
                    motion_prepared["policy"].sender_ids.detach(),
                    motion_prepared["policy"].group_ids.detach(),
                    MotionSpatialSelection(
                        motion_action.rate_indices.detach(),
                        motion_action.ordered_groups.detach(),
                    ),
                    (base_logp + motion_logp).detach(),
                    actor_hidden_before,
                    critic_hidden_before,
                    {key: value.detach() for (key, value) in values.items()},
                    {
                        "trajectory": -values_for_frame["policy"]["ade"] / 10.0,
                        "collision": -values_for_frame["policy"]["collision"],
                        "communication_volume": -used / max(ceiling, 1),
                    },
                )
            )
        dense_age_step = 1.0 / max(policy_runtime.max_age_frames + 1, 1)
        for task in BASE_TASKS:
            last_sent_age[task].add_(dense_age_step).clamp_(max=1.0)
            last_sent_age[task][:active][selections[task][:active]] = 0.0
        motion_age_step = 1.0 / max(int(config["motion_max_age_frames"]) + 1, 1)
        last_sent_age["motion"].add_(motion_age_step).clamp_(max=1.0)
        last_sent_age["motion"][:active][motion_selections[:active]] = 0.0
        previous_features = {
            task: value.detach() for (task, value) in sender_features.items()
        }
        previous_volume = used / max(ceiling, 1)
        volumes.append(previous_volume)
        exact_bytes.append(used)
        for task in BASE_TASKS:
            task_exact_bytes[task].append(used_by_task[task])
            task_volumes[task].append(
                used_by_task[task] / max(det_seg_ceiling_by_task[task], 1)
            )
        task_exact_bytes["motion"].append(motion_used)
        task_volumes["motion"].append(motion_used / max(motion_ceiling, 1))
        all_on_bytes += ceiling
    result = {}
    valid = target["future_valid"][:frames].cpu()
    obstacles = target["future_obstacles"][:frames].cpu()
    obstacle_valid = target["future_obstacle_valid"][:frames].cpu()
    ground_truth = target["future_trajectory"][:frames].cpu()
    for kind, values in predictions.items():
        result[kind] = planning_metrics(
            torch.cat(values), ground_truth, valid, obstacles, obstacle_valid
        )
    result["mean_fraction_of_all_on_volume"] = float(np.mean(volumes))
    result["mean_requested_fraction_of_all_on_volume"] = result[
        "mean_fraction_of_all_on_volume"
    ]
    result["mean_exact_bytes_per_frame"] = float(np.mean(exact_bytes))
    result["per_task"] = {
        task: {
            "mean_exact_bytes_per_frame": float(np.mean(task_exact_bytes[task])),
            "mean_fraction_of_task_all_on_volume": float(np.mean(task_volumes[task])),
            "mean_requested_fraction_of_task_all_on_volume": float(
                np.mean(task_volumes[task])
            ),
        }
        for task in TASKS
    }
    result["requested_rate_counts"] = requested_rate_counts
    result["tracker_diagnostics"] = {
        kind: runtime.diagnostics() for (kind, runtime) in motion_scene.runtimes.items()
    }
    result["scene"] = scene
    result["transmitted_bytes"] = sum(exact_bytes)
    result["all_on_bytes"] = all_on_bytes
    return (result, transitions)


def aggregate_scene_reports(reports: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    result = {
        kind: {
            metric: float(np.mean([report[kind][metric] for report in reports]))
            for metric in ("ade", "l2_1s", "l2_2s", "l2_3s", "collision_rate")
        }
        for kind in ("local", "all_on", "policy")
    }
    for metric in (
        "mean_fraction_of_all_on_volume",
        "mean_requested_fraction_of_all_on_volume",
        "mean_exact_bytes_per_frame",
    ):
        result[metric] = float(np.mean([report[metric] for report in reports]))
    result["per_task"] = {
        task: {
            metric: float(
                np.mean([report["per_task"][task][metric] for report in reports])
            )
            for metric in (
                "mean_exact_bytes_per_frame",
                "mean_fraction_of_task_all_on_volume",
                "mean_requested_fraction_of_task_all_on_volume",
            )
        }
        for task in TASKS
    }
    result["requested_rate_counts"] = {
        task: {
            rate: int(
                sum((report["requested_rate_counts"][task][rate] for report in reports))
            )
            for rate in reports[0]["requested_rate_counts"][task]
        }
        for task in TASKS
    }
    return result
