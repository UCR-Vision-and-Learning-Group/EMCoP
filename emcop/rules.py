from collections import deque
import math

import numpy as np

from .cache_age import reusable_groups
from .group_masks import apply_reduction, eligible_groups


class UpdateSkipping:
    def __init__(self, library):
        self.library = library
        self.history = deque(maxlen=3)
        self.window = []
        self.action = (0, 0)

    def filter(
        self,
        frame,
        observation,
        candidates,
        selections,
        logits,
        task_ids,
        sender_ids,
        group_ids,
        active,
        motion,
    ):
        fields = {
            "detection_uncertainty": 6,
            "segmentation_uncertainty": 8,
            "object_confidence": 10,
            "object_speed": 12,
            "object_approach": 13,
            "occlusion_risk": 15,
            "cache_valid": 18,
            "cache_age": 19,
            "pending_fraction": 24,
            "ego_speed": 20,
            "previous_volume": 2,
        }
        state = {k: float(observation[i]) for k, i in fields.items()}
        eligible = eligible_groups(
            selections, logits, task_ids, sender_ids, group_ids, active
        )
        eligible = reusable_groups(candidates, group_ids, eligible, logits)
        for task_id, (task, prefix) in enumerate(
            (("detection", "det"), ("segmentation", "seg"))
        ):
            selected = selections[task][1:active]
            state[prefix + "_selected"] = (
                float(selected.float().mean()) if selected.numel() else 0.0
            )
            indices = [
                i
                for (name, _), groups in eligible.items()
                if name == task
                for i in groups[:3]
            ]
            if indices:
                v = candidates[indices]
                for key, value in (
                    ("weak_uncertainty", v[:, 11].max()),
                    ("weak_object_proximity", v[:, 13].max()),
                    ("weak_cache_valid", v[:, 21].min()),
                    ("weak_cache_age", v[:, 22].max()),
                    ("weak_influence", v[:, 19:21].max()),
                    ("weak_temporal", v[:, 1].abs().max()),
                ):
                    state[prefix + "_" + key] = float(value)
            entropies = []
            for sender in range(1, active):
                scores = logits[(task_ids == task_id) & (sender_ids == sender)].float()
                if scores.numel() > 1:
                    entropies.append(float(entropy(scores)))
            if entropies:
                state[prefix + "_utility_entropy"] = float(np.mean(entropies))
        utility, rates, senders, selected = motion
        peers = [int(s) for s in senders.unique().tolist() if s != 0]
        if peers:
            state.update(
                motion_selected=float(selected[peers].float().mean()),
                motion_rate_entropy=float(entropy(rates.float()).mean()),
                motion_utility_entropy=float(
                    np.mean(
                        [float(entropy(utility[senders == s].float())) for s in peers]
                    )
                ),
            )
        if 15 <= frame < 75 and frame % 5 == 0:
            current = dict(state)
            for k in set.intersection(*(set(item) for item in self.history)):
                current["past3_" + k] = float(
                    np.mean([item[k] for item in self.history])
                )
            matching = [
                r
                for r in self.library
                if all(
                    key in current and low <= current[key] <= high
                    for key, low, high in r["condition"]
                )
            ]
            self.action = (
                max(matching, key=lambda r: (r["mean_bytes_saved"], r["action"]))[
                    "action"
                ]
                if matching
                else (0, 0)
            )
        self.window.append(state)
        if len(self.window) == 5:
            keys = set.intersection(*(set(item) for item in self.window))
            self.history.append(
                {k: float(np.mean([item[k] for item in self.window])) for k in keys}
            )
            self.window.clear()
        if not 15 <= frame < 75 or not any(self.action):
            return selections
        return apply_reduction(selections, eligible, group_ids, self.action)


def entropy(scores):
    prob = scores.softmax(-1)
    return -(prob * prob.clamp_min(1e-30).log()).sum(-1) / math.log(scores.shape[-1])
