from __future__ import annotations

import torch


def eligible_groups(selections, logits, task_ids, sender_ids, group_ids, active):
    result = {}
    for task_id, task in enumerate(("detection", "segmentation")):
        for sender in range(1, active):
            indices = torch.nonzero(
                (task_ids == task_id) & (sender_ids == sender), as_tuple=False
            ).flatten()
            selected = [
                int(i)
                for i in indices
                if bool(selections[task][sender, int(group_ids[i])])
            ]
            selected.sort(key=lambda i: (float(logits[i]), int(group_ids[i])))
            result[task, sender] = selected
    return result


def apply_reduction(selections, eligible, group_ids, action):
    result = {name: value.clone() for (name, value) in selections.items()}
    for (task, sender), indices in eligible.items():
        count = action[("detection", "segmentation").index(task)]
        for index in indices[:count]:
            result[task][sender, int(group_ids[index])] = False
    return result
