from __future__ import annotations

import math


def reusable_groups(candidates, group_ids, eligible, logits):
    result = {}
    for key, indices in eligible.items():
        kept = []
        for index in indices:
            values = candidates[index]
            coverage, worst_age = (float(values[21]), float(values[23]))
            temporal = float(values[1])
            influence = max(float(values[19]), float(values[20]))
            utility = float(logits[index])
            if (
                all(
                    (
                        math.isfinite(v)
                        for v in (coverage, worst_age, temporal, influence, utility)
                    )
                )
                and coverage >= 1.0 - 1e-06
                and (0 <= worst_age <= 2.0 / 6.0 + 1e-06)
            ):
                kept.append(
                    (
                        worst_age,
                        temporal,
                        influence,
                        utility,
                        int(group_ids[index]),
                        index,
                    )
                )
        result[key] = [item[-1] for item in sorted(kept)]
    return result
