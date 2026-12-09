from __future__ import annotations

import itertools
import math
import numpy as np


def matches(condition, state):
    return all(
        (
            name in state
            and math.isfinite(state[name])
            and (low <= state[name] <= high)
            for (name, low, high) in condition
        )
    )


def score(rows, mask, epsilon, minimum=3):
    scores = {}
    for policy in sorted({r["policy"] for r in rows}):
        selected = [
            r for (r, keep) in zip(rows, mask) if keep and r["policy"] == policy
        ]
        if len({r["scene"] for r in selected}) != len(selected):
            raise RuntimeError(
                "a scene must contribute only one paired outcome per policy"
            )
        n = len(selected)
        delta = np.array([r["ade_delta"] for r in selected], dtype=np.float64)
        mean = float(delta.mean()) if n else None
        jackknife = float(((delta.sum() - delta) / (n - 1)).max()) if n > 1 else mean
        worst = float(delta.max()) if n else None
        collision = max((r["overlap_delta"] for r in selected), default=None)
        saved = sum((r["bytes_saved"] for r in selected))
        finite = all(
            (
                math.isfinite(r[k])
                for r in selected
                for k in ("ade_delta", "overlap_delta", "bytes_saved")
            )
        )
        passes = (
            finite
            and n >= minimum
            and (saved > 0)
            and (collision <= 1e-10)
            and (mean <= epsilon + 1e-12)
            and (jackknife <= epsilon + 1e-12)
            and (worst <= max(0.002, 4 * epsilon) + 1e-12)
        )
        scores[policy] = dict(
            support=n,
            scenes=sorted((r["scene"] for r in selected)),
            mean_ade_delta=mean,
            leave_one_scene_out_max_mean=jackknife,
            worst_ade_delta=worst,
            worst_collision_delta=collision,
            saved_bytes=saved,
            passes=bool(passes),
        )
    return scores


def fit(rows, clauses, epsilon, minimum):
    grids, bounds = ([], [])
    for clause in clauses:
        values = [
            r["state"][clause["feature"]]
            for r in rows
            if clause["feature"] in r["state"]
            and math.isfinite(r["state"][clause["feature"]])
        ]
        if not values:
            return None
        grids.append(
            sorted(set(np.quantile(values, (0.1, 0.25, 0.5, 0.75, 0.9)).tolist()))
        )
        bounds.append((min(values), max(values)))
    best = None
    for thresholds in itertools.product(*grids):
        condition = [
            (
                c["feature"],
                low if c["direction"] == "low" else t,
                t if c["direction"] == "low" else high,
            )
            for (c, t, (low, high)) in zip(clauses, thresholds, bounds)
        ]
        mask = [matches(condition, r["state"]) for r in rows]
        if not sum(mask) or sum(mask) > 0.8 * len(rows):
            continue
        scores = score(rows, mask, epsilon, minimum)
        if not all((s["passes"] for s in scores.values())):
            continue
        value = (
            min((s["saved_bytes"] for s in scores.values())),
            sum((s["saved_bytes"] for s in scores.values())),
        )
        if best is None or value > best["value"]:
            best = dict(
                value=value, condition=condition, scores=scores, support=sum(mask)
            )
    return best
