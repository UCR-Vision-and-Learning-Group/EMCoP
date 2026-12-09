import argparse
import base64
import io
import itertools
import json
import os
from pathlib import Path

from .rule_fit import fit, matches, score

ROOT = Path(__file__).resolve().parents[1]
ACTIONS = ((2, 1), (3, 1), (4, 1), (4, 2), (5, 2), (6, 3))


def messages(rows):
    from matplotlib.figure import Figure

    features = sorted(set.union(*(set(r["state"]) for r in rows)))
    instruction = {
        "task": "Return a JSON object with a proposals array of up to 24 complementary hypotheses. For each, supply action, clauses and rationale. Use one to three clauses; each has a feature and direction (low or high). Do not fit thresholds.",
        "intervention": "An action [d,s] skips at most d detection and s segmentation groups per sender. Only groups cached at every receiver for at most two frames are eligible. Motion is not filtered. Thresholds are fitted locally.",
        "objective": "Save bytes without increasing overlap; mean ADE increase at most 0.002 m. Use only current state and completed history. Missing state does not match. Never use metrics or scene identifiers as conditions.",
        "features": features,
        "actions": ACTIONS,
        "paired_training_trials": rows,
    }
    fig = Figure(figsize=(5, 3), layout="constrained")
    ax = fig.subplots()
    ax.scatter(
        [r["bytes_saved"] / 1e6 for r in rows], [r["ade_delta"] * 1000 for r in rows]
    )
    ax.set(xlabel="Saved task-message MB", ylabel="Change in ADE (mm)")
    stream = io.BytesIO()
    fig.savefig(stream, format="png")
    image = "data:image/png;base64," + base64.b64encode(stream.getvalue()).decode(
        "ascii"
    )
    return [
        {
            "role": "system",
            "content": "Propose testable transmission rules from training trials. Return JSON only.",
        },
        {
            "role": "user",
            "content": [
                {"type": "text", "text": json.dumps(instruction, allow_nan=False)},
                {"type": "image_url", "image_url": {"url": image}},
            ],
        },
    ]


def propose(rows):
    from openai import OpenAI

    if not os.environ.get("OPENAI_API_KEY"):
        raise SystemExit("Set OPENAI_API_KEY to generate new rule proposals.")
    with OpenAI(base_url="https://api.openai.com/v1", timeout=900.0, max_retries=0) as client:
        response = client.chat.completions.create(
            model=os.environ.get("ASTRA_MODEL", "gpt-6-astra"),
            messages=messages(rows),
            reasoning_effort="high",
            max_completion_tokens=10000,
            store=False,
        )
    choice = response.choices[0]
    if choice.finish_reason != "stop" or not choice.message.content:
        raise ValueError("Incomplete Astra response")
    content = choice.message.content.strip()
    if content.startswith("```"):
        content = content.split("\n", 1)[1].rsplit("```", 1)[0]
    return json.loads(content)["proposals"]


def fit_candidates(proposals, rows, legal):
    if not isinstance(proposals, list) or len(proposals) > 24:
        raise ValueError("Expected at most 24 proposals")
    candidates = {}
    for r in proposals:
        clauses = r["clauses"]
        if (
            tuple(r["action"]) not in ACTIONS
            or not 1 <= len(clauses) <= 3
            or any(
                c["feature"] not in legal or c["direction"] not in ("low", "high")
                for c in clauses
            )
        ):
            raise ValueError("Unknown feature, direction or action in proposal")
        for k in range(1, len(clauses) + 1):
            for sub in itertools.combinations(clauses, k):
                for a in ACTIONS:
                    key = (
                        a,
                        tuple(sorted((c["feature"], c["direction"]) for c in sub)),
                    )
                    candidates.setdefault(key, sub)
    rules = {}
    for (action, _), clauses in candidates.items():
        data = [dict(r, policy="emcop") for r in rows if tuple(r["action"]) == action]
        folds = {s: i % 5 for i, s in enumerate(sorted({r["scene"] for r in data}))}
        keep = [False] * len(data)
        for fold in range(5):
            fitted = fit(
                [r for r in data if folds[r["scene"]] != fold], clauses, 0.002, 2
            )
            if fitted:
                for i, r in enumerate(data):
                    if folds[r["scene"]] == fold:
                        keep[i] = matches(fitted["condition"], r["state"])
        if not score(data, keep, 0.002)["emcop"]["passes"]:
            continue
        final = fit(data, clauses, 0.002, 3)
        if final:
            key = json.dumps([action, final["condition"]])
            rules[key] = dict(
                action=action,
                condition=final["condition"],
                mean_bytes_saved=final["scores"]["emcop"]["saved_bytes"]
                / final["support"],
            )
    return sorted(rules.values(), key=lambda r: -r["mean_bytes_saved"])


def main():
    p = argparse.ArgumentParser(
        description="Propose update-skipping rules and fit thresholds on separate training scenes."
    )
    p.add_argument("--output", type=Path, default=ROOT / "runs/rules")
    p.add_argument(
        "--proposals", type=Path, help="Fit a saved response without calling Astra."
    )
    a = p.parse_args()
    evidence = json.loads((ROOT / "configs/rule_trials.json").read_text())
    proposer = [
        r for r in evidence["trials"] if r["scene"] in evidence["proposal_scenes"]
    ]
    fitting = [
        r for r in evidence["trials"] if r["scene"] in evidence["fitting_scenes"]
    ]
    proposals = (
        json.loads(a.proposals.read_text()) if a.proposals else propose(proposer)
    )
    a.output.mkdir(parents=True, exist_ok=True)
    (a.output / "proposals.json").write_text(json.dumps(proposals, indent=2) + "\n")
    legal = set.union(*(set(r["state"]) for r in proposer))
    rules = fit_candidates(proposals, fitting, legal)
    (a.output / "candidates.json").write_text(
        json.dumps(rules, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    main()
