import argparse
import json
import os
import random
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from .actor import StructuredPlanningActor
from .channel_selection import channel_layouts
from .checkpoints import load_state, resolve_checkpoints
from .constraints import (
    ConstraintPrices,
    condition_limits,
    load_target,
    selection_score,
)
from .dimensions import DENSE_CANDIDATE_DIM, GROUP_COUNT, OBSERVATION_DIM
from .motion_head import MotionSpatialHead
from .motion_model_io import load_cmp_model
from .motion_scene import CorrectedMotionScene
from .planner import load_three_task_planner
from .rollout import aggregate_scene_reports, ppo_update, rollout_scene
from .rules import UpdateSkipping
from .perception import scene_indices
from .scene import RecurrentMultiHeadCritic, build_studies
from .tracking import TrackedMotionRuntime

ROOT = Path(__file__).resolve().parents[1]


def read(path):
    return json.loads(path.read_text())


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def save_policy(path, checkpoint):
    tmp = path.with_suffix(".tmp")
    torch.save(checkpoint, tmp)
    tmp.replace(path)


def load_policy(path, config):
    if path.suffix != ".safetensors":
        return torch.load(path, map_location="cpu", weights_only=True)
    return {
        "actor": load_state(path, "policy.actor"),
        "motion_head": load_state(path, "policy.motion_head"),
        "prices": config["prices"],
    }


class MotionStore:
    def __init__(self, data, model, device):
        self.data, self.model, self.device = data, model, device

    def scene(self, split, scene, *, delay_frames, max_age_frames):
        with np.load(
            self.data / "poses" / split / f"scene_{scene:03d}.npz", allow_pickle=False
        ) as f:
            poses, valid = f["poses"], f["agent_valid"]

        def tracker():
            return TrackedMotionRuntime(
                self.model,
                poses,
                valid,
                cmp_release_root=ROOT / "third_party/CMP",
                device=self.device,
                delay_frames=delay_frames,
                max_age_frames=max_age_frames,
                association_gate_m=4.0,
                detection_score_threshold=0.01,
            )

        return CorrectedMotionScene(tracker(), tracker(), tracker())


def initialize(device):
    actor = StructuredPlanningActor(
        OBSERVATION_DIM, DENSE_CANDIDATE_DIM, group_count=GROUP_COUNT
    ).to(device)
    critic = RecurrentMultiHeadCritic(
        OBSERVATION_DIM, ("trajectory", "collision"), hidden_dim=256
    ).to(device)
    head = MotionSpatialHead().to(device)
    return actor, critic, head


def load_split(data, checkpoints, device, layouts, split, scenes):
    studies = build_studies(
        SimpleNamespace(
            det_dataset_root=data / "V2X-Sim-det",
            seg_dataset_root=data / "V2X-Sim-seg",
            det_checkpoint=checkpoints["detection"],
            seg_checkpoint=checkpoints["segmentation"],
            split=split,
            device=device,
        ),
        layouts,
    )
    maps = {task: scene_indices(study.dataset) for task, study in studies.items()}
    for mapping in maps.values():
        if any(len(mapping.get(scene, [])) != 100 for scene in scenes):
            raise ValueError(
                f"Missing or incomplete {split} scenes; run the data preparation step."
            )
    return studies, maps


def train_policy(actor, head, critic, splits, replay, cfg, seed, output):
    opt = torch.optim.Adam(
        [*actor.parameters(), *head.parameters()], lr=cfg["learning_rate"]
    )
    value_opt = torch.optim.Adam(critic.parameters(), lr=cfg["learning_rate"])
    prices = ConstraintPrices(
        cfg["initial_shadow_price"],
        cfg["initial_shadow_price"],
        cfg["shadow_price_learning_rate"],
    )
    sampler = random.Random(seed)
    best_score, stale = float("inf"), 0
    for update in range(1, cfg["updates"] + 1):
        actor.train()
        head.train()
        critic.train()
        scene = sampler.choice(splits["train"])
        report, transitions = replay("train", scene, prices)
        error, overlap = condition_limits(
            report["local"],
            report["all_on"],
            cfg["planning_gain_retention_target"],
            cfg["collision_rate_margin"],
        )
        prices.update(
            trajectory_error=report["policy"]["ade"],
            trajectory_limit=error,
            collision=report["policy"]["collision_rate"],
            collision_limit=overlap,
        )
        ppo_update(actor, head, critic, opt, value_opt, transitions, prices, config=cfg)
        checkpoint = {
            "actor": actor.state_dict(),
            "motion_head": head.state_dict(),
            "prices": prices.as_dict(),
            "update": update,
            "seed": seed,
        }
        save_policy(output / "latest_policy.pt", checkpoint)
        print(
            f"Update {update}/{cfg['updates']} scene {scene:03d}: {report['policy']['ade']:.4f} m",
            flush=True,
        )
        if update < cfg["minimum_updates"] or update % cfg["evaluation_interval"]:
            continue

        actor.eval()
        head.eval()
        with torch.inference_mode():
            reports = [replay("val", s, prices)[0] for s in splits["val"]]
        metrics = aggregate_scene_reports(reports)
        score = selection_score(metrics, cfg)
        improved = score < best_score - cfg["minimum_selection_improvement"]
        directory = output / "validation" / f"update_{update:05d}"
        directory.mkdir(parents=True, exist_ok=True)
        save_policy(directory / "policy.pt", checkpoint)
        if improved:
            best_score, stale = score, 0
            save_policy(output / "policy.pt", checkpoint)
        else:
            stale += 1
        write(
            directory / "metrics.json",
            dict(
                metrics,
                score=score,
                improved=improved,
                evaluations_without_improvement=stale,
            ),
        )
        print(
            f"Validation at update {update}: score={score:.6f}, checks without improvement={stale}",
            flush=True,
        )
        if stale >= cfg["patience_evaluations"]:
            break


def summarize(reports):
    means = {
        k: np.mean([r[k]["ade"] for r in reports]).item()
        for k in ("local", "all_on", "policy")
    }
    gap = means["local"] - means["all_on"]
    return {
        "ade_m": means["policy"],
        "local_ade_m": means["local"],
        "all_on_ade_m": means["all_on"],
        "retained_gain_percent": (
            100 * (means["local"] - means["policy"]) / gap if gap > 0 else None
        ),
        "volume_percent": 100
        * sum(r["transmitted_bytes"] for r in reports)
        / sum(r["all_on_bytes"] for r in reports),
        "predicted_overlap_percent": 100
        * np.mean([r["policy"]["collision_rate"] for r in reports]).item(),
    }


def main():
    p = argparse.ArgumentParser(description="Train or evaluate EMCoP on V2X-Sim.")
    sub = p.add_subparsers(dest="mode", required=True)
    train = sub.add_parser("train")
    test = sub.add_parser("evaluate")
    for parser in (train, test):
        parser.add_argument("--data", type=Path, default=ROOT / "data")
        parser.add_argument("--device", default="cuda")
    train.add_argument("--output", type=Path, default=ROOT / "runs/train")
    test.add_argument("--output", type=Path, default=ROOT / "runs/test")
    test.add_argument(
        "--scene", type=int, help="Evaluate one scene from the selected split."
    )
    test.add_argument("--split", choices=("val", "test"), default="test")
    test.add_argument("--policy", type=Path, help="Use a local policy checkpoint.")
    rule_source = test.add_mutually_exclusive_group()
    rule_source.add_argument("--rules", type=Path, help="Use a custom rule library.")
    rule_source.add_argument(
        "--policy-only",
        action="store_true",
        help="Run the policy without update skipping.",
    )
    args = p.parse_args()
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True)
    device = torch.device(args.device)
    training = args.mode == "train"
    if training and any(
        (args.output / name).exists()
        for name in ("policy.pt", "latest_policy.pt", "validation")
    ):
        p.error("Training output already exists; choose a new --output directory.")
    split = "train" if training else args.split
    splits = read(ROOT / "configs/splits.json")
    scenes = splits[split]
    if not training and args.scene is not None:
        if args.scene not in scenes:
            p.error(f"official {split} scenes: {scenes}")
        scenes = [args.scene]
    cfg = read(ROOT / "configs/policy.json")
    checkpoints, model_config = resolve_checkpoints(
        include_policy=not training and args.policy is None,
        include_rules=not training and not args.policy_only and args.rules is None,
    )
    layouts = channel_layouts()
    datasets = {
        split: load_split(args.data, checkpoints, device, layouts, split, scenes)
    }
    if training:
        datasets["val"] = load_split(
            args.data, checkpoints, device, layouts, "val", splits["val"]
        )
    planner = load_three_task_planner(
        checkpoints["planner"], model_config["planner"], device
    ).requires_grad_(False)
    seed = random.SystemRandom().getrandbits(32) if training else cfg["evaluation_seed"]
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    actor, critic, head = initialize(device)
    motion = load_cmp_model(
        checkpoints["motion"], model_config["motion"], device
    ).requires_grad_(False)
    store = MotionStore(args.data, motion, device)
    library = None
    args.output.mkdir(parents=True, exist_ok=True)

    def replay(split, scene, prices):
        studies, maps = datasets[split]
        target = load_target(
            args.data / "targets" / split / f"scene_{scene:03d}.npz", device
        )
        learning = split == "train"
        with torch.inference_mode(not learning):
            return rollout_scene(
                actor=actor,
                motion_head=head,
                critic=critic if learning else None,
                planner=planner,
                studies=studies,
                maps=maps,
                layouts=layouts,
                target=target,
                motion_store=store,
                split=split,
                scene=scene,
                frames=85,
                seed=seed,
                prices=prices,
                config=cfg,
                deterministic=not learning,
                device=device,
                rules=UpdateSkipping(library) if library else None,
            )

    if training:
        train_policy(actor, head, critic, splits, replay, cfg, seed, args.output)
        return

    saved = load_policy(args.policy or checkpoints["policy"], model_config["policy"])
    actor.load_state_dict(saved["actor"])
    head.load_state_dict(saved["motion_head"])
    actor.eval()
    head.eval()
    prices = ConstraintPrices(**saved["prices"])
    if not args.policy_only:
        library = read(args.rules or checkpoints["rules"])
    reports = []
    for step, scene in enumerate(scenes, 1):
        report, _ = replay(split, scene, prices)
        reports.append(report)
        write(args.output / f"scene_{scene:03d}.json", report)
        print(
            f"{step}/{len(scenes)} scene {scene:03d}: {report['policy']['ade']:.4f} m",
            flush=True,
        )
    result = summarize(reports)
    write(args.output / "metrics.json", result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
