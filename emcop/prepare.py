import argparse
import importlib.util
import json
import math
from pathlib import Path

import numpy as np
from pyquaternion import Quaternion

from .targets import build_scene

ROOT = Path(__file__).resolve().parents[1]
VEHICLES = {
    "vehicle.car",
    "vehicle.truck",
    "vehicle.bus.rigid",
    "vehicle.bus.bendy",
    "vehicle.construction",
    "vehicle.trailer",
    "vehicle.emergency.ambulance",
    "vehicle.emergency.police",
}


def transform(pose):
    out = np.eye(4, dtype=np.float32)
    out[:3, :3] = Quaternion(pose["rotation"]).rotation_matrix
    out[:3, 3] = pose["translation"]
    return out


def scene_frames(nusc, scene):
    state = nusc.scene[scene]
    if int(state["name"].split("_")[-1]) - 1 != scene:
        raise ValueError("Scene numbering differs from V2X-Sim 2.0")
    token = state["first_sample_token"]
    frames = []
    while token:
        sample = nusc.get("sample", token)
        poses = {}
        for agent in range(1, 6):
            channel = f"LIDAR_TOP_id_{agent}"
            if channel not in sample["data"]:
                continue
            lidar = nusc.get("sample_data", sample["data"][channel])
            poses[f"lidar_pose_{agent}"] = transform(
                nusc.get("ego_pose", lidar["ego_pose_token"])
            ) @ transform(
                nusc.get("calibrated_sensor", lidar["calibrated_sensor_token"])
            )
        boxes = []
        for ann in sample["anns"]:
            record = nusc.get("sample_annotation", ann)
            if record["category_name"] in VEHICLES:
                boxes.append(
                    [*record["translation"], *record["size"], *record["rotation"]]
                )
        frames.append(
            {
                "agent_num": len(poses),
                **poses,
                "labels_1": {
                    "gt_boxes_global": np.asarray(boxes, np.float32).reshape(-1, 10)
                },
            }
        )
        token = sample["next"]
    if len(frames) != 100:
        raise ValueError(f"Expected 100 frames in scene {scene}")
    return frames


def save_metadata(data, split, scene, frames):
    target = build_scene(scene, frames)
    poses = np.zeros((100, 5, 3), np.float32)
    valid = np.zeros((100, 5), bool)
    for t, frame in enumerate(frames):
        for a in range(frame["agent_num"]):
            m = frame[f"lidar_pose_{a+1}"]
            poses[t, a] = [m[0, 3], m[1, 3], math.atan2(m[1, 0], m[0, 0])]
            valid[t, a] = True
    for kind, arrays in (
        ("targets", target),
        ("poses", dict(poses=poses, agent_valid=valid)),
    ):
        dest = data / kind / split / f"scene_{scene:03d}.npz"
        dest.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(dest, **arrays)


def main():
    p = argparse.ArgumentParser(
        description="Prepare localization, planning targets and segmentation inputs."
    )
    p.add_argument("--data", type=Path, default=ROOT / "data")
    p.add_argument("--split", choices=("train", "val", "test"), default="test")
    p.add_argument("--scene", type=int)
    args = p.parse_args()
    scenes = json.loads((ROOT / "configs/splits.json").read_text())[args.split]
    if args.scene is not None:
        if args.scene not in scenes:
            p.error("scene is not in this split")
        scenes = [args.scene]
    sdk = ROOT / "third_party/CoPerception"
    spec = importlib.util.spec_from_file_location(
        "seg_inputs", sdk / "tools/seg/create_data_seg.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    nusc = module.CoPerceptionDataset(
        version="v2.0", dataroot=str(args.data / "V2X-Sim-2.0"), verbose=False
    )
    splits = module.parse_scene_files(
        str(sdk / "coperception/utils/v2x_sim_scene_split")
    )
    seg = args.data / "V2X-Sim-seg"
    for scene in scenes:
        save_metadata(args.data, args.split, scene, scene_frames(nusc, scene))
        for agent in range(1, 6):
            folder = seg / args.split / f"agent{agent}"
            if not all(
                (folder / f"{scene}_{t}" / "0.npy").is_file() for t in range(100)
            ):
                module.create_data(nusc, agent, scene, scene + 1, splits, str(seg))
            if not all(
                (folder / f"{scene}_{t}" / "0.npy").is_file() for t in range(100)
            ):
                raise ValueError(
                    f"Incomplete segmentation inputs for scene {scene}, vehicle {agent}"
                )
        print(f"Prepared {args.split} scene {scene:03d}", flush=True)


if __name__ == "__main__":
    main()
