from __future__ import annotations

from emcop.metrics import FRAME_PERIOD_SECONDS
from emcop.metrics import HORIZON
from emcop.metrics import MAX_OBSTACLES
from emcop.metrics import global_to_local
from emcop.metrics import route_command
from emcop.metrics import yaw_from_matrix
from emcop.metrics import yaw_from_quaternion_wxyz
from typing import Any
import numpy as np


def build_scene(scene: int, infos: list[dict[str, Any]]) -> dict[str, np.ndarray]:
    poses = np.stack([np.asarray(item["lidar_pose_1"], np.float32) for item in infos])
    trajectory = np.zeros((100, HORIZON, 2), np.float32)
    valid = np.zeros((100, HORIZON), np.bool_)
    commands = np.ones(100, np.int64)
    speed = np.zeros(100, np.float32)
    obstacles = np.zeros((100, HORIZON, MAX_OBSTACLES, 5), np.float32)
    obstacle_valid = np.zeros((100, HORIZON, MAX_OBSTACLES), np.bool_)
    for frame in range(100):
        if frame + 1 < 100:
            speed[frame] = float(
                np.linalg.norm(poses[frame + 1, :2, 3] - poses[frame, :2, 3])
                / FRAME_PERIOD_SECONDS
            )
        elif frame:
            speed[frame] = speed[frame - 1]
        last_endpoint = np.zeros(2, np.float32)
        for offset in range(1, HORIZON + 1):
            future = frame + offset
            if future >= 100:
                break
            target = global_to_local(poses[future, :2, 3], poses[frame])
            trajectory[frame, offset - 1] = target
            valid[frame, offset - 1] = True
            last_endpoint = target
            boxes = np.asarray(infos[future]["labels_1"]["gt_boxes_global"], np.float32)
            if boxes.ndim != 2 or boxes.shape[1] != 10:
                raise RuntimeError(
                    f"scene {scene} frame {future}: invalid global boxes"
                )
            centers = global_to_local(boxes[:, :2], poses[frame])
            ego_distance = np.linalg.norm(boxes[:, :2] - poses[future, :2, 3], axis=1)
            nearby = (
                (np.abs(centers[:, 0]) <= 40.0)
                & (np.abs(centers[:, 1]) <= 40.0)
                & (ego_distance >= 3.0)
            )
            selected = np.flatnonzero(nearby)
            if len(selected) > MAX_OBSTACLES:
                order = np.argsort(np.linalg.norm(centers[selected], axis=1))
                selected = selected[order[:MAX_OBSTACLES]]
            current_yaw = yaw_from_matrix(poses[frame])
            count = len(selected)
            if count:
                obstacles[frame, offset - 1, :count, :2] = centers[selected]
                obstacles[frame, offset - 1, :count, 2:4] = boxes[selected, 3:5]
                obstacles[frame, offset - 1, :count, 4] = np.asarray(
                    [
                        yaw_from_quaternion_wxyz(boxes[index, 6:10]) - current_yaw
                        for index in selected
                    ],
                    np.float32,
                )
                obstacle_valid[frame, offset - 1, :count] = True
        commands[frame] = route_command(last_endpoint)
    return {
        "command": commands,
        "future_obstacle_valid": obstacle_valid,
        "future_obstacles": obstacles,
        "future_trajectory": trajectory,
        "future_valid": valid,
        "scene": np.asarray(scene, np.int64),
        "speed_mps": speed,
    }
