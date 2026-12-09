from __future__ import annotations

from dataclasses import dataclass
from emcop.history_delay import delayed_inputs
from emcop.messages import MOTION_GROUP_COUNT
from emcop.metrics import global_to_local
from emcop.motion_config import CMP_UPSTREAM_COMMIT
from emcop.motion_config import HISTORY_FRAMES
from emcop.motion_config import MAX_AGENTS
from emcop.motion_coordinates import HISTORY_INPUT_DIM
from emcop.motion_coordinates import SOURCE_META_DIM
from emcop.motion_coordinates import rotate
from emcop.motion_model_io import pose_matrix
from emcop.motion_records import MotionPolicyResult
from emcop.motion_records import MotionPreparedFrame
from emcop.motion_records import _StalePrediction
from emcop.motion_records import _rasterize
from emcop.motion_records import _trajectory_to_global
from emcop.motion_records import selected_motion_bytes
from emcop.motion_records import spatial_group
from emcop.tracker_config import TRACKER_BACKEND
from pathlib import Path
from scipy.optimize import linear_sum_assignment
from types import SimpleNamespace
from typing import Any
from typing import Mapping
import contextlib
import io
import math
import numpy as np
import sys
import torch


@dataclass(frozen=True)
class Detection:
    center: np.ndarray
    size: np.ndarray
    heading: float
    confidence: float


@dataclass(frozen=True)
class TrackState:
    track_id: int
    center: np.ndarray
    size: np.ndarray
    heading: float
    confidence: float


def _globalize(corners: np.ndarray, pose: np.ndarray) -> Detection:
    value = np.asarray(corners, dtype=np.float32).reshape(4, 2)
    center_local = value.mean(axis=0)
    edge_a = value[1] - value[0]
    edge_b = value[2] - value[1]
    length = float(max(np.linalg.norm(edge_a), np.linalg.norm(edge_b), 0.1))
    width = float(max(min(np.linalg.norm(edge_a), np.linalg.norm(edge_b)), 0.1))
    direction = edge_a if np.linalg.norm(edge_a) >= np.linalg.norm(edge_b) else edge_b
    local_heading = math.atan2(float(direction[1]), float(direction[0]))
    yaw = float(pose[2])
    center_global = rotate(center_local[None], yaw)[0] + pose[:2]
    return Detection(
        center_global.astype(np.float32),
        np.asarray((length, width), np.float32),
        local_heading + yaw,
        0.0,
    )


@torch.inference_mode()
def decode_detections(
    study: Any,
    prepared: tuple[Any, ...],
    output: Mapping[str, torch.Tensor],
    poses: np.ndarray,
    *,
    minimum_score: float,
) -> list[list[Detection]]:
    from coperception.utils.detection_util import apply_nms_det

    _entries, data, _trans, _sensors, active, _encoding = prepared
    decoded: list[list[Detection]] = []
    for receiver in range(active):
        with contextlib.redirect_stdout(io.StringIO()):
            selected = apply_nms_det(
                output["loc"][receiver : receiver + 1],
                output["cls"][receiver : receiver + 1],
                data["anchors"][receiver : receiver + 1],
                study.config.code_type,
                study.config,
                None,
            )
        receiver_values: list[Detection] = []
        predictions = selected[0]
        if predictions and predictions[0]:
            prediction = predictions[0][0]
            corners = np.asarray(prediction["pred"], dtype=np.float32)
            scores = np.asarray(prediction["score"], dtype=np.float32).reshape(-1)
            if corners.ndim == 4:
                corners = corners[:, 0]
            for box, score in zip(corners, scores):
                if float(score) < minimum_score:
                    continue
                value = _globalize(box, poses[receiver])
                receiver_values.append(
                    Detection(value.center, value.size, value.heading, float(score))
                )
        decoded.append(receiver_values)
    return decoded


def _load_ab3dmot(release_root: Path):
    import subprocess

    commit = subprocess.check_output(
        ["git", "-C", str(release_root), "rev-parse", "HEAD"], text=True
    ).strip()
    if commit != CMP_UPSTREAM_COMMIT:
        raise RuntimeError(f"unexpected CMP tracker source commit: {commit}")
    root = Path(release_root) / "AB3Dmot"
    for path in (root, root / "Xinshuo_PyToolbox"):
        if str(path) not in sys.path:
            sys.path.insert(0, str(path))
    from AB3DMOT_libs.model import AB3DMOT

    return AB3DMOT


class AB3ReceiverTracker:

    def __init__(self, release_root: Path, receiver: int) -> None:
        tracker_class = _load_ab3dmot(release_root)
        self._log = io.StringIO()
        config = SimpleNamespace(
            dataset="opv2v",
            score_threshold=-10000,
            num_hypo=1,
            ego_com=False,
            vis=False,
            affi_pro=False,
        )
        self.tracker = tracker_class(
            config,
            "Car",
            calib=None,
            oxts=None,
            img_dir=None,
            vis_dir=None,
            hw={"image": (1, 1), "lidar": (1, 1)},
            log=self._log,
            ID_init=receiver * 1000000 + 1,
        )
        self.receiver = int(receiver)
        self.current: dict[int, TrackState] = {}
        self.history: dict[int, dict[int, TrackState]] = {}

    def update(self, frame: int, detections: list[Detection]) -> None:
        count = len(detections)
        dets = np.zeros((count, 7), np.float32)
        info = np.zeros((count, 7), np.float32)
        cav_ids = np.full(count, self.receiver, np.int64)
        for index, value in enumerate(detections):
            dets[index] = (
                1.5,
                value.size[1],
                value.size[0],
                value.center[0],
                0.0,
                value.center[1],
                value.heading,
            )
            half = value.size / 2.0
            info[index] = (
                value.heading,
                2.0,
                value.center[0] - half[0],
                value.center[1] - half[1],
                value.center[0] + half[0],
                value.center[1] + half[1],
                value.confidence,
            )
        payload = {"dets": dets, "info": info, "cav_id": cav_ids}
        with contextlib.redirect_stdout(io.StringIO()):
            result, _affinity = self.tracker.track(
                payload, frame, f"transfer_{self.receiver}"
            )
        current: dict[int, TrackState] = {}
        for row in np.asarray(result[0]):
            track_id = int(row[7])
            state = TrackState(
                track_id=track_id,
                center=np.asarray((row[3], row[5]), np.float32),
                size=np.asarray((row[2], row[1]), np.float32),
                heading=float(row[6]),
                confidence=float(row[-2]),
            )
            current[track_id] = state
            self.history.setdefault(track_id, {})[int(frame)] = state
        self.current = current

    def history_rows(
        self,
        track_id: int,
        frame: int,
        reference_center: np.ndarray,
        reference_heading: float,
    ) -> np.ndarray:
        rows = np.zeros((HISTORY_FRAMES, HISTORY_INPUT_DIM), np.float32)
        start = frame - HISTORY_FRAMES + 1
        observed = self.history.get(int(track_id), {})
        positions: dict[int, np.ndarray] = {}
        for destination, source_frame in enumerate(range(start, frame + 1)):
            state = observed.get(source_frame)
            if state is None:
                continue
            position = rotate(
                (state.center - reference_center)[None], -reference_heading
            )[0]
            positions[destination] = position
            rows[destination, 0:2] = position
            rows[destination, 4] = state.size[0] / 10.0
            rows[destination, 5] = state.size[1] / 5.0
            relative_heading = state.heading - reference_heading
            rows[destination, 6:8] = (
                math.sin(relative_heading),
                math.cos(relative_heading),
            )
            rows[destination, 8] = 1.0
            rows[destination, 9] = -1.0 + destination / max(1, HISTORY_FRAMES - 1)
        for destination in range(1, HISTORY_FRAMES):
            if destination in positions and destination - 1 in positions:
                rows[destination, 2:4] = (
                    positions[destination] - positions[destination - 1]
                ) / 0.2
        valid = np.flatnonzero(rows[:, 8] > 0)
        if len(valid):
            rows[:, 10] = (HISTORY_FRAMES - 1 - int(valid[-1])) / max(
                1, HISTORY_FRAMES - 1
            )
        return rows


@dataclass
class _Cluster:
    sources: dict[int, TrackState]

    @property
    def reference(self) -> TrackState:
        sender = 0 if 0 in self.sources else min(self.sources)
        return self.sources[sender]

    @property
    def object_id(self) -> int:
        sender = 0 if 0 in self.sources else min(self.sources)
        return int(sender) << 48 | int(self.sources[sender].track_id)


def _clusters(
    trackers: list[AB3ReceiverTracker], active: int, gate_m: float
) -> list[_Cluster]:
    clusters = [_Cluster({0: value}) for value in trackers[0].current.values()]
    for sender in range(1, active):
        tracks = list(trackers[sender].current.values())
        if not tracks:
            continue
        if clusters:
            costs = np.asarray(
                [
                    [
                        np.linalg.norm(track.center - cluster.reference.center)
                        for cluster in clusters
                    ]
                    for track in tracks
                ],
                np.float32,
            )
            rows, columns = linear_sum_assignment(costs)
            matched: set[int] = set()
            for row, column in zip(rows.tolist(), columns.tolist()):
                if (
                    float(costs[row, column]) <= gate_m
                    and sender not in clusters[column].sources
                ):
                    clusters[column].sources[sender] = tracks[row]
                    matched.add(row)
            clusters.extend(
                (
                    _Cluster({sender: track})
                    for (index, track) in enumerate(tracks)
                    if index not in matched
                )
            )
        else:
            clusters.extend((_Cluster({sender: track}) for track in tracks))
    return clusters


class TrackedMotionRuntime:

    def __init__(
        self,
        model: torch.nn.Module,
        poses: np.ndarray,
        agent_valid: np.ndarray,
        *,
        cmp_release_root: Path,
        device: torch.device,
        delay_frames: int,
        max_age_frames: int,
        association_gate_m: float,
        detection_score_threshold: float,
    ) -> None:
        self.model = model
        self.poses = np.asarray(poses, np.float32)
        self.agent_valid = np.asarray(agent_valid, bool)
        self.device = device
        self.delay_frames = int(delay_frames)
        self.max_age_frames = int(max_age_frames)
        self.association_gate_m = float(association_gate_m)
        self.detection_score_threshold = float(detection_score_threshold)
        self.trackers = [
            AB3ReceiverTracker(cmp_release_root, receiver)
            for receiver in range(MAX_AGENTS)
        ]
        self.previous_selection = np.zeros((MAX_AGENTS, MOTION_GROUP_COUNT), bool)
        self.stale: dict[int, _StalePrediction] = {}
        self.decoded_detections = 0
        self.track_outputs = 0

    def update(
        self,
        frame: int,
        active: int,
        study: Any,
        prepared: tuple[Any, ...],
        output: Mapping[str, torch.Tensor],
    ) -> None:
        expected = np.zeros(MAX_AGENTS, bool)
        expected[:active] = True
        if not np.array_equal(self.agent_valid[frame], expected):
            raise RuntimeError("pose cache and perception active-agent rosters differ")
        detections = decode_detections(
            study,
            prepared,
            output,
            self.poses[frame],
            minimum_score=self.detection_score_threshold,
        )
        self.decoded_detections += sum((len(value) for value in detections))
        for receiver in range(active):
            self.trackers[receiver].update(frame, detections[receiver])
            self.track_outputs += len(self.trackers[receiver].current)

    def prepare(self, frame: int, active: int) -> MotionPreparedFrame:
        values = []
        ego_pose = pose_matrix(self.poses[frame, 0])
        for cluster in _clusters(self.trackers, active, self.association_gate_m):
            reference = cluster.reference
            local = global_to_local(reference.center[None], ego_pose)[0]
            distance = float(np.linalg.norm(local))
            if 3.0 <= distance <= 60.0:
                values.append((cluster, local))
        count = len(values)
        history = np.zeros(
            (count, MAX_AGENTS, HISTORY_FRAMES, HISTORY_INPUT_DIM), np.float32
        )
        metadata = np.zeros((count, MAX_AGENTS, SOURCE_META_DIM), np.float32)
        mask = np.zeros((count, MAX_AGENTS), bool)
        ids = np.zeros(count, np.int64)
        current = np.zeros((count, 2), np.float32)
        sizes = np.zeros((count, 2), np.float32)
        headings = np.zeros(count, np.float32)
        local_positions = np.zeros((count, 2), np.float32)
        for index, (cluster, local) in enumerate(values):
            reference = cluster.reference
            ids[index] = cluster.object_id
            current[index] = reference.center
            sizes[index] = reference.size
            headings[index] = reference.heading
            local_positions[index] = local
            for sender, state in cluster.sources.items():
                history[index, sender] = self.trackers[sender].history_rows(
                    state.track_id, frame, reference.center, reference.heading
                )
                mask[index, sender] = history[index, sender, -1, 8] > 0
                sensor = (
                    rotate(
                        (self.poses[frame, sender, :2] - reference.center)[None],
                        -reference.heading,
                    )[0]
                    / 40.0
                )
                source_heading = float(self.poses[frame, sender, 2]) - reference.heading
                metadata[index, sender] = (
                    sensor[0],
                    sensor[1],
                    math.sin(source_heading),
                    math.cos(source_heading),
                    float(sender == 0),
                    float(history[index, sender, :, 8].mean()),
                )
        tiles = spatial_group(local_positions) if count else np.zeros(0, np.int64)
        candidate_rows: list[list[float]] = []
        sender_ids: list[int] = []
        group_ids: list[int] = []
        for sender in range(1, active):
            visible = mask[:, sender]
            sender_total = max(1, int(visible.sum()))
            for group in range(MOTION_GROUP_COUNT):
                selected = visible & (tiles == group)
                selected_count = int(selected.sum())
                if selected_count:
                    chosen_history = history[selected, sender]
                    speed = np.linalg.norm(chosen_history[:, -1, 2:4], axis=1)
                    valid_fraction = chosen_history[:, :, 8].mean(axis=1)
                    chosen_distance = np.linalg.norm(local_positions[selected], axis=1)
                    sensor_distance = np.linalg.norm(
                        metadata[selected, sender, :2], axis=1
                    )
                    mean_distance = float(chosen_distance.mean() / 60.0)
                    min_distance = float(chosen_distance.min() / 60.0)
                    mean_speed = float(np.clip(speed.mean() / 20.0, 0.0, 1.0))
                    mean_valid = float(valid_fraction.mean())
                    mean_sensor = float(np.clip(sensor_distance.mean(), 0.0, 2.0) / 2.0)
                else:
                    mean_distance = min_distance = mean_speed = mean_valid = (
                        mean_sensor
                    ) = 0.0
                row, column = divmod(group, 4)
                candidate_rows.append(
                    [
                        (row - 1.5) / 1.5,
                        (column - 1.5) / 1.5,
                        sender / max(1, MAX_AGENTS - 1),
                        frame / 84.0,
                        min(selected_count / 16.0, 1.0),
                        selected_count / sender_total,
                        mean_distance,
                        min_distance,
                        mean_speed,
                        mean_valid,
                        mean_sensor,
                        float(self.previous_selection[sender, group]),
                    ]
                )
                sender_ids.append(sender)
                group_ids.append(group)
        full_mask = torch.from_numpy(mask).to(self.device).bool()
        tile_ids = torch.from_numpy(tiles).to(self.device).long()
        full_selection = torch.ones(
            (active, MOTION_GROUP_COUNT), dtype=torch.bool, device=self.device
        )
        all_on_bytes, _ = selected_motion_bytes(full_mask, tile_ids, full_selection)
        zero = torch.zeros((8, 32, 32), device=self.device)
        return MotionPreparedFrame(
            frame=frame,
            object_indices=np.arange(count, dtype=np.int64),
            object_ids=ids,
            history=torch.from_numpy(history).to(self.device),
            metadata=torch.from_numpy(metadata).to(self.device),
            full_mask=full_mask,
            tile_ids=tile_ids,
            current_global=current,
            sizes=sizes,
            headings=headings,
            ego_pose=ego_pose,
            candidates=torch.tensor(
                candidate_rows, dtype=torch.float32, device=self.device
            ),
            sender_ids=torch.tensor(sender_ids, dtype=torch.long, device=self.device),
            group_ids=torch.tensor(group_ids, dtype=torch.long, device=self.device),
            local_feature=zero,
            delayed_all_on_feature=zero,
            all_on_bytes=all_on_bytes,
        )

    @torch.inference_mode()
    def predict(
        self, prepared: MotionPreparedFrame, selections: torch.Tensor
    ) -> MotionPolicyResult:
        selected_bytes, selected_records = selected_motion_bytes(
            prepared.full_mask, prepared.tile_ids, selections
        )
        count = len(prepared.object_indices)
        if count:
            selected_group = torch.zeros_like(prepared.full_mask)
            selected_group[:, : len(selections)] = selections[:, prepared.tile_ids].T
            policy_mask = prepared.full_mask & selected_group
            policy_mask[:, 0] = prepared.full_mask[:, 0]
            peer_current = policy_mask[:, 1:].any(dim=1)
            history, metadata = delayed_inputs(
                prepared.history, prepared.metadata, self.delay_frames
            )
            output = self.model(history, metadata, policy_mask, aggregate=True)
            choice = output["scores"].argmax(dim=1)
            row = torch.arange(count, device=self.device)
            trajectories = output["trajectories"][row, choice].cpu().numpy()
            confidence = (
                torch.softmax(output["scores"], dim=1).amax(dim=1).cpu().numpy()
            )
            available = output["available"].cpu().numpy().astype(bool)
            peer_current_np = peer_current.cpu().numpy().astype(bool)
        else:
            trajectories = np.zeros((0, 25, 2), np.float32)
            confidence = np.zeros(0, np.float32)
            available = peer_current_np = np.zeros(0, bool)
        records: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray, float]] = {}
        fresh_peer_ids: set[int] = set()
        for position, object_id in enumerate(prepared.object_ids.tolist()):
            if not available[position]:
                continue
            future_global = _trajectory_to_global(
                trajectories[position],
                prepared.current_global[position],
                float(prepared.headings[position]),
            )
            records[int(object_id)] = (
                prepared.current_global[position],
                future_global,
                prepared.sizes[position],
                float(confidence[position]),
            )
            if peer_current_np[position]:
                fresh_peer_ids.add(int(object_id))
                self.stale[int(object_id)] = _StalePrediction(
                    prepared.frame,
                    future_global.copy(),
                    prepared.sizes[position].copy(),
                    float(confidence[position]),
                )
        stale_used = 0
        for object_id, value in list(self.stale.items()):
            age = prepared.frame - value.sent_frame
            if age > self.max_age_frames:
                del self.stale[object_id]
                continue
            if (
                object_id in fresh_peer_ids
                or age <= 0
                or age + 14 >= len(value.future_global)
            ):
                continue
            records[object_id] = (
                value.future_global[age - 1],
                value.future_global[age:],
                value.size,
                value.confidence,
            )
            stale_used += 1
        feature = _rasterize(records, prepared.ego_pose)
        self.previous_selection[:] = False
        rows = min(len(self.previous_selection), len(selections))
        self.previous_selection[:rows] = selections[:rows].detach().cpu().numpy()
        return MotionPolicyResult(
            feature=torch.from_numpy(feature).to(self.device),
            enabled=bool(selected_records or stale_used),
            selected_bytes=selected_bytes,
            selected_records=selected_records,
            stale_records=stale_used,
        )

    def diagnostics(self) -> dict[str, Any]:
        return {
            "tracker_backend": TRACKER_BACKEND,
            "decoded_detections": int(self.decoded_detections),
            "track_outputs": int(self.track_outputs),
            "ground_truth_object_inputs": 0,
        }
