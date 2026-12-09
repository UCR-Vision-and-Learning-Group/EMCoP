from __future__ import annotations

from dataclasses import dataclass
from dataclasses import field
from emcop.layouts import FeatureLayout
from typing import Callable
from typing import Mapping
import heapq
import torch


@dataclass(order=True)
class QueuedGroupPacket:
    arrival_frame: int
    sequence: int
    receiver: int = field(compare=False)
    sender: int = field(compare=False)
    task: str = field(compare=False)
    made_frame: int = field(compare=False)
    groups: tuple[int, ...] = field(compare=False)
    feature: torch.Tensor = field(compare=False)


@dataclass
class StoredGroup:
    made_frame: int
    value: torch.Tensor


class CausalFeatureRuntime:

    def __init__(
        self,
        layouts: Mapping[str, FeatureLayout],
        *,
        agent_count: int,
        max_age_frames: int,
    ) -> None:
        if agent_count < 1 or max_age_frames < 0 or (not layouts):
            raise ValueError("invalid causal runtime configuration")
        self.layouts = dict(layouts)
        self.agent_count = int(agent_count)
        self.max_age_frames = int(max_age_frames)
        self._queue: list[QueuedGroupPacket] = []
        self._memory: dict[tuple[int, int, str, int], StoredGroup] = {}
        self._sequence = 0

    def broadcast(
        self,
        *,
        sent_frame: int,
        sender: int,
        task: str,
        groups: tuple[int, ...],
        feature: torch.Tensor,
        present: torch.Tensor,
        arrival_frame: Callable[[int, int, int], int],
    ) -> int:
        if task not in self.layouts:
            raise ValueError(f"unknown task: {task}")
        layout = self.layouts[task]
        selected = layout.normalize_groups(groups)
        if not selected:
            return 0
        if tuple(feature.shape) != layout.shape:
            raise ValueError("broadcast feature does not match task layout")
        if present.shape != (self.agent_count,):
            raise ValueError("presence mask has the wrong shape")
        if not 0 <= sender < self.agent_count or not bool(present[sender]):
            raise ValueError("sender is not present")
        for receiver in range(self.agent_count):
            if receiver == sender or not bool(present[receiver]):
                continue
            arrives = int(arrival_frame(sent_frame, receiver, sender))
            if arrives <= sent_frame:
                raise ValueError("a causal message must arrive after its send frame")
            self._sequence += 1
            heapq.heappush(
                self._queue,
                QueuedGroupPacket(
                    arrives,
                    self._sequence,
                    receiver,
                    sender,
                    task,
                    sent_frame,
                    selected,
                    feature.detach().clone(),
                ),
            )
        return layout.serialized_bytes(selected)

    def deliver(self, now_frame: int, present: torch.Tensor) -> int:
        if present.shape != (self.agent_count,):
            raise ValueError("presence mask has the wrong shape")
        delivered = 0
        while self._queue and self._queue[0].arrival_frame <= now_frame:
            packet = heapq.heappop(self._queue)
            if not bool(present[packet.receiver]) or not bool(present[packet.sender]):
                continue
            layout = self.layouts[packet.task]
            for group in packet.groups:
                bounds = layout.bounds(group)
                value = packet.feature[
                    bounds.channel_start : bounds.channel_stop,
                    bounds.row_start : bounds.row_stop,
                    bounds.col_start : bounds.col_stop,
                ].clone()
                key = (packet.receiver, packet.sender, packet.task, group)
                current = self._memory.get(key)
                if current is None or packet.made_frame >= current.made_frame:
                    self._memory[key] = StoredGroup(packet.made_frame, value)
            delivered += 1
        self.purge(now_frame, present)
        return delivered

    def purge(self, now_frame: int, present: torch.Tensor) -> None:
        dead = [
            key
            for (key, entry) in self._memory.items()
            if now_frame - entry.made_frame > self.max_age_frames
            or not bool(present[key[0]])
            or (not bool(present[key[1]]))
        ]
        for key in dead:
            del self._memory[key]

    def reconstruct(
        self,
        *,
        receiver: int,
        task: str,
        now_frame: int,
        device: torch.device | str,
        dtype: torch.dtype,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if task not in self.layouts or not 0 <= receiver < self.agent_count:
            raise ValueError("invalid receiver or task")
        layout = self.layouts[task]
        values = torch.zeros(
            (self.agent_count, *layout.shape), device=device, dtype=dtype
        )
        valid = torch.zeros(
            (self.agent_count, layout.group_count), device=device, dtype=torch.bool
        )
        ages = torch.full(
            (self.agent_count, layout.group_count),
            self.max_age_frames + 1,
            device=device,
            dtype=torch.int64,
        )
        for sender in range(self.agent_count):
            if sender == receiver:
                continue
            for group in range(layout.group_count):
                entry = self._memory.get((receiver, sender, task, group))
                if entry is None:
                    continue
                age = now_frame - entry.made_frame
                if age < 0 or age > self.max_age_frames:
                    continue
                bounds = layout.bounds(group)
                values[
                    sender,
                    bounds.channel_start : bounds.channel_stop,
                    bounds.row_start : bounds.row_stop,
                    bounds.col_start : bounds.col_stop,
                ] = entry.value.to(device=device, dtype=dtype)
                valid[sender, group] = True
                ages[sender, group] = age
        return (values, valid, ages)

    @property
    def pending_deliveries(self) -> int:
        return len(self._queue)

    def clear(self) -> None:
        self._queue.clear()
        self._memory.clear()
