from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable
import enum
import numpy as np
import struct
import torch
import zlib

MAGIC = b"CPFGV1\x00\x00"


HEADER_FORMAT = "<8sHHHHIIIIHHQ"


HEADER_BYTES = struct.calcsize(HEADER_FORMAT)


INDEX_FORMAT = "<H"


INDEX_BYTES = struct.calcsize(INDEX_FORMAT)


DTYPE_CODES = {np.dtype("float32"): 1}


KIND_CODES = {"channel": 2}


class Granularity(str, enum.Enum):
    CHANNEL = "channel"


@dataclass(frozen=True)
class GroupBounds:
    channel_start: int
    channel_stop: int
    row_start: int
    row_stop: int
    col_start: int
    col_stop: int

    @property
    def numel(self) -> int:
        return (
            (self.channel_stop - self.channel_start)
            * (self.row_stop - self.row_start)
            * (self.col_stop - self.col_start)
        )


@dataclass(frozen=True)
class FeatureLayout:
    task_name: str
    shape: tuple[int, int, int]
    granularity: Granularity
    group_count: int = 16
    dtype: np.dtype = np.dtype("float32")

    def __post_init__(self) -> None:
        if len(self.shape) != 3 or any((int(value) <= 0 for value in self.shape)):
            raise ValueError("feature shape must be positive C x H x W")
        if self.dtype not in DTYPE_CODES:
            raise ValueError(f"unsupported communication dtype: {self.dtype}")
        if self.granularity != Granularity.CHANNEL:
            raise ValueError("Dense messages use channel groups")
        if self.group_count < 1 or self.group_count > 65535:
            raise ValueError("group_count must fit the uint16 payload schema")
        self._validate_partition()

    def _validate_partition(self) -> None:
        if self.group_count > self.shape[0]:
            raise ValueError("channel group count cannot exceed channel count")

    @property
    def dense_value_bytes(self) -> int:
        return int(np.prod(self.shape) * self.dtype.itemsize)

    @property
    def all_on_serialized_bytes(self) -> int:
        return self.serialized_bytes(range(self.group_count))

    def bounds(self, group: int) -> GroupBounds:
        if group < 0 or group >= self.group_count:
            raise IndexError(f"group {group} is outside [0, {self.group_count})")
        c, h, w = self.shape
        base, remainder = divmod(c, self.group_count)
        start = group * base + min(group, remainder)
        stop = start + base + int(group < remainder)
        return GroupBounds(start, stop, 0, h, 0, w)

    def normalize_groups(self, groups: Iterable[int]) -> tuple[int, ...]:
        normalized = tuple(sorted(set((int(group) for group in groups))))
        if any((group < 0 or group >= self.group_count for group in normalized)):
            raise ValueError("selected group is outside the feature layout")
        return normalized

    def serialized_bytes(self, groups: Iterable[int]) -> int:
        selected = self.normalize_groups(groups)
        if not selected:
            return 0
        values = sum((self.bounds(group).numel for group in selected))
        return HEADER_BYTES + INDEX_BYTES * len(selected) + values * self.dtype.itemsize

    def dense_mask(
        self,
        groups: Iterable[int],
        *,
        device: torch.device | str | None = None,
        dtype: torch.dtype = torch.float32,
    ) -> torch.Tensor:
        selected = self.normalize_groups(groups)
        mask = torch.zeros(self.shape, dtype=dtype, device=device)
        for group in selected:
            bounds = self.bounds(group)
            mask[
                bounds.channel_start : bounds.channel_stop,
                bounds.row_start : bounds.row_stop,
                bounds.col_start : bounds.col_stop,
            ] = 1
        return mask

    @property
    def task_code(self) -> int:
        return int(zlib.crc32(self.task_name.encode("utf-8")) & 65535)

    def serialize(
        self,
        feature: np.ndarray,
        groups: Iterable[int],
        *,
        sender_id: int = 0,
        frame_id: int = 0,
    ) -> bytes:
        array = np.asarray(feature)
        if tuple(array.shape) != self.shape or array.dtype != self.dtype:
            raise ValueError(
                f"feature contract mismatch: got {array.shape}/{array.dtype}, expected {self.shape}/{self.dtype}"
            )
        selected = self.normalize_groups(groups)
        if not selected:
            return b""
        if not 0 <= sender_id <= 65535 or not 0 <= frame_id <= 2**64 - 1:
            raise ValueError("sender or frame identifier does not fit the schema")
        header = struct.pack(
            HEADER_FORMAT,
            MAGIC,
            1,
            KIND_CODES[self.granularity.value],
            DTYPE_CODES[self.dtype],
            len(selected),
            self.shape[0],
            self.shape[1],
            self.shape[2],
            self.group_count,
            self.task_code,
            sender_id,
            frame_id,
        )
        indices = b"".join((struct.pack(INDEX_FORMAT, group) for group in selected))
        values = []
        for group in selected:
            bounds = self.bounds(group)
            values.append(
                np.ascontiguousarray(
                    array[
                        bounds.channel_start : bounds.channel_stop,
                        bounds.row_start : bounds.row_stop,
                        bounds.col_start : bounds.col_stop,
                    ]
                ).tobytes(order="C")
            )
        payload = header + indices + b"".join(values)
        expected = self.serialized_bytes(selected)
        if len(payload) != expected:
            raise RuntimeError(
                f"serialized payload has {len(payload)} bytes, expected {expected}"
            )
        return payload

    def score_groups(
        self,
        feature: torch.Tensor,
        *,
        attribution: torch.Tensor | None = None,
        previous: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if tuple(feature.shape[-3:]) != self.shape:
            raise ValueError("feature tensor does not match layout")
        if attribution is not None:
            if attribution.shape != feature.shape:
                raise ValueError("attribution and feature tensors must match")
            evidence = (feature * attribution).abs()
        elif previous is not None:
            if previous.shape != feature.shape:
                raise ValueError("previous and feature tensors must match")
            evidence = (feature - previous).abs()
        else:
            evidence = feature.abs()
        scores = []
        for group in range(self.group_count):
            bounds = self.bounds(group)
            values = evidence[
                ...,
                bounds.channel_start : bounds.channel_stop,
                bounds.row_start : bounds.row_stop,
                bounds.col_start : bounds.col_stop,
            ]
            scores.append(values.flatten(start_dim=-3).sum(dim=-1))
        return torch.stack(scores, dim=-1)
