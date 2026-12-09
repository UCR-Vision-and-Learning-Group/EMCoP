from __future__ import annotations

from emcop.bev_grid import GRID_EXTENT_METERS
from emcop.bev_grid import GRID_SIZE
import math
import numpy as np


def grid_indices(points: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    points = np.asarray(points, np.float32)
    scale = GRID_SIZE / (2.0 * GRID_EXTENT_METERS)
    x = np.floor((points[:, 0] + GRID_EXTENT_METERS) * scale).astype(np.int64)
    y = np.floor((points[:, 1] + GRID_EXTENT_METERS) * scale).astype(np.int64)
    valid = (x >= 0) & (x < GRID_SIZE) & (y >= 0) & (y < GRID_SIZE)
    return (x, y, valid)


def raster_boxes(points: np.ndarray, sizes: np.ndarray) -> np.ndarray:
    result = np.zeros((GRID_SIZE, GRID_SIZE), np.float32)
    if not len(points):
        return result
    cell = 2.0 * GRID_EXTENT_METERS / GRID_SIZE
    x, y, valid = grid_indices(points)
    for px, py, size in zip(x[valid], y[valid], np.asarray(sizes)[valid]):
        radius_x = max(0, int(math.ceil(float(size[0]) / (2.0 * cell))))
        radius_y = max(0, int(math.ceil(float(size[1]) / (2.0 * cell))))
        result[
            max(0, py - radius_y) : min(GRID_SIZE, py + radius_y + 1),
            max(0, px - radius_x) : min(GRID_SIZE, px + radius_x + 1),
        ] = 1.0
    return result


def raster_values(
    points: np.ndarray, values: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    total = np.zeros((GRID_SIZE, GRID_SIZE), np.float32)
    count = np.zeros((GRID_SIZE, GRID_SIZE), np.float32)
    if not len(points):
        return (total, count)
    x, y, valid = grid_indices(points)
    for px, py, value in zip(x[valid], y[valid], np.asarray(values)[valid]):
        total[py, px] += float(value)
        count[py, px] += 1.0
    nonzero = count > 0
    total[nonzero] /= count[nonzero]
    return (total, count.clip(0.0, 1.0))
