from __future__ import annotations

import math
import numpy as np

HISTORY_INPUT_DIM = 11


SOURCE_META_DIM = 6


def rotate(points: np.ndarray, angle: float) -> np.ndarray:
    cosine, sine = (math.cos(angle), math.sin(angle))
    matrix = np.asarray([[cosine, -sine], [sine, cosine]], np.float32)
    return np.asarray(points, np.float32) @ matrix.T
