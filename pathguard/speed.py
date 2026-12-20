"""Speed from positions: the slope of station against time."""
from __future__ import annotations

from collections import deque
from typing import Deque, Optional, Tuple

import numpy as np


class SpeedEstimator:
    """Least-squares slope of station against time over a short window.

    A window rather than a frame-to-frame difference, because detection boxes
    jitter by a few pixels and a per-frame difference turns that jitter into
    tens of km/h. The minimum time spread stops a burst of samples at one
    instant from producing a confident wrong answer.
    """

    def __init__(self, window_s: float = 1.2, min_samples: int = 4, min_spread_s: float = 0.25) -> None:
        self.window_s = window_s
        self.min_samples = min_samples
        self.min_spread_s = min_spread_s
        self.samples: Deque[Tuple[float, float]] = deque()

    def add(self, t: float, station_m: float) -> None:
        self.samples.append((t, station_m))
        while self.samples and t - self.samples[0][0] > self.window_s:
            self.samples.popleft()

    def speed(self) -> Optional[float]:
        """Metres per second, or None until there is enough spread in time."""
        if len(self.samples) < self.min_samples:
            return None
        ts = np.array([s[0] for s in self.samples], dtype=np.float64)
        xs = np.array([s[1] for s in self.samples], dtype=np.float64)
        if ts.max() - ts.min() < self.min_spread_s:
            return None
        a = np.vstack([ts - ts.mean(), np.ones_like(ts)]).T
        return float(np.linalg.lstsq(a, xs, rcond=None)[0][0])
