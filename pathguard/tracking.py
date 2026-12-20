"""Frame-to-frame identity: a greedy IoU tracker with prediction.

Identity across a handful of frames is what makes a speed possible at all. It
is not re-identification: a track that leaves and comes back is a new track,
and the console says so by giving it a new id.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Deque, List, Optional, Sequence, Tuple

import numpy as np

from .detection import Detection

Box = Tuple[float, float, float, float]


def iou(a: Sequence[float], b: Sequence[float]) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    union = (
        max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
        + max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
        - inter
    )
    return inter / union if union > 0 else 0.0


@dataclass
class Track:
    track_id: int
    class_name: str
    box: Box
    t: float
    hits: int = 1
    misses: int = 0
    history: Deque[Tuple[float, Box]] = field(default_factory=deque)

    @property
    def ground(self) -> Tuple[float, float]:
        x1, _, x2, y2 = self.box
        return ((x1 + x2) / 2.0, y2)

    def predicted_box(self, t: float) -> Box:
        """Constant-velocity prediction from the last two boxes."""
        if len(self.history) < 2:
            return self.box
        (t0, b0), (t1, b1) = self.history[-2], self.history[-1]
        dt = max(t1 - t0, 1e-3)
        k = float(np.clip((t - t1) / dt, 0.0, 3.0))
        step = np.array(b1) - np.array(b0)
        out = np.array(b1) + k * step
        return (float(out[0]), float(out[1]), float(out[2]), float(out[3]))


class Tracker:
    """Greedy IoU matching, one class per track, constant-velocity prediction."""

    def __init__(self, iou_threshold: float = 0.25, max_age: int = 8, min_hits: int = 3) -> None:
        self.iou_threshold = iou_threshold
        self.max_age = max_age
        self.min_hits = min_hits
        self.tracks: List[Track] = []
        self._next_id = 1

    def update(self, dets: Sequence[Detection], t: float) -> List[Track]:
        """Advance one frame and return the tracks confirmed in it."""
        for tr in self.tracks:
            tr.misses += 1

        pairs = []
        for ti, tr in enumerate(self.tracks):
            pred = tr.predicted_box(t)
            for di, d in enumerate(dets):
                if d.class_name != tr.class_name:
                    continue
                score = iou(pred, d.box)
                if score >= self.iou_threshold:
                    pairs.append((score, ti, di))
        pairs.sort(reverse=True)

        used_t, used_d = set(), set()
        for _, ti, di in pairs:
            if ti in used_t or di in used_d:
                continue
            tr, d = self.tracks[ti], dets[di]
            tr.box = d.box
            tr.hits += 1
            tr.misses = 0
            tr.t = t
            tr.history.append((t, d.box))
            while len(tr.history) > 30:
                tr.history.popleft()
            used_t.add(ti)
            used_d.add(di)

        for di, d in enumerate(dets):
            if di in used_d:
                continue
            tr = Track(track_id=self._next_id, class_name=d.class_name, box=d.box, t=t)
            self._next_id += 1
            tr.history.append((t, d.box))
            self.tracks.append(tr)

        self.tracks = [tr for tr in self.tracks if tr.misses <= self.max_age]
        return [tr for tr in self.tracks if tr.hits >= self.min_hits and tr.misses == 0]
