"""Core tracking, calibration, rules and cross-camera handoff.

Everything here is plain numpy/cv2: no deep-learning runtime beyond the ONNX
detector, so the pipeline runs on a laptop CPU.
"""
from __future__ import annotations

import math
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Deque, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from .detector import Detection


# --------------------------------------------------------------------------
# Road calibration
# --------------------------------------------------------------------------
class RoadAxis:
    """A polyline along the carriageway, measured in metres from station 0.

    Image points are projected onto the polyline; the fraction along the
    polyline times ``total_metres`` gives the vehicle's station. This is a
    1-D calibration rather than a full homography: it needs only a handful of
    surveyed points and it is not thrown off by the fisheye edges.
    """

    def __init__(self, points: Sequence[Sequence[float]], total_metres: float = 0.0,
                 stations: Optional[Sequence[float]] = None) -> None:
        self.points = np.array(points, dtype=np.float64)
        if len(self.points) < 2:
            raise ValueError("road axis needs at least two points")
        if stations is not None and len(stations) == len(self.points):
            self.stations = np.array(stations, dtype=np.float64)
            self.total_metres = float(self.stations[-1])
        else:
            self.stations = None
            self.total_metres = float(total_metres)
        seg = np.diff(self.points, axis=0)
        self.seg_len = np.linalg.norm(seg, axis=1)
        self.cum = np.concatenate([[0.0], np.cumsum(self.seg_len)])
        self.length_px = float(self.cum[-1])
        self.metres_per_px = self.total_metres / max(self.length_px, 1e-6)

    def project(self, x: float, y: float) -> Tuple[float, float]:
        """Return (station_m, offset_m) for an image point.

        offset_m is the perpendicular distance from the polyline, positive to
        the left of travel.
        """
        p = np.array([x, y], dtype=np.float64)
        best = (1e18, 0.0, 0.0)
        best_i = 0
        for i in range(len(self.points) - 1):
            a = self.points[i]
            b = self.points[i + 1]
            ab = b - a
            denom = float(ab @ ab) or 1e-9
            t = float(np.clip((p - a) @ ab / denom, 0.0, 1.0))
            proj = a + t * ab
            d = float(np.linalg.norm(p - proj))
            if d < best[0]:
                along = self.cum[i] + t * self.seg_len[i]
                cross = float(ab[0] * (p - a)[1] - ab[1] * (p - a)[0])
                side = 1.0 if cross > 0 else -1.0
                best = (d, along, side * d)
                best_i = i
        dist_px, along_px, offset_px = best
        if self.stations is not None:
            i = best_i
            seg_m_per_px = (self.stations[i + 1] - self.stations[i]) / max(self.seg_len[i], 1e-9)
            t = (along_px - self.cum[i]) / max(self.seg_len[i], 1e-9)
            station = self.stations[i] + t * (self.stations[i + 1] - self.stations[i])
            return float(station), offset_px * seg_m_per_px
        return along_px * self.metres_per_px, offset_px * self.metres_per_px

    def point_at(self, station_m: float) -> Tuple[float, float]:
        """Inverse: image point at a given station, for drawing."""
        if self.stations is not None:
            station_m = float(np.clip(station_m, self.stations[0], self.stations[-1]))
            i = int(np.searchsorted(self.stations, station_m, side="right") - 1)
            i = max(0, min(i, len(self.stations) - 2))
            span = max(self.stations[i + 1] - self.stations[i], 1e-9)
            t = (station_m - self.stations[i]) / span
            target = self.cum[i] + t * self.seg_len[i]
            p = self.points[i] + t * (self.points[i + 1] - self.points[i])
            return float(p[0]), float(p[1])
        target = np.clip(station_m / self.total_metres, 0.0, 1.0) * self.length_px
        i = int(np.searchsorted(self.cum, target, side="right") - 1)
        i = max(0, min(i, len(self.points) - 2))
        t = (target - self.cum[i]) / max(self.seg_len[i], 1e-9)
        p = self.points[i] + t * (self.points[i + 1] - self.points[i])
        return float(p[0]), float(p[1])


class SpeedEstimator:
    """Least-squares slope of station against time over a short window."""

    def __init__(self, window_s: float = 1.2, min_samples: int = 4) -> None:
        self.window_s = window_s
        self.min_samples = min_samples
        self.samples: Deque[Tuple[float, float]] = deque()

    def add(self, t: float, station: float) -> None:
        self.samples.append((t, station))
        while self.samples and t - self.samples[0][0] > self.window_s:
            self.samples.popleft()

    def speed(self) -> Optional[float]:
        """Metres per second, or None until there is enough spread in time."""
        if len(self.samples) < self.min_samples:
            return None
        ts = np.array([s[0] for s in self.samples])
        xs = np.array([s[1] for s in self.samples])
        if ts.max() - ts.min() < 0.25:
            return None
        a = np.vstack([ts - ts.mean(), np.ones_like(ts)]).T
        slope = float(np.linalg.lstsq(a, xs, rcond=None)[0][0])
        return slope


# --------------------------------------------------------------------------
# Tracking
# --------------------------------------------------------------------------
@dataclass
class Track:
    track_id: int
    class_name: str
    box: Tuple[float, float, float, float]
    t: float
    hits: int = 1
    misses: int = 0
    history: Deque[Tuple[float, Tuple[float, float, float, float]]] = field(default_factory=deque)
    station: float = 0.0
    offset: float = 0.0
    speed_mps: Optional[float] = None
    signature: Optional[np.ndarray] = None
    wrong_way: bool = False
    speeding: bool = False
    rogue: bool = False
    rogue_reason: str = ""
    rogue_since: Optional[float] = None
    camera_id: str = ""
    matched_threat: Optional[str] = None

    @property
    def centre(self) -> Tuple[float, float]:
        x1, y1, x2, y2 = self.box
        return ((x1 + x2) / 2, (y1 + y2) / 2)

    @property
    def ground(self) -> Tuple[float, float]:
        x1, y1, x2, y2 = self.box
        return ((x1 + x2) / 2, y2)

    @property
    def speed_kmh(self) -> Optional[float]:
        return None if self.speed_mps is None else self.speed_mps * 3.6

    def predicted_box(self, t: float) -> Tuple[float, float, float, float]:
        """Constant-velocity prediction from the recent history."""
        if len(self.history) < 2:
            return self.box
        (t0, b0), (t1, b1) = self.history[-2], self.history[-1]
        dt = max(t1 - t0, 1e-3)
        k = float(np.clip((t - t1) / dt, 0.0, 3.0))
        v = np.array(b1) - np.array(b0)
        return tuple(np.array(b1) + k * v)  # type: ignore[return-value]


def iou(a: Sequence[float], b: Sequence[float]) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    ua = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1) + max(0.0, bx2 - bx1) * max(0.0, by2 - by1) - inter
    return inter / ua if ua > 0 else 0.0


class Tracker:
    """Greedy IoU tracker with a constant-velocity prediction step."""

    def __init__(self, iou_threshold: float = 0.25, max_age: int = 8, min_hits: int = 3) -> None:
        self.iou_threshold = iou_threshold
        self.max_age = max_age
        self.min_hits = min_hits
        self.tracks: List[Track] = []
        self._next_id = 1

    def update(self, dets: Sequence[Detection], t: float, camera_id: str = "") -> List[Track]:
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
        for score, ti, di in pairs:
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
            tr = Track(
                track_id=self._next_id, class_name=d.class_name, box=d.box, t=t,
                camera_id=camera_id,
            )
            self._next_id += 1
            tr.history.append((t, d.box))
            self.tracks.append(tr)

        self.tracks = [tr for tr in self.tracks if tr.misses <= self.max_age]
        return [tr for tr in self.tracks if tr.hits >= self.min_hits and tr.misses == 0]


# --------------------------------------------------------------------------
# Appearance signature (the re-identification cue)
# --------------------------------------------------------------------------
def appearance_signature(frame: np.ndarray, box: Sequence[float]) -> np.ndarray:
    """HSV colour histogram of the vehicle box, L2-normalised."""
    x1, y1, x2, y2 = [int(v) for v in box]
    h, w = frame.shape[:2]
    x1, x2 = max(0, min(x1, w - 1)), max(0, min(x2, w))
    y1, y2 = max(0, min(y1, h - 1)), max(0, min(y2, h))
    if x2 - x1 < 4 or y2 - y1 < 4:
        return np.zeros(8 * 8, dtype=np.float32)
    patch = frame[y1:y2, x1:x2]
    ph, pw = patch.shape[:2]
    cy0, cy1 = int(ph * 0.15), max(int(ph * 0.85), int(ph * 0.15) + 1)
    cx0, cx1 = int(pw * 0.15), max(int(pw * 0.85), int(pw * 0.15) + 1)
    patch = patch[cy0:cy1, cx0:cx1]
    if patch.size == 0:
        return np.zeros(8 * 8 + 8 + 3, dtype=np.float32)
    hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
    hist_hs = cv2.calcHist([hsv], [0, 1], None, [8, 8], [0, 180, 0, 256]).astype(np.float32)
    hist_hs /= (np.linalg.norm(hist_hs) + 1e-6)
    hist_v = cv2.calcHist([hsv], [2], None, [8], [0, 256]).astype(np.float32)
    hist_v /= (np.linalg.norm(hist_v) + 1e-6)
    mean_bgr = patch.reshape(-1, 3).mean(axis=0) / 255.0
    sig = np.concatenate([hist_hs.flatten(), 1.5 * hist_v.flatten(), 2.0 * mean_bgr])
    return (sig / (np.linalg.norm(sig) + 1e-6)).astype(np.float32)


def signature_similarity(a: Optional[np.ndarray], b: Optional[np.ndarray]) -> float:
    if a is None or b is None or a.size == 0 or b.size == 0:
        return 0.0
    return float(np.clip(a @ b, 0.0, 1.0))


# --------------------------------------------------------------------------
# Rogue-vehicle rules
# --------------------------------------------------------------------------
class RogueRules:
    """Wrong-way and speeding, both measured on the calibrated road axis."""

    def __init__(self, speed_limit_kmh: float = 50.0, speed_tolerance_kmh: float = 8.0,
                 wrong_way_seconds: float = 0.8, min_speed_kmh: float = 8.0) -> None:
        self.speed_limit_kmh = speed_limit_kmh
        self.speed_tolerance_kmh = speed_tolerance_kmh
        self.wrong_way_seconds = wrong_way_seconds
        self.min_speed_kmh = min_speed_kmh

    def apply(self, tr: Track, t: float, expected_direction: int = +1) -> None:
        """expected_direction: +1 if travel increases station, -1 if it decreases."""
        if tr.speed_mps is None:
            return
        kmh = tr.speed_mps * 3.6
        moving = abs(kmh) >= self.min_speed_kmh

        # speeding; above 110 km/h on this footage is calibration noise, not a vehicle
        tr.speeding = (kmh >= self.speed_limit_kmh + self.speed_tolerance_kmh) and kmh <= 110.0

        # wrong way: sustained motion against the lane direction
        against = moving and (tr.speed_mps * expected_direction) < 0
        if against:
            if tr.rogue_since is None:
                tr.rogue_since = t
            tr.wrong_way = (t - tr.rogue_since) >= self.wrong_way_seconds
        else:
            tr.rogue_since = None
            tr.wrong_way = False

        reasons = []
        if tr.wrong_way:
            reasons.append("wrong way")
        if tr.speeding:
            reasons.append(f"{kmh:.0f} km/h in a {self.speed_limit_kmh:.0f} limit")
        tr.rogue = bool(reasons)
        tr.rogue_reason = " + ".join(reasons)


# --------------------------------------------------------------------------
# Cross-camera handoff
# --------------------------------------------------------------------------
@dataclass
class Threat:
    threat_id: str
    camera_id: str
    track_id: int
    class_name: str
    station_m: float
    speed_mps: float
    signature: np.ndarray
    published_at: float
    reason: str
    expires_at: float
    matched: bool = False

    def expected_station(self, t: float) -> float:
        return self.station_m + self.speed_mps * (t - self.published_at)


@dataclass
class HandoffMatch:
    threat_id: str
    downstream_camera: str
    downstream_track: int
    t: float
    latency_s: float
    appearance: float
    station_error_m: float
    score: float


class HandoffBus:
    """Upstream cameras publish threats; downstream cameras look for them."""

    def __init__(self, max_age_s: float = 8.0, min_appearance: float = 0.35,
                 max_station_error_m: float = 40.0) -> None:
        self.max_age_s = max_age_s
        self.min_appearance = min_appearance
        self.max_station_error_m = max_station_error_m
        self.threats: Dict[str, Threat] = {}
        self.matches: List[HandoffMatch] = []
        self._n = 0

    def publish(self, camera_id: str, tr: Track, t: float) -> Threat:
        self._n += 1
        tid = f"TH-{self._n:03d}"
        threat = Threat(
            threat_id=tid,
            camera_id=camera_id,
            track_id=tr.track_id,
            class_name=tr.class_name,
            station_m=tr.station,
            speed_mps=tr.speed_mps or 0.0,
            signature=tr.signature if tr.signature is not None else np.zeros(64, np.float32),
            published_at=t,
            reason=tr.rogue_reason,
            expires_at=t + self.max_age_s,
        )
        self.threats[tid] = threat
        return threat

    def try_match(self, camera_id: str, tr: Track, t: float) -> Optional[HandoffMatch]:
        if tr.matched_threat:
            return None
        best: Optional[HandoffMatch] = None
        for tid, th in self.threats.items():
            if th.camera_id == camera_id or t > th.expires_at or th.matched:
                continue
            if (t - th.published_at) < 0.8:
                continue
            if tr.station < th.station_m + 15.0:
                continue
            if tr.speed_mps is None or tr.speed_mps < 4.0:
                continue
            if abs(tr.speed_mps - th.speed_mps) > max(5.0, 0.7 * abs(th.speed_mps)):
                continue
            if th.class_name != tr.class_name:
                continue
            expected = th.expected_station(t)
            err = abs(expected - tr.station)
            # motion-model gate: the vehicle must arrive where and when it was predicted
            if err > self.max_station_error_m:
                continue
            sim = signature_similarity(th.signature, tr.signature)
            if sim < self.min_appearance:
                continue
            score = 0.55 * max(0.0, 1.0 - err / self.max_station_error_m) + 0.45 * sim
            if best is None or score > best.score:
                best = HandoffMatch(
                    threat_id=tid, downstream_camera=camera_id,
                    downstream_track=tr.track_id, t=t,
                    latency_s=t - th.published_at, appearance=sim,
                    station_error_m=err, score=score,
                )
        if best is not None:
            tr.matched_threat = best.threat_id
            self.threats[best.threat_id].matched = True
            self.matches.append(best)
        return best

    def refresh(self, threat_id: str, tr: Track, t: float) -> None:
        """Re-predict from the latest upstream observation."""
        th = self.threats.get(threat_id)
        if th is None:
            return
        th.station_m = tr.station
        th.speed_mps = tr.speed_mps if tr.speed_mps is not None else th.speed_mps
        th.published_at = t
        th.expires_at = t + self.max_age_s
        if tr.signature is not None:
            th.signature = tr.signature

    def prune(self, t: float) -> None:
        self.threats = {k: v for k, v in self.threats.items() if v.expires_at >= t}
