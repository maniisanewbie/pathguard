"""Turning a new clip into a config, without hand-editing JSON.

The work of adding a junction is two things: trace the carriageway in the image,
and say how long a stretch of it is. This command takes both, writes a config
that the rest of the system can run, and then tells you whether the result passes
the sanity checks in validate.py - because a config that fails them is not worth
saving.
"""
from __future__ import annotations

import json
import os
from typing import Dict, List, Optional, Sequence

import cv2
import numpy as np

from .config import AppConfig, load_config
from .validate import check_config


def dump_frame(clip: str, at_s: float, out_path: str, grid: int = 100) -> str:
    """Write one frame with a coordinate grid, to trace the road on."""
    cap = cv2.VideoCapture(clip)
    if not cap.isOpened():
        raise RuntimeError(f"cannot open clip: {clip}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(at_s * fps))
    ok, frame = cap.read()
    cap.release()
    if not ok:
        raise RuntimeError(f"cannot read a frame at {at_s}s from {clip}")
    h, w = frame.shape[:2]
    for x in range(0, w, grid):
        cv2.line(frame, (x, 0), (x, h), (0, 0, 255), 1)
        cv2.putText(frame, str(x), (x + 2, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 255), 1)
    for y in range(0, h, grid):
        cv2.line(frame, (0, y), (w, y), (0, 0, 255), 1)
        cv2.putText(frame, str(y), (2, y - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 255), 1)
    cv2.imwrite(out_path, frame)
    return out_path


def stations_from_points(points: Sequence[Sequence[float]], stations: Optional[Sequence[float]] = None,
                         ruler_m: Optional[float] = None) -> List[float]:
    """Stations for a traced polyline.

    Either the caller knows a station at each vertex, or every segment is the
    same measured length (a dash cycle, a lane width), which is the common case
    when the only ruler available is a repeating one.
    """
    if stations is not None:
        if len(stations) != len(points):
            raise ValueError("stations must have one entry per point")
        return [float(s) for s in stations]
    if ruler_m is None or ruler_m <= 0:
        raise ValueError("give either stations or a positive ruler_m")
    return [i * float(ruler_m) for i in range(len(points))]


def build_config(
    clip: str,
    camera_id: str,
    name: str,
    points: Sequence[Sequence[float]],
    stations: Sequence[float],
    covers_m: Optional[Sequence[float]] = None,
    lat: Optional[float] = None,
    lon: Optional[float] = None,
    start_s: float = 0.0,
    crossing_m: Optional[float] = None,
    expected_speed_kmh: float = 45.0,
) -> Dict:
    """A one-camera config around a traced axis."""
    if len(points) < 2:
        raise ValueError("trace at least two points along the carriageway")
    xs = [p[0] for p in points]
    ys = [p[1] for p in points]
    pad = 40
    crop = [max(0, int(min(xs)) - pad), max(0, int(min(ys)) - pad),
            int(max(xs) - min(xs)) + 2 * pad, int(max(ys) - min(ys)) + 2 * pad]
    first, last = float(stations[0]), float(stations[-1])
    covers = list(covers_m) if covers_m else [first, last]
    crossing = float(crossing_m) if crossing_m is not None else round(first + 0.8 * (last - first), 1)
    camera = {
        "id": camera_id,
        "name": name,
        "source": {"kind": "file", "path": clip, "start_s": start_s, "target_fps": 6},
        "crop": crop,
        "covers_m": covers,
        "note": "",
    }
    if lat is not None and lon is not None:
        camera["lat"], camera["lon"] = float(lat), float(lon)
    return {
        "detector": {"model": "models/yolox.onnx", "score_threshold": 0.28, "nms_threshold": 0.45},
        "road": {"name": name, "points": [list(p) for p in points], "stations": list(stations)},
        "cameras": [camera],
        "walker": {
            "start_m": round(first + 0.3 * (last - first), 1),
            "speed_mps": 1.35,
            "crossing_m": crossing,
            "route_start_m": first,
            "route_end_m": last,
        },
        "risk": {"expected_speed_kmh": expected_speed_kmh},
        "ui": {"banner_min_hold_s": 3.5},
        "feeds": [],
    }


def write_config(config: Dict, out_path: str) -> str:
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(config, fh, indent=2)
    return out_path


def report(cfg: AppConfig) -> str:
    lines = []
    for check in check_config(cfg):
        lines.append(f"[{'ok  ' if check.ok else 'FAIL'}] {check.name}: {check.detail}")
    return "\n".join(lines)
