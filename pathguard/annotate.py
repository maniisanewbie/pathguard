"""Drawing on the camera frame: what the operator console shows.

Kept apart from the loop so the loop stays about measuring. Every mark here is
a fact from the state - a tracked box, the walker's station, the crossing -
never decoration that implies more than the system knows.
"""
from __future__ import annotations

from typing import Dict, Iterable, Tuple

import cv2
import numpy as np

from .config import CameraConfig
from .geometry import RoadAxis, in_region
from .risk import RANK, Risk, Vehicle

CYAN = (235, 206, 52)
WHITE = (240, 240, 240)
GREY = (150, 150, 150)
RED = (73, 81, 248)
AMBER = (62, 136, 240)
GREEN = (142, 207, 62)

LEVEL_COLOURS = {"clear": GREEN, "watch": (65, 179, 227), "warn": AMBER, "danger": RED}
MAX_LABELS = 8


def _label(img: np.ndarray, text: str, org: Tuple[int, int], colour: Tuple[int, int, int]) -> None:
    font, scale, thick = cv2.FONT_HERSHEY_SIMPLEX, 0.42, 1
    (tw, th), base = cv2.getTextSize(text, font, scale, thick)
    x, y = org
    cv2.rectangle(img, (x - 2, y - th - 3), (x + tw + 2, y + base - 1), (18, 22, 28), -1)
    cv2.putText(img, text, (x, y), font, scale, colour, thick, cv2.LINE_AA)


def annotate(
    frame: np.ndarray,
    camera: CameraConfig,
    road: RoadAxis,
    walker_station_m: float,
    crossing_station_m: float,
    vehicles: Iterable[Vehicle],
    risk: Risk,
    source_kind: str,
) -> np.ndarray:
    """Return a copy of the frame with tracks, the walker and the risk drawn."""
    img = frame.copy()
    h, w = img.shape[:2]
    roi = camera.roi

    # Burned-in overlays from the source are covered rather than pretended away:
    # what is behind them is the camera's own timestamp, and ours says the same.
    for mx, my, mw, mh in camera.mask:
        cv2.rectangle(img, (mx, my), (mx + mw, my + mh), (14, 18, 24), -1)

    # The detection region: everything outside it is not measured.
    cv2.rectangle(img, (roi[0], roi[1]), (roi[0] + roi[2], roi[1] + roi[3]), (70, 80, 90), 1)

    # The crossing the walker is heading for.
    if road.stations is not None:
        lo, hi = road.station_range
        if lo <= crossing_station_m <= hi:
            cx, cy = road.point_at(crossing_station_m)
            if 0 <= cx < w:
                cv2.line(img, (int(cx) - 34, int(cy)), (int(cx) + 34, int(cy)), CYAN, 2)
                _label(img, "crossing", (int(cx) + 38, int(cy) + 4), CYAN)

    # Vehicles, largest first so the nearest reads on top.
    tracked = sorted(vehicles, key=lambda v: (v.box[2] - v.box[0]) * (v.box[3] - v.box[1]), reverse=True)
    for i, v in enumerate(tracked):
        x1, y1, x2, y2 = (int(v.box[0]), int(v.box[1]), int(v.box[2]), int(v.box[3]))
        moving = v.speed_mps * 3.6 >= 7.0
        colour = AMBER if moving else GREY
        cv2.rectangle(img, (x1, y1), (x2, y2), colour, 2 if moving else 1)
        if i < MAX_LABELS and moving and (x2 - x1) > 24 and (y2 - y1) > 18:
            _label(img, f"#{v.track_id} {v.speed_kmh:.0f}", (x1, max(12, y1 - 4)), colour)

    # The walker: their station projected back onto the image.
    if road.stations is not None:
        lo, hi = road.station_range
        if lo <= walker_station_m <= hi:
            wx, wy = road.point_at(walker_station_m)
            if 0 <= wx < w and 0 <= wy < h:
                cv2.circle(img, (int(wx), int(wy)), 11, (18, 22, 28), -1)
                cv2.circle(img, (int(wx), int(wy)), 9, CYAN, 2)
                cv2.circle(img, (int(wx), int(wy)), 3, CYAN, -1)
                _label(img, "walker", (int(wx) + 15, int(wy) + 5), CYAN)
            else:
                _label(img, f"walker {walker_station_m:.0f} m (off frame)", (12, h - 16), CYAN)

    # One strip along the top: the camera on the left, the risk on the right.
    strip = img.copy()
    cv2.rectangle(strip, (0, 0), (w, 34), (14, 18, 24), -1)
    img = cv2.addWeighted(strip, 0.85, img, 0.15, 0)
    colour = LEVEL_COLOURS.get(risk.level, GREY)
    caption = f"{camera.id} {camera.name}  |  {source_kind}"
    if camera.note:
        caption += f"  |  {camera.note}"
    cv2.putText(
        img, caption,
        (12, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.45, GREY, 1, cv2.LINE_AA,
    )
    head = risk.level.upper()
    if risk.ttc_s is not None:
        head += f"  {risk.ttc_s:.1f} s"
    tail = f"   {risk.message}" if risk.actionable else ""
    text = head + tail
    (tw, _), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
    cv2.putText(img, text, (w - tw - 14, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.5, colour, 1, cv2.LINE_AA)
    return img
