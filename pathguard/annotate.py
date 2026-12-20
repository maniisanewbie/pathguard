"""Drawing on the camera frame: what the operator console shows.

Kept apart from the loop so the loop stays about measuring. Every mark here is
a fact from the state - a tracked box, the walker's station, the crossing - never
decoration that implies more than the system knows. In presence mode the frame
says so in its own strip, because a still cannot measure a speed.
"""
from __future__ import annotations

from typing import Iterable, Optional, Tuple

import cv2
import numpy as np

from .config import CameraConfig
from .geometry import RoadAxis
from .risk import Vehicle

CYAN = (235, 206, 52)
WHITE = (240, 240, 240)
GREY = (150, 150, 150)
AMBER = (62, 136, 240)
GREEN = (142, 207, 62)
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
    walker_station_m: Optional[float],
    crossing_station_m: float,
    vehicles: Iterable[Vehicle],
    mode: str,
) -> np.ndarray:
    """Return a copy of the frame with tracks, the walker and the mode drawn."""
    img = frame.copy()
    h, w = img.shape[:2]
    roi = camera.roi

    # Burned-in overlays from the source are covered rather than pretended away.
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
        known = getattr(v, "speed_known", True)
        moving = mode == "presence" or abs(v.speed_mps * 3.6) >= 7.0
        colour = AMBER if moving else GREY
        cv2.rectangle(img, (x1, y1), (x2, y2), colour, 2 if moving else 1)
        if i < MAX_LABELS and (moving or not known) and (x2 - x1) > 24 and (y2 - y1) > 18:
            if mode == "presence" or not known:
                label = f"#{v.track_id}"          # tracked, speed not measured yet
            else:
                label = f"#{v.track_id} {v.speed_kmh:.0f}"
            _label(img, label, (x1, max(40, y1 - 4)), colour)

    # The walker, when this camera's stretch is the one they are in.
    if walker_station_m is not None and road.stations is not None:
        lo, hi = road.station_range
        if lo <= walker_station_m <= hi:
            wx, wy = road.point_at(walker_station_m)
            if 0 <= wx < w and 0 <= wy < h:
                cv2.circle(img, (int(wx), int(wy)), 11, (18, 22, 28), -1)
                cv2.circle(img, (int(wx), int(wy)), 9, CYAN, 2)
                cv2.circle(img, (int(wx), int(wy)), 3, CYAN, -1)
                _label(img, "walker", (int(wx) + 15, int(wy) + 5), CYAN)

    # One strip along the top: what this camera is, and what it can measure.
    # The strip is opaque and the mode chip has its own solid backing, so a
    # source that burns its own title into the top of the frame (a public
    # traffic camera usually does) cannot show through our text or sit under it.
    if mode == "presence":
        text, colour = "PRESENCE ONLY - no speed", AMBER
    elif camera.speed_is_estimate:
        # Measured means calibrated, nothing else.
        text, colour = "ESTIMATED SPEED - not calibrated", AMBER
    else:
        text, colour = "MEASURED - speed and time to conflict", GREEN
    (tw, th), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
    chip_w, chip_h = tw + 20, th + base + 8
    strip_h = max(34, chip_h + 8)
    cv2.rectangle(img, (0, 0), (w, strip_h), (14, 18, 24), -1)
    # The chip: solid backing first, then the words on it.
    chip_x = max(0, w - chip_w - 8)
    cv2.rectangle(img, (chip_x, 4), (chip_x + chip_w, 4 + chip_h), (26, 32, 40), -1)
    cv2.putText(img, text, (chip_x + 10, 4 + th + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.5, colour, 1, cv2.LINE_AA)
    # The chip already says the mode, so the caption carries the camera. It is
    # cut to the room left of the chip, never drawn under it: the whole name,
    # then the id alone, then the id trimmed.
    room = chip_x - 24

    def fits(candidate: str) -> bool:
        return cv2.getTextSize(candidate, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)[0][0] <= room

    caption = camera.id
    tag = " (recording)" if camera.is_recording else ""
    for candidate in (f"{camera.id} {camera.name}{tag}", f"{camera.id}{tag}", camera.id):
        if fits(candidate):
            caption = candidate
            break
    else:
        while caption and not fits(caption):
            caption = caption[:-1]
    cv2.putText(img, caption, (12, 4 + th + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.45, GREY, 1, cv2.LINE_AA)
    return img
