"""Refuse to run on a calibration that cannot be true.

The rule from docs/calibration.md is simple: a vehicle moving at traffic speed
must read 20-60 km/h. That cannot be checked without footage, but the mistakes
that produce plausible-looking wrong numbers can be: an axis that misses the
road, a scale that is off by an order of magnitude, a crossing outside the
surveyed stretch, a walker route no camera watches, a missing clip or model.

`pathguard run` calls assert_runnable() before it starts, so a bad config stops
the run instead of quietly producing confident nonsense.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from typing import List

from .config import AppConfig, CameraConfig, ConfigError

MIN_METRES_PER_PIXEL = 0.02
MAX_METRES_PER_PIXEL = 3.0


@dataclass(frozen=True)
class Check:
    name: str
    ok: bool
    detail: str


def _inside(point, region) -> bool:
    x, y = point
    rx, ry, rw, rh = region
    return rx <= x <= rx + rw and ry <= y <= ry + rh


def _axis_in_view(camera: CameraConfig) -> Check:
    inside = sum(1 for p in camera.road.points if _inside(p, camera.crop))
    ok = inside >= 2
    return Check(
        f"{camera.id}: axis passes through the camera's view",
        ok,
        f"{inside} of {len(camera.road.points)} road points inside the crop"
        + ("" if ok else " - trace the carriageway, not the verge or the sky"),
    )


def _scale_plausible(camera: CameraConfig) -> Check:
    from .geometry import RoadAxis

    axis = RoadAxis(camera.road.points, stations=camera.road.stations)
    mpp = axis.metres_per_px
    ok = MIN_METRES_PER_PIXEL <= mpp <= MAX_METRES_PER_PIXEL
    return Check(
        f"{camera.id}: scale is plausible",
        ok,
        f"{mpp:.3f} m per pixel along the axis"
        + ("" if ok else f" - outside {MIN_METRES_PER_PIXEL}-{MAX_METRES_PER_PIXEL}; check the stations"),
    )


def _crossing_surveyed(cfg: AppConfig) -> Check:
    lo = min(c.road.stations[0] for c in cfg.cameras)
    hi = max(c.road.stations[-1] for c in cfg.cameras)
    ok = lo <= cfg.walker.crossing_m <= hi
    return Check(
        "crossing lies inside the surveyed stretch",
        ok,
        f"crossing at {cfg.walker.crossing_m:.0f} m, surveyed {lo:.0f}-{hi:.0f} m",
    )


def _route_watched(cfg: AppConfig) -> Check:
    gaps: List[str] = []
    step = 5.0
    m = cfg.walker.route_start_m
    while m < cfg.walker.route_end_m:      # the end itself is a point, not a stretch
        if not any(c.covers(m) for c in cfg.cameras):
            gaps.append(f"{m:.0f} m")
        m += step
    ok = not gaps
    return Check(
        "every metre of the walker's route has a camera",
        ok,
        "covered" if ok else "unwatched at " + ", ".join(gaps[:6]),
    )


def _assets_exist(cfg: AppConfig) -> List[Check]:
    checks = []
    for cam in cfg.cameras:
        if cam.source.kind == "file":
            ok = os.path.exists(cam.source.path)
            checks.append(
                Check(f"{cam.id}: clip exists", ok, cam.source.path if ok else f"missing: {cam.source.path}")
            )
    ok = os.path.exists(cfg.detector.model)
    checks.append(
        Check("detector model exists", ok, cfg.detector.model if ok else f"missing: {cfg.detector.model}")
    )
    return checks


def check_config(cfg: AppConfig) -> List[Check]:
    checks: List[Check] = [_crossing_surveyed(cfg), _route_watched(cfg)]
    for cam in cfg.cameras:
        checks.append(_axis_in_view(cam))
        checks.append(_scale_plausible(cam))
    checks.extend(_assets_exist(cfg))
    return checks


def assert_runnable(cfg: AppConfig) -> None:
    """Raise ConfigError listing everything that would make the run a lie."""
    failed = [c for c in check_config(cfg) if not c.ok]
    if failed:
        lines = "\n".join(f"  - {c.name}: {c.detail}" for c in failed)
        raise ConfigError("this config cannot be trusted to run:\n" + lines)
