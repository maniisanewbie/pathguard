"""Typed configuration.

Every tunable lives in the config file; nothing downstream hardcodes a
threshold. This module is the only place that knows the JSON layout, so a bad
config fails here with a message that names the field.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple


class ConfigError(ValueError):
    """A config file that cannot be used as written."""


def _need(d: Dict[str, Any], key: str, where: str) -> Any:
    if key not in d:
        raise ConfigError(f"{where}: missing required field '{key}'")
    return d[key]


def _region(value: Any, where: str) -> Tuple[int, int, int, int]:
    try:
        x, y, w, h = (int(v) for v in value)
    except (TypeError, ValueError):
        raise ConfigError(f"{where}: expected [x, y, w, h] of four numbers") from None
    if w <= 0 or h <= 0:
        raise ConfigError(f"{where}: width and height must be positive")
    return x, y, w, h


@dataclass(frozen=True)
class SourceSpec:
    """Where one camera's frames come from.

    kind is one of:
      file    a local video file, optionally starting at start_s and looping
      stream  a live video URL (MJPEG, HLS, RTSP) read frame by frame
      still   a URL that returns a single JPEG/PNG, re-fetched every poll_s
    """

    kind: str
    path: str = ""
    url: str = ""
    start_s: float = 0.0
    target_fps: float = 6.0
    poll_s: float = 2.0

    def __post_init__(self) -> None:
        if self.kind not in ("file", "stream", "still"):
            raise ConfigError(f"source kind must be file, stream or still, not '{self.kind}'")
        if self.kind == "file" and not self.path:
            raise ConfigError("a file source needs a path")
        if self.kind in ("stream", "still") and not self.url:
            raise ConfigError(f"a {self.kind} source needs a url")
        if self.target_fps <= 0:
            raise ConfigError("target_fps must be positive")
        if self.kind == "still" and self.poll_s <= 0:
            raise ConfigError("poll_s must be positive")


@dataclass(frozen=True)
class DetectorConfig:
    model: str
    input_size: int = 640
    score_threshold: float = 0.30
    nms_threshold: float = 0.45

    def __post_init__(self) -> None:
        if not 0.0 < self.score_threshold < 1.0:
            raise ConfigError("detector.score_threshold must be between 0 and 1")


@dataclass(frozen=True)
class RoadConfig:
    """The carriageway as a polyline, with surveyed stations in metres."""

    points: Tuple[Tuple[float, float], ...]
    stations: Tuple[float, ...]
    bearing_deg: float = 0.0
    name: str = ""

    def __post_init__(self) -> None:
        if len(self.points) < 2:
            raise ConfigError("road.points needs at least two points")
        if len(self.stations) != len(self.points):
            raise ConfigError(
                f"road.stations has {len(self.stations)} entries but road.points has {len(self.points)}"
            )
        if any(b <= a for a, b in zip(self.stations, self.stations[1:])):
            raise ConfigError("road.stations must increase along the road")


@dataclass(frozen=True)
class WalkerConfig:
    start_m: float = 160.0
    speed_mps: float = 1.35
    crossing_m: float = 236.0
    route_start_m: float = 30.0
    route_end_m: float = 250.0

    def __post_init__(self) -> None:
        if self.speed_mps <= 0:
            raise ConfigError("walker.speed_mps must be positive")
        if self.route_end_m <= self.route_start_m:
            raise ConfigError("walker.route_end_m must be beyond route_start_m")


@dataclass(frozen=True)
class RiskConfig:
    """When a vehicle becomes a warning and when it becomes a danger.

    The levels are times-to-conflict in seconds, so they mean the same thing
    at 30 km/h and at 80 km/h.
    """

    danger_s: float = 3.0
    warn_s: float = 5.5
    watch_s: float = 9.0
    max_gap_m: float = 140.0
    max_offset_m: float = 60.0
    min_speed_kmh: float = 7.0
    min_gap_m: float = 2.0
    expected_speed_kmh: float = 45.0     # the speed this road expects
    speeding_watch_ratio: float = 1.2
    speeding_warn_ratio: float = 1.5
    wrong_way_offset_m: float = 25.0     # only inside this offset is a reversal the walker's lane
    wrong_way_danger_m: float = 40.0
    drift_within_m: float = 40.0
    drift_mps: float = 0.3
    unlit_within_m: float = 40.0
    unlit_box_brightness: float = 110.0  # a lit vehicle has a bright cluster in its box
    night_brightness: float = 70.0       # a frame darker than this is treated as night
    proximity_warn_m: float = 10.0
    proximity_danger_m: float = 4.0

    def __post_init__(self) -> None:
        if not 0 < self.danger_s <= self.warn_s <= self.watch_s:
            raise ConfigError("risk thresholds must satisfy 0 < danger_s <= warn_s <= watch_s")
        if self.max_gap_m <= 0:
            raise ConfigError("risk.max_gap_m must be positive")


@dataclass(frozen=True)
class UiConfig:
    """How long an alert stays on screen after the risk itself has cleared.

    A warning that flashes for 300 ms is useless to someone looking up from the
    road, and a frame drawn at a clear instant beside a panel that says danger
    is two verdicts in one picture. One hold, applied once, in the state.
    """

    alert_hold_s: float = 6.0

    def __post_init__(self) -> None:
        if self.alert_hold_s < 0:
            raise ConfigError("ui.alert_hold_s cannot be negative")


@dataclass(frozen=True)
class CameraConfig:
    id: str
    name: str
    source: SourceSpec
    crop: Tuple[int, int, int, int]
    detect_roi: Optional[Tuple[int, int, int, int]] = None
    mask: Tuple[Tuple[int, int, int, int], ...] = ()
    trim_bottom: int = 0
    note: str = ""
    lat: Optional[float] = None      # absent when the publisher gives no coordinates
    lon: Optional[float] = None

    @property
    def has_coordinates(self) -> bool:
        return self.lat is not None and self.lon is not None

    @property
    def roi(self) -> Tuple[int, int, int, int]:
        return self.detect_roi or self.crop


@dataclass(frozen=True)
class AppConfig:
    camera: CameraConfig
    detector: DetectorConfig
    road: RoadConfig
    walker: WalkerConfig
    risk: RiskConfig
    ui: UiConfig = UiConfig()
    feeds: Tuple[Dict[str, Any], ...] = ()
    path: str = ""

    @property
    def root(self) -> str:
        """Repository root: relative paths in the config resolve from here."""
        return os.path.dirname(os.path.dirname(os.path.abspath(self.path)))


def _source(raw: Any, where: str, root: str) -> SourceSpec:
    if isinstance(raw, str):
        raw = {"path": raw, "kind": "file"}
    if not isinstance(raw, dict):
        raise ConfigError(f"{where}: source must be a path or an object")
    kind = str(_need(raw, "kind", where)).lower()
    spec = SourceSpec(
        kind=kind,
        path=str(raw.get("path", "")),
        url=str(raw.get("url", "")),
        start_s=float(raw.get("start_s", 0.0)),
        target_fps=float(raw.get("target_fps", 6.0)),
        poll_s=float(raw.get("poll_s", 2.0)),
    )
    if spec.kind == "file" and not os.path.isabs(spec.path):
        spec = SourceSpec(
            kind=spec.kind,
            path=os.path.normpath(os.path.join(root, spec.path)),
            url=spec.url,
            start_s=spec.start_s,
            target_fps=spec.target_fps,
            poll_s=spec.poll_s,
        )
    return spec


def load_config(path: str) -> AppConfig:
    """Read a config file, validate it, and resolve its relative paths."""
    with open(path, "r", encoding="utf-8") as fh:
        try:
            raw = json.load(fh)
        except json.JSONDecodeError as exc:
            raise ConfigError(f"{path}: not valid JSON ({exc})") from None
    root = os.path.dirname(os.path.dirname(os.path.abspath(path)))

    cam_raw = _need(raw, "camera", path)
    source = _source(_need(cam_raw, "source", "camera"), "camera.source", root)
    camera = CameraConfig(
        id=str(cam_raw.get("id", "CAM-1")),
        name=str(_need(cam_raw, "name", "camera")),
        source=source,
        crop=_region(_need(cam_raw, "crop", "camera"), "camera.crop"),
        detect_roi=_region(cam_raw["detect_roi"], "camera.detect_roi") if cam_raw.get("detect_roi") else None,
        mask=tuple(_region(m, "camera.mask") for m in cam_raw.get("mask", ())),
        trim_bottom=int(cam_raw.get("trim_bottom", 0)),
        note=str(cam_raw.get("note", "")),
        lat=None if cam_raw.get("lat") is None else float(cam_raw["lat"]),
        lon=None if cam_raw.get("lon") is None else float(cam_raw["lon"]),
    )

    det_raw = raw.get("detector", {})
    model = str(det_raw.get("model", "models/yolox.onnx"))
    if not os.path.isabs(model):
        model = os.path.normpath(os.path.join(root, model))
    detector = DetectorConfig(
        model=model,
        input_size=int(det_raw.get("input_size", 640)),
        score_threshold=float(det_raw.get("score_threshold", 0.30)),
        nms_threshold=float(det_raw.get("nms_threshold", 0.45)),
    )

    road_raw = _need(raw, "road", path)
    road = RoadConfig(
        points=tuple((float(p[0]), float(p[1])) for p in _need(road_raw, "points", "road")),
        stations=tuple(float(s) for s in _need(road_raw, "stations", "road")),
        bearing_deg=float(road_raw.get("bearing_deg", 0.0)),
        name=str(road_raw.get("name", "")),
    )

    walker = WalkerConfig(**{k: float(v) for k, v in raw.get("walker", {}).items()})
    risk = RiskConfig(**{k: float(v) for k, v in raw.get("risk", {}).items()})
    ui = UiConfig(**{k: float(v) for k, v in raw.get("ui", {}).items()})

    return AppConfig(
        camera=camera,
        detector=detector,
        road=road,
        walker=walker,
        risk=risk,
        ui=ui,
        feeds=tuple(raw.get("feeds", ())),
        path=os.path.abspath(path),
    )
