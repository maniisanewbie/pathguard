"""Typed configuration.

Every tunable lives in the config file; nothing downstream hardcodes a
threshold. This module is the only place that knows the JSON layout, so a bad
config fails here with a message that names the field.

A config describes a corridor and the cameras watching it. Each camera has its
own image crop and its own road axis, and says which stretch of the corridor it
covers; the walker is measured along the corridor, so handing over from one
camera to the next is a matter of which camera covers the metre they are
standing on.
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
      recording  a video file captured from a live public traffic camera; it
                 needs a path, and the camera entry names its source and time
    """

    kind: str
    path: str = ""
    url: str = ""
    start_s: float = 0.0
    target_fps: float = 6.0
    poll_s: float = 2.0
    # A capture of a stalling live stream can run a few percent fast: the frames
    # are real, the container clock is not. This puts the timeline back on real
    # seconds, so a speed measured from it is not quietly low.
    timebase_scale: float = 1.0

    def __post_init__(self) -> None:
        if self.timebase_scale <= 0:
            raise ConfigError("timebase_scale must be positive")
        if self.kind not in ("file", "stream", "still", "recording"):
            raise ConfigError(
                f"source kind must be file, stream, still or recording, not '{self.kind}'")
        if self.kind in ("file", "recording") and not self.path:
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
    per_class_nms: bool = True
    max_boxes: int = 60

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

    The conflict-path levels are times-to-conflict in seconds, so they mean the
    same thing at 30 km/h and at 80 km/h.
    """

    danger_s: float = 3.0
    warn_s: float = 5.5
    watch_s: float = 9.0
    max_gap_m: float = 140.0
    max_offset_m: float = 60.0
    min_speed_kmh: float = 7.0
    min_gap_m: float = 2.0
    expected_speed_kmh: float = 45.0
    speeding_watch_ratio: float = 1.2
    speeding_warn_ratio: float = 1.5
    # A measured speed this many times the road's expected speed is a tracking
    # error, not a vehicle: the track is dropped from every speed-derived
    # signal and shows no number rather than a wrong one.
    speed_ceiling_ratio: float = 2.0
    wrong_way_offset_m: float = 25.0
    wrong_way_danger_m: float = 40.0
    drift_within_m: float = 40.0
    drift_mps: float = 0.3
    unlit_within_m: float = 40.0
    unlit_box_brightness: float = 110.0
    night_brightness: float = 70.0
    proximity_warn_m: float = 10.0
    proximity_danger_m: float = 4.0
    presence_watch_m: float = 40.0   # presence-only cameras: how near counts as notable

    def __post_init__(self) -> None:
        if not 0 < self.danger_s <= self.warn_s <= self.watch_s:
            raise ConfigError("risk thresholds must satisfy 0 < danger_s <= warn_s <= watch_s")
        if self.max_gap_m <= 0:
            raise ConfigError("risk.max_gap_m must be positive")
        if self.speed_ceiling_ratio <= 1.0:
            raise ConfigError("risk.speed_ceiling_ratio must be above 1")


@dataclass(frozen=True)
class UiConfig:
    """How long a raised level stays on the walker's screen.

    Display only. The risk, the level transitions and the alert history are
    untouched by this number; it exists because a warning that is on screen for
    half a second is a warning that never happened. A higher level interrupts a
    held one and restarts the clock.
    """

    banner_min_hold_s: float = 3.5

    def __post_init__(self) -> None:
        if self.banner_min_hold_s < 0:
            raise ConfigError("ui.banner_min_hold_s cannot be negative")


@dataclass(frozen=True)
class WhatsAppConfig:
    """Whether alerts are also delivered on WhatsApp, and to which number.

    Off unless a config says otherwise. The token is read from the environment
    at run time and is never written into the repository, so a checkout with
    `enabled: true` but no token cannot send either: it reports the missing
    variable and leaves the phone page to do the warning.
    """

    enabled: bool = False
    phone_number_id: str = ""
    to: str = ""
    token_env: str = "PATHGUARD_WHATSAPP_TOKEN"
    api_version: str = "v21.0"
    min_interval_s: float = 20.0
    timeout_s: float = 5.0
    verify_token: str = ""
    app_secret_env: str = "PATHGUARD_WHATSAPP_APP_SECRET"

    def __post_init__(self) -> None:
        if self.min_interval_s < 0:
            raise ConfigError("whatsapp.min_interval_s cannot be negative")
        if self.timeout_s <= 0:
            raise ConfigError("whatsapp.timeout_s must be positive")
        if self.enabled and not self.phone_number_id:
            raise ConfigError("whatsapp.enabled needs whatsapp.phone_number_id")
        if self.enabled and not self.to:
            raise ConfigError("whatsapp.enabled needs whatsapp.to")


@dataclass(frozen=True)
class ChatConfig:
    """The optional language-model layer on top of the templated answers.

    Off unless a config turns it on, and inert without a key: the templated
    answers in `pathguard/chat.py` work with no key, no network and no account,
    and they are what answers whenever this is off or the model fails. The key
    is read from the environment at run time and is never in a config that ships.
    """

    enabled: bool = False
    model: str = "gpt-4o-mini"
    token_env: str = "OPENAI_API_KEY"
    timeout_s: float = 4.0
    max_tokens: int = 120
    min_interval_s: float = 10.0

    def __post_init__(self) -> None:
        if self.timeout_s <= 0:
            raise ConfigError("chat.timeout_s must be positive")
        if self.max_tokens <= 0:
            raise ConfigError("chat.max_tokens must be positive")
        if self.min_interval_s < 0:
            raise ConfigError("chat.min_interval_s cannot be negative")


@dataclass(frozen=True)
class LocationConfig:
    """How a position shared over WhatsApp is treated.

    A shared pin replaces the simulated route while it is fresh. `max_age_s` is
    how long a pin counts as the walker's position before the route takes over
    again, and `max_offset_m` is how far off the road axis a pin may fall before
    it is refused rather than snapped onto the corridor. `max_catalog_m` is how
    far a pin may be from the nearest public camera in the catalog before that
    camera is refused too: a pedestrian's pin picks a camera they could be
    standing at, not the nearest one on the planet.
    """

    max_age_s: float = 120.0
    max_offset_m: float = 50.0
    max_catalog_m: float = 2000.0

    def __post_init__(self) -> None:
        if self.max_age_s <= 0:
            raise ConfigError("location.max_age_s must be positive")
        if self.max_offset_m <= 0:
            raise ConfigError("location.max_offset_m must be positive")
        if self.max_catalog_m <= 0:
            raise ConfigError("location.max_catalog_m must be positive")


@dataclass(frozen=True)
class CameraConfig:
    id: str
    name: str
    source: SourceSpec
    crop: Tuple[int, int, int, int]
    road: RoadConfig
    covers_m: Tuple[float, float] = (0.0, 1.0e9)
    detect_roi: Optional[Tuple[int, int, int, int]] = None
    mask: Tuple[Tuple[int, int, int, int], ...] = ()
    trim_bottom: int = 0
    note: str = ""
    lat: Optional[float] = None      # absent when the publisher gives no coordinates
    lon: Optional[float] = None
    # Provenance of a recording of a live camera: where it came from, which
    # camera it is, and when it was captured. Empty for a live source.
    source_url: str = ""
    place: str = ""
    captured_at: str = ""
    speed_is_estimate: bool = False   # set when the scale is an assumption, not a calibration

    @property
    def is_recording(self) -> bool:
        """True for a recording of a live camera, which is never called live."""
        return self.source.kind == "recording"

    def __post_init__(self) -> None:
        # A recording has to name the camera it came from and when. Without
        # that, nobody reading the console can tell what they are looking at,
        # and a traffic-camera recording would be indistinguishable from any
        # other footage.
        if self.is_recording:
            missing = [k for k in ("source_url", "place", "captured_at")
                       if not getattr(self, k).strip()]
            if missing:
                raise ConfigError(
                    f"camera {self.id}: a recording must name its {', '.join(missing)}: "
                    f"the camera's source URL, the place, and the capture time")

    @property
    def has_coordinates(self) -> bool:
        return self.lat is not None and self.lon is not None

    @property
    def roi(self) -> Tuple[int, int, int, int]:
        return self.detect_roi or self.crop

    def covers(self, corridor_m: float) -> bool:
        return self.covers_m[0] <= corridor_m < self.covers_m[1]

    @property
    def span_m(self) -> float:
        return max(0.0, self.covers_m[1] - self.covers_m[0])


@dataclass(frozen=True)
class AppConfig:
    cameras: Tuple[CameraConfig, ...]
    detector: DetectorConfig
    walker: WalkerConfig
    risk: RiskConfig
    ui: UiConfig = UiConfig()
    whatsapp: WhatsAppConfig = WhatsAppConfig()
    chat: ChatConfig = ChatConfig()
    location: LocationConfig = LocationConfig()
    catalog: str = ""
    feeds: Tuple[Dict[str, Any], ...] = ()
    path: str = ""

    def __post_init__(self) -> None:
        if not self.cameras:
            raise ConfigError("a config needs at least one camera")
        ids = [c.id for c in self.cameras]
        if len(set(ids)) != len(ids):
            raise ConfigError("camera ids must be unique")

    @property
    def root(self) -> str:
        """Repository root: relative paths in the config resolve from here."""
        return os.path.dirname(os.path.dirname(os.path.abspath(self.path)))

    def camera_for(self, corridor_m: float) -> CameraConfig:
        """The camera watching this metre of the corridor.

        If no camera claims the metre, the nearest one takes it rather than
        leaving the walker unwatched, which is what a gap in coverage would
        otherwise mean.
        """
        for cam in self.cameras:
            if cam.covers(corridor_m):
                return cam
        return min(
            self.cameras,
            key=lambda c: min(abs(corridor_m - c.covers_m[0]), abs(corridor_m - c.covers_m[1])),
        )

    def camera(self, camera_id: str) -> CameraConfig:
        for cam in self.cameras:
            if cam.id == camera_id:
                return cam
        raise ConfigError(f"no camera with id '{camera_id}'")


def _road(raw: Any, where: str) -> RoadConfig:
    return RoadConfig(
        points=tuple((float(p[0]), float(p[1])) for p in _need(raw, "points", where)),
        stations=tuple(float(s) for s in _need(raw, "stations", where)),
        bearing_deg=float(raw.get("bearing_deg", 0.0)),
        name=str(raw.get("name", "")),
    )


def _source(raw: Any, where: str, root: str) -> SourceSpec:
    if isinstance(raw, str):
        raw = {"path": raw, "kind": "file"}
    if not isinstance(raw, dict):
        raise ConfigError(f"{where}: source must be a path or an object")
    spec = SourceSpec(
        kind=str(_need(raw, "kind", where)).lower(),
        path=str(raw.get("path", "")),
        url=str(raw.get("url", "")),
        start_s=float(raw.get("start_s", 0.0)),
        target_fps=float(raw.get("target_fps", 6.0)),
        poll_s=float(raw.get("poll_s", 2.0)),
        timebase_scale=float(raw.get("timebase_scale", 1.0)),
    )
    if spec.kind == "file" and not os.path.isabs(spec.path):
        spec = SourceSpec(
            kind=spec.kind,
            path=os.path.normpath(os.path.join(root, spec.path)),
            url=spec.url,
            start_s=spec.start_s,
            target_fps=spec.target_fps,
            poll_s=spec.poll_s,
            timebase_scale=spec.timebase_scale,
        )
    return spec


def _camera(raw: Dict[str, Any], where: str, root: str, default_road: Optional[RoadConfig]) -> CameraConfig:
    road_raw = raw.get("road")
    road = _road(road_raw, f"{where}.road") if road_raw else default_road
    if road is None:
        raise ConfigError(f"{where}: no road axis, and no default road at the top level")
    covers = raw.get("covers_m", (0.0, 1.0e9))
    try:
        covers = (float(covers[0]), float(covers[1]))
    except (TypeError, ValueError, IndexError):
        raise ConfigError(f"{where}.covers_m: expected [start_m, end_m]") from None
    if covers[1] <= covers[0]:
        raise ConfigError(f"{where}.covers_m: end must be beyond start")
    return CameraConfig(
        id=str(raw.get("id", where)),
        name=str(_need(raw, "name", where)),
        source=_source(_need(raw, "source", where), f"{where}.source", root),
        crop=_region(_need(raw, "crop", where), f"{where}.crop"),
        road=road,
        covers_m=covers,
        detect_roi=_region(raw["detect_roi"], f"{where}.detect_roi") if raw.get("detect_roi") else None,
        mask=tuple(_region(m, f"{where}.mask") for m in raw.get("mask", ())),
        trim_bottom=int(raw.get("trim_bottom", 0)),
        note=str(raw.get("note", "")),
        lat=None if raw.get("lat") is None else float(raw["lat"]),
        lon=None if raw.get("lon") is None else float(raw["lon"]),
        source_url=str(raw.get("source_url", "")),
        speed_is_estimate=bool(raw.get("speed_is_estimate", False)),
        place=str(raw.get("place", "")),
        captured_at=str(raw.get("captured_at", "")),
    )


def load_config(path: str) -> AppConfig:
    """Read a config file, validate it, and resolve its relative paths."""
    with open(path, "r", encoding="utf-8") as fh:
        try:
            raw = json.load(fh)
        except json.JSONDecodeError as exc:
            raise ConfigError(f"{path}: not valid JSON ({exc})") from None
    root = os.path.dirname(os.path.dirname(os.path.abspath(path)))

    default_road = _road(raw["road"], "road") if raw.get("road") else None
    cams_raw = raw.get("cameras")
    if cams_raw is None and raw.get("camera"):
        cams_raw = [raw["camera"]]          # a single-camera config still works
    if not cams_raw:
        raise ConfigError(f"{path}: needs a 'cameras' list")
    cameras = tuple(
        _camera(cam, f"cameras[{i}]", root, default_road) for i, cam in enumerate(cams_raw)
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
        per_class_nms=bool(det_raw.get("per_class_nms", True)),
        max_boxes=int(det_raw.get("max_boxes", 60)),
    )

    walker = WalkerConfig(**{k: float(v) for k, v in raw.get("walker", {}).items()})
    risk = RiskConfig(**{k: float(v) for k, v in raw.get("risk", {}).items()})
    ui = UiConfig(**{k: float(v) for k, v in raw.get("ui", {}).items()})
    wa_raw = raw.get("whatsapp", {}) or {}
    whatsapp = WhatsAppConfig(
        enabled=bool(wa_raw.get("enabled", False)),
        phone_number_id=str(wa_raw.get("phone_number_id", "")),
        to=str(wa_raw.get("to", "")),
        token_env=str(wa_raw.get("token_env", "PATHGUARD_WHATSAPP_TOKEN")),
        api_version=str(wa_raw.get("api_version", "v21.0")),
        min_interval_s=float(wa_raw.get("min_interval_s", 20.0)),
        timeout_s=float(wa_raw.get("timeout_s", 5.0)),
        verify_token=str(wa_raw.get("verify_token", "")),
        app_secret_env=str(wa_raw.get("app_secret_env", "PATHGUARD_WHATSAPP_APP_SECRET")),
    )

    chat_raw = raw.get("chat", {}) or {}
    chat = ChatConfig(
        enabled=bool(chat_raw.get("enabled", False)),
        model=str(chat_raw.get("model", "gpt-4o-mini")),
        token_env=str(chat_raw.get("token_env", "OPENAI_API_KEY")),
        timeout_s=float(chat_raw.get("timeout_s", 4.0)),
        max_tokens=int(chat_raw.get("max_tokens", 120)),
        min_interval_s=float(chat_raw.get("min_interval_s", 10.0)),
    )

    loc_raw = raw.get("location", {}) or {}
    location = LocationConfig(
        max_age_s=float(loc_raw.get("max_age_s", 120.0)),
        max_offset_m=float(loc_raw.get("max_offset_m", 50.0)),
    )

    catalog_raw = str(raw.get("catalog", "") or "")
    catalog = os.path.normpath(os.path.join(root, catalog_raw)) if catalog_raw else ""

    return AppConfig(
        cameras=cameras,
        detector=detector,
        walker=walker,
        risk=risk,
        ui=ui,
        whatsapp=whatsapp,
        chat=chat,
        location=location,
        catalog=catalog,
        feeds=tuple(raw.get("feeds", ())),
        path=os.path.abspath(path),
    )
