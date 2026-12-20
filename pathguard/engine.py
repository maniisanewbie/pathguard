"""The loop: frames in, state out.

One thread reads the camera, detects and tracks vehicles, projects them onto
the road axis, measures their speed, scores the walker's risk and publishes a
snapshot for the two pages. Nothing here knows about HTTP.
"""
from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import cv2
import numpy as np

from .annotate import annotate
from .config import AppConfig
from .detection import VEHICLE_CLASS_IDS, Detector
from .geometry import RoadAxis, in_region, station_to_latlon
from .risk import Risk, Vehicle, assess, is_escalation, refresh
from .sources import CameraSource, open_source
from .speed import SpeedEstimator
from .tracking import Tracker

STALE_AFTER_S = 2.0
ALERT_HISTORY = 8


@dataclass
class Walker:
    """A pedestrian walking the footway towards a marked crossing."""

    station_m: float = 160.0
    speed_mps: float = 1.35
    crossing_m: float = 236.0
    route_start_m: float = 30.0
    route_end_m: float = 250.0
    lat: Optional[float] = None
    lon: Optional[float] = None
    state: str = "walking"

    def step(self, dt: float) -> None:
        if dt <= 0:
            return
        self.station_m += self.speed_mps * dt
        if self.station_m > self.route_end_m:
            self.station_m = self.route_start_m
        self.state = "crossing" if abs(self.station_m - self.crossing_m) < 12 else "walking"

    @property
    def distance_to_crossing_m(self) -> float:
        return abs(self.crossing_m - self.station_m)


class LiveState:
    """What the pages read. Guarded by one lock."""

    def __init__(self, cfg: AppConfig) -> None:
        self.lock = threading.Lock()
        self.cfg = cfg
        self.walker = Walker(
            station_m=cfg.walker.start_m,
            speed_mps=cfg.walker.speed_mps,
            crossing_m=cfg.walker.crossing_m,
            route_start_m=cfg.walker.route_start_m,
            route_end_m=cfg.walker.route_end_m,
        )
        self.vehicles: Dict[int, Vehicle] = {}
        self.risk = Risk()
        self.alert_risk: Optional[Risk] = None
        self.alert_at = 0.0
        self.frame_risk: Optional[Risk] = None
        self.frame_jpeg: Optional[bytes] = None
        self.alert_history: List[dict] = []
        self.updated_at = time.time()
        self.fps = 0.0
        self.frames = 0
        self.source_kind = cfg.camera.source.kind
        self.source_label = ""

    def display_risk(self, now: Optional[float] = None) -> Risk:
        """What every surface shows: the live risk, or the alert still being held.

        The frame, the phone and the console all read this, so they cannot
        contradict each other.
        """
        now = time.time() if now is None else now
        if self.risk.actionable:
            return self.risk
        if self.alert_risk is not None and now - self.alert_at < self.cfg.ui.alert_hold_s:
            return self.alert_risk
        return self.risk

    def snapshot(self) -> dict:
        with self.lock:
            now = time.time()
            cam = self.cfg.camera
            if cam.has_coordinates:
                self.walker.lat, self.walker.lon = station_to_latlon(
                    self.walker.station_m,
                    self.walker.crossing_m,
                    cam.lat,
                    cam.lon,
                    self.cfg.road.bearing_deg,
                )
            else:
                self.walker.lat = self.walker.lon = None
            vehicles = [
                {
                    "id": v.track_id,
                    "station_m": round(v.station_m, 1),
                    "offset_m": round(v.offset_m, 1),
                    "speed_kmh": round(v.speed_kmh, 0),
                    "gap_m": round(self.walker.station_m - v.station_m, 1),
                    "moving": v.speed_kmh >= 7.0,
                }
                for v in self.vehicles.values()
            ]
            vehicles.sort(key=lambda v: (v["gap_m"] < 0, abs(v["gap_m"])))
            shown = self.frame_risk or self.display_risk(now)
            risk = {
                "level": shown.level,
                "held": shown.level != self.risk.level,
                "ttc_s": shown.ttc_s,
                "gap_m": shown.gap_m,
                "vehicle_id": shown.vehicle_id,
                "speed_kmh": None if shown.speed_kmh is None else round(shown.speed_kmh),
                "message": shown.message,
                "reason": shown.reason,
                "signals": [sig.name for sig in shown.signals],
                "live_level": self.risk.level,
                "age_s": round(now - self.updated_at, 1),
            }
            return {
                "t": round(now, 2),
                "walker": {
                    "station_m": round(self.walker.station_m, 1),
                    "state": self.walker.state,
                    "lat": None if self.walker.lat is None else round(self.walker.lat, 6),
                    "lon": None if self.walker.lon is None else round(self.walker.lon, 6),
                    "speed_mps": self.walker.speed_mps,
                    "distance_to_crossing_m": round(self.walker.distance_to_crossing_m, 1),
                },
                "camera": {
                    "id": cam.id,
                    "name": cam.name,
                    "lat": cam.lat,
                    "lon": cam.lon,
                    "source_kind": self.source_kind,
                    "source_label": self.source_label,
                },
                "risk": risk,
                "vehicles": vehicles[:10],
                "vehicle_count": len(vehicles),
                "alerts": self.alert_history[-6:],
                "fps": round(self.fps, 1),
                "frames": self.frames,
            }


class Engine:
    """Reads the camera, tracks vehicles, and scores risk for the walker."""

    def __init__(
        self,
        cfg: AppConfig,
        source: Optional[CameraSource] = None,
        detector: Optional[Detector] = None,
    ) -> None:
        self.cfg = cfg
        self.source = source or open_source(cfg.camera.source, cfg.camera.id)
        self.detector = detector or Detector(
            cfg.detector.model,
            input_size=cfg.detector.input_size,
            score_threshold=cfg.detector.score_threshold,
            nms_threshold=cfg.detector.nms_threshold,
            classes=VEHICLE_CLASS_IDS,
        )
        self.road = RoadAxis(
            cfg.road.points, stations=cfg.road.stations
        )
        self.tracker = Tracker()
        self.speeds: Dict[int, SpeedEstimator] = {}
        self.laterals: Dict[int, SpeedEstimator] = {}
        self.state = LiveState(cfg)
        self.state.source_label = self.source.label
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._last_clock: Optional[float] = None

    # -- lifecycle -----------------------------------------------------
    def start(self) -> None:
        self._thread = threading.Thread(target=self._run, name="pathguard-engine", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=3.0)
        self.source.close()

    # -- the loop ------------------------------------------------------
    def _run(self) -> None:
        frames_done = 0
        last_wall = time.time()
        try:
            for frame in self.source.frames():
                if self._stop.is_set():
                    break
                clock = frame.wall if self.source.is_live else frame.t
                if self._last_clock is not None:
                    with self.state.lock:
                        self.state.walker.step(clock - self._last_clock)
                self._last_clock = clock
                self._process(frame.image, frame.t)
                frames_done += 1
                now = time.time()
                if now - last_wall >= 1.0:
                    with self.state.lock:
                        self.state.fps = frames_done / (now - last_wall)
                        self.state.frames += frames_done
                    frames_done = 0
                    last_wall = now
        finally:
            self.source.close()

    def _process(self, frame: np.ndarray, t: float) -> None:
        cam = self.cfg.camera
        if cam.trim_bottom:
            frame = frame[: frame.shape[0] - cam.trim_bottom]
        x, y, w, h = cam.roi
        dets = self.detector.detect(frame[y : y + h, x : x + w])
        for d in dets:
            d.x1 += x
            d.x2 += x
            d.y1 += y
            d.y2 += y
        inside = [d for d in dets if in_region(d.ground_point, cam.crop)]
        tracks = self.tracker.update(inside, t)
        grey = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        night = float(grey.mean()) < self.cfg.risk.night_brightness

        now = time.time()
        with self.state.lock:
            seen = set()
            for tr in tracks:
                seen.add(tr.track_id)
                station, offset = self.road.project(*tr.ground)
                est = self.speeds.setdefault(tr.track_id, SpeedEstimator())
                est.add(t, station)
                lat = self.laterals.setdefault(tr.track_id, SpeedEstimator())
                lat.add(t, offset)
                speed = est.speed()
                if speed is None:
                    continue          # not enough motion yet to claim a speed
                x1, y1, x2, y2 = (int(max(0, tr.box[0])), int(max(0, tr.box[1])),
                                  int(min(frame.shape[1] - 1, tr.box[2])), int(min(frame.shape[0] - 1, tr.box[3])))
                unlit = False
                if night and x2 > x1 + 4 and y2 > y1 + 4:
                    patch = grey[y1:y2, x1:x2]
                    unlit = float(np.percentile(patch, 95)) < self.cfg.risk.unlit_box_brightness
                self.state.vehicles[tr.track_id] = Vehicle(
                    track_id=tr.track_id,
                    station_m=station,
                    offset_m=offset,
                    speed_mps=speed,
                    box=tr.box,
                    seen_at=now,
                    offset_mps=lat.speed() or 0.0,
                    unlit=unlit,
                )
            # A track that has gone away takes its vehicle and its history with it.
            for vid in [v for v, veh in self.state.vehicles.items() if v not in seen and now - veh.seen_at > STALE_AFTER_S]:
                del self.state.vehicles[vid]
            for vid in [v for v in self.speeds if v not in seen]:
                del self.speeds[vid]
            for vid in [v for v in self.laterals if v not in seen]:
                del self.laterals[vid]
            self._score(now, night)
            self.state.updated_at = now
            walker_station = self.state.walker.station_m
            vehicles = list(self.state.vehicles.values())
            risk = refresh(self.state.display_risk(now), walker_station, vehicles, night)
            # The pages describe the frame on screen, so they quote its risk.
            self.state.frame_risk = risk

        drawn = annotate(
            frame, cam, self.road, walker_station,
            self.cfg.walker.crossing_m, vehicles, risk, self.state.source_kind,
        )
        ok, jpg = cv2.imencode(".jpg", drawn, [int(cv2.IMWRITE_JPEG_QUALITY), 82])
        if ok:
            with self.state.lock:
                self.state.frame_jpeg = jpg.tobytes()

    def _score(self, now: float, night: bool = False) -> None:
        """Score the walker's risk and log the escalations. Caller holds the lock."""
        previous = self.state.risk.level
        risk = assess(self.state.walker.station_m, self.state.vehicles.values(), self.cfg.risk, night)
        self.state.risk = risk
        if risk.actionable:
            self.state.alert_risk = risk
            self.state.alert_at = now
        if is_escalation(previous, risk.level):
            self.state.alert_history.append(
                {
                    "t": round(now, 1),
                    "level": risk.level,
                    "ttc_s": None if risk.ttc_s is None else round(risk.ttc_s, 1),
                    "gap_m": None if risk.gap_m is None else round(risk.gap_m, 0),
                    "vehicle": risk.vehicle_id,
                    "reason": risk.reason,
                    "signals": [s.name for s in risk.signals],
                    "speed_kmh": None if risk.speed_kmh is None else round(risk.speed_kmh, 0),
                }
            )
            del self.state.alert_history[:-ALERT_HISTORY]
