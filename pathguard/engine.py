"""The loop: cameras in, state out.

One worker thread per camera reads frames, detects and tracks vehicles, and
projects them onto that camera's road axis. One scorer thread decides which
camera is watching the walker, scores the risk from that camera's vehicles, and
records the handover when the walker walks into the next camera's stretch.

A camera whose source is a refreshing still cannot measure motion: one frame per
refresh is not a speed. Those cameras run in presence mode, and everything that
needs a speed or a countdown is switched off for them rather than estimated.
"""
from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field, replace
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from .annotate import annotate
from .config import AppConfig, CameraConfig
from .detection import VEHICLE_CLASS_IDS, Detector
from .geometry import RoadAxis, in_region, latlon_to_station, station_to_latlon
from .notify import WhatsAppChannel
from .catalog import Catalog
from .config import RoadConfig, SourceSpec
from .risk import RANK, Risk, Vehicle, assess, assess_presence, is_escalation, refresh, speed_is_plausible
from .sources import CameraSource, open_source
from .speed import SpeedEstimator
from .tracking import Tracker

STALE_AFTER_S = 2.0
ALERT_HISTORY = 20
MEASURABLE_KINDS = ("stream",)     # kinds that give consecutive frames

# What the detector's classes are called in front of a person.
TYPE_NAMES = {
    "motorcycle": "two-wheeler",
    "bicycle": "cycle",
    "car": "car",
    "truck": "truck",
    "bus": "bus",
}
HANDOFF_HISTORY = 20
SCORE_HZ = 10.0


@dataclass
class Walker:
    """A pedestrian walking the corridor towards a marked crossing."""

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
        self.state = "crossing" if abs(self.crossing_m - self.station_m) < 12 else "walking"

    @property
    def distance_to_crossing_m(self) -> float:
        return abs(self.crossing_m - self.station_m)


@dataclass
class CameraState:
    """What one camera worker publishes."""

    camera: CameraConfig
    mode: str                       # "measured" or "presence"
    vehicles: Dict[int, Vehicle] = field(default_factory=dict)
    frame_jpeg: Optional[bytes] = None
    fps: float = 0.0
    frames: int = 0
    updated_at: float = 0.0
    last_refresh_s: Optional[float] = None   # for a still camera: seconds between frames
    source_t: Optional[float] = None         # the source's own clock, in seconds
    last_frame_wall: Optional[float] = None  # when the last frame arrived, wall clock
    source_error: str = ""                   # why the source stopped, if it did


class LiveState:
    """What the pages read. Guarded by one lock."""

    def __init__(self, cfg: AppConfig) -> None:
        self.sources: Dict[str, object] = {}     # camera id -> its source, for its last_error
        self.lock = threading.Lock()
        self.cfg = cfg
        self.walker = Walker(
            station_m=cfg.walker.start_m,
            speed_mps=cfg.walker.speed_mps,
            crossing_m=cfg.walker.crossing_m,
            route_start_m=cfg.walker.route_start_m,
            route_end_m=cfg.walker.route_end_m,
        )
        self.cameras: Dict[str, CameraState] = {}
        self.active_camera_id: str = cfg.cameras[0].id
        self.risk = Risk()
        self.display_risk_held: Optional[Risk] = None
        self.display_level = "clear"
        self.shared: Optional[dict] = None       # the last position shared over WhatsApp
        self.selection: str = "simulated route"  # why the active camera is the active one
        self.extra: Dict[str, CameraConfig] = {}  # catalog cameras adopted at run time
        self.catalog = None                       # set by the engine, see Engine.__init__
        self.display_until = 0.0
        self.frame_risk: Optional[Risk] = None
        self.alert_history: List[dict] = []
        self.handoffs: List[dict] = []
        self.updated_at = time.time()

    # -- the one view every surface reads ---------------------------------
    def display_risk(self, now: Optional[float] = None) -> Risk:
        """What every surface shows: the live risk, or a banner still held.

        Display only. The hold keeps a raised level on screen for a minimum
        time; it changes no risk, no level transition and no alert history. A
        walker cannot read a banner that is up for half a second, and a warning
        nobody read is a warning that never happened.
        """
        now = time.time() if now is None else now
        if self.display_risk_held is not None and now < self.display_until:
            return self.display_risk_held
        return self.risk

    def camera_config(self, camera_id: str):
        """A configured camera or one adopted from the catalog."""
        if camera_id in self.extra:
            return self.extra[camera_id]
        return self.cfg.camera(camera_id)

    def position(self, now: Optional[float] = None) -> Tuple[str, float]:
        """("shared" | "simulated", station in metres).

        A shared pin drives the walker while it is fresh; after
        `location.max_age_s` the simulated route takes over again, and the
        snapshot says which one is in use.
        """
        now = time.time() if now is None else now
        if self.shared and now - float(self.shared.get("t", 0.0)) <= self.cfg.location.max_age_s:
            return "shared", float(self.shared["station_m"])
        return "simulated", self.walker.station_m

    def catalog_summary(self, limit: int = 6) -> dict:
        """What the catalog holds, and the honest status of the nearest cameras."""
        if not self.catalog:
            return {"count": 0, "cameras": []}
        near = []
        if self.walker.lat is not None and self.walker.lon is not None:
            for entry, distance in self.catalog.near(self.walker.lat, self.walker.lon, limit):
                state = self.cameras.get(entry.id)
                if entry.kind == "still":
                    # It fetches live, but one frame every 30 s cannot measure
                    # speed, so it is never the watching camera: that is the
                    # useful thing to say about it, ahead of whether we adopted it.
                    status = "still image, cannot measure speed"
                elif state is None:
                    status = "not adopted"
                elif not state.frames:
                    status = "unreachable"
                elif entry.kind == "file":
                    status = "recorded fallback"
                else:
                    status = "live stream"
                near.append({
                    "id": entry.id, "name": entry.name, "kind": entry.kind,
                    "distance_m": round(distance), "status": status,
                })
        return {
            "count": len(self.catalog),
            "source": self.catalog.meta.get("source", ""),
            "licence": self.catalog.meta.get("licence", ""),
            "stream_source": self.catalog.meta.get("stream_source", ""),
            "stream_licence": self.catalog.meta.get("stream_licence", ""),
            "watching": self.active_camera_id,
            "cameras": near,
        }

    def active(self) -> CameraState:
        return self.cameras[self.active_camera_id]

    def snapshot(self, now: Optional[float] = None) -> dict:
        with self.lock:
            now = time.time() if now is None else now
            cam = self.camera_config(self.active_camera_id)
            state = self.cameras[self.active_camera_id]
            if cam.has_coordinates:
                self.walker.lat, self.walker.lon = station_to_latlon(
                    self.walker.station_m, cam.covers_m[0], cam.lat, cam.lon, cam.road.bearing_deg
                )
            else:
                self.walker.lat = self.walker.lon = None
            shown = self.display_risk(now)
            vehicles = [
                {
                    "id": v.track_id,
                    "station_m": round(v.station_m, 1),
                    "offset_m": round(v.offset_m, 1),
                    "speed_kmh": None
                    if (not v.speed_known or state.mode == "presence"
                        or not speed_is_plausible(v, self.cfg.risk))
                    else round(v.speed_kmh, 0),
                    "gap_m": round(self.walker.station_m - v.station_m, 1),
                    # A vehicle going the wrong way is moving; it is not parked.
                    "moving": state.mode == "presence" or abs(v.speed_kmh) >= 7.0,
                    # The class the detector reported for this box. Nothing is
                    # inferred beyond it: a car is a car even if it might be an
                    # auto-rickshaw, because the model cannot tell them apart.
                    "type": TYPE_NAMES.get(v.class_name, v.class_name),
                }
                for v in state.vehicles.values()
            ]
            vehicles.sort(key=lambda v: (v["gap_m"] < 0, abs(v["gap_m"])))
            return {
                "t": round(now, 2),
                "walker": {
                    "position_source": self.position(now)[0],
                    "shared": None if not self.shared else {
                        "age_s": round(now - float(self.shared["t"]), 1),
                        "station_m": round(float(self.shared["station_m"]), 1),
                        "offset_m": round(float(self.shared["offset_m"]), 1),
                        "camera": self.shared.get("camera"),
                        "name": self.shared.get("name", ""),
                        "address": self.shared.get("address", ""),
                        "fresh": now - float(self.shared["t"]) <= self.cfg.location.max_age_s,
                    },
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
                    "mode": state.mode,
                    "source_kind": cam.source.kind,
                    "source_label": cam.source.label if hasattr(cam.source, "label") else cam.source.kind,
                    "note": cam.note,
                    "covers_m": [cam.covers_m[0], cam.covers_m[1]],
                    "chosen_because": self.selection,
                    "kind": cam.source.kind,
                    # A recording is never live, however fresh its frames are:
                    # it is a capture of a camera, and it says so everywhere.
                    "live": (not cam.is_recording) and bool(state.frames)
                            and state.last_frame_wall is not None
                            and (now - state.last_frame_wall) <= max(5.0, 3.0 * (cam.source.poll_s or 1.0)),
                    "recorded": cam.is_recording,
                    "source_error": (state.source_error
                                     or getattr(self.sources.get(cam.id), "last_error", "")),
                    "speed_is_estimate": bool(cam.speed_is_estimate),
                    "source_url": cam.source_url,
                    "place": cam.place,
                    "captured_at": cam.captured_at,
                    "fetched_at": None if state.last_frame_wall is None else round(state.last_frame_wall, 1),
                    "frame_age_s": None if state.last_frame_wall is None else round(now - state.last_frame_wall, 1),
                    "uncalibrated": cam.id in self.extra,
                    "refresh_s": state.last_refresh_s if state.mode == "presence" else None,
                },
                "cameras": [
                    {
                        "id": c.id,
                        "name": c.name,
                        "mode": self.cameras[c.id].mode,
                        "covers_m": [c.covers_m[0], c.covers_m[1]],
                        "active": c.id == self.active_camera_id,
                        "fps": round(self.cameras[c.id].fps, 1),
                        "vehicles": len(self.cameras[c.id].vehicles),
                        "refresh_s": self.cameras[c.id].last_refresh_s,
                    }
                    for c in list(self.cfg.cameras) + list(self.extra.values())
                ],
                "risk": {
                    "level": shown.level,
                    "held": shown.level != self.risk.level,
                    "mode": state.mode,
                    "ttc_s": shown.ttc_s,
                    "gap_m": shown.gap_m,
                    "vehicle_id": shown.vehicle_id,
                    "speed_kmh": None if state.mode == "presence" else shown.speed_kmh,
                    "message": shown.message,
                    "reason": shown.reason,
                    "signals": [sig.name for sig in shown.signals],
                    "limit_kmh": (shown.limit_kmh if shown.limit_kmh is not None
                                  else (round(self.cfg.risk.expected_speed_kmh, 0)
                                        if self.cfg.risk.expected_speed_kmh > 0 else None)),
                    "live_level": self.risk.level,
                    "age_s": round(now - self.updated_at, 1),
                },
                "catalog": self.catalog_summary(),
                "vehicles": vehicles[:10],
                "vehicle_count": len(vehicles),
                "alerts": self.alert_history[-8:],
                "handoffs": self.handoffs[-5:],
                "fps": round(state.fps, 1),
            }


class CameraWorker:
    """Reads one camera and publishes what it sees."""

    def __init__(self, cfg: AppConfig, camera: CameraConfig, detector: Optional[Detector] = None,
                 source: Optional[CameraSource] = None) -> None:
        self.cfg = cfg
        self.camera = camera
        self.source = source or open_source(camera.source, camera.id)
        self.detector = detector or Detector(
            cfg.detector.model,
            input_size=cfg.detector.input_size,
            score_threshold=cfg.detector.score_threshold,
            nms_threshold=cfg.detector.nms_threshold,
            classes=VEHICLE_CLASS_IDS,
        )
        self.road = RoadAxis(camera.road.points, stations=camera.road.stations)
        # A recording is sampled from a file, so its frames are further apart in
        # footage time than a live camera's, and a night clip detects a vehicle
        # in only some frames. The tracker is given a little more room there so a
        # car that is seen two frames running becomes a track worth a speed.
        self.tracker = (Tracker(iou_threshold=0.2, max_age=12, min_hits=2)
                        if camera.is_recording else Tracker())
        self.speeds: Dict[int, SpeedEstimator] = {}
        self.laterals: Dict[int, SpeedEstimator] = {}
        # The mode comes from the source actually opened, not from the config's
        # wish: a still cannot measure motion, whatever the config calls it.
        self.state = CameraState(
            camera=camera,
            mode="measured" if self.source.kind in ("file", "stream", "recording") else "presence",
        )
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._last_frame_at: Optional[float] = None
        self.walker_station_m: Optional[float] = None   # set by the scorer

    def _speed_estimator(self) -> SpeedEstimator:
        """A recording is sampled from a file, so a short track is still a real
        sequence: it needs fewer samples than a live camera to make a claim."""
        if self.camera.is_recording:
            return SpeedEstimator(window_s=2.0, min_samples=3, min_spread_s=0.4)
        return SpeedEstimator()

    @property
    def measured(self) -> bool:
        return self.state.mode == "measured"

    def start(self) -> None:
        self._thread = threading.Thread(target=self._run, name=f"pathguard-{self.camera.id}", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=3.0)
        self.source.close()

    def _run(self) -> None:
        frames_done = 0
        last_wall = time.time()
        try:
            for frame in self.source.frames():
                if self._stop.is_set():
                    break
                now = time.time()
                if self._last_frame_at is not None:
                    self.state.last_refresh_s = round(now - self._last_frame_at, 1)
                self._last_frame_at = now
                self.state.last_frame_wall = now
                self.process(frame.image, frame.t)
                self.state.frames += 1        # one frame really arrived and was processed
                frames_done += 1
                if now - last_wall >= 1.0:
                    self.state.fps = frames_done / (now - last_wall)
                    frames_done = 0
                    last_wall = now
        except Exception as exc:                      # noqa: BLE001 - a dead camera must say so
            self.state.source_error = f"{type(exc).__name__}: {exc}"
            print(f"[camera] {self.camera.id} stopped: {self.state.source_error}", flush=True)
        finally:
            self.state.source_error = self.state.source_error or getattr(self.source, "last_error", "")
            self.source.close()

    def process(self, frame: np.ndarray, t: float) -> None:
        cam = self.camera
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
        seen = set()
        for tr in tracks:
            seen.add(tr.track_id)
            station, offset = self.road.project(*tr.ground)
            if self.measured:
                est = self.speeds.setdefault(tr.track_id, self._speed_estimator())
                est.add(t, station)
                speed = est.speed()
                known = speed is not None
                if not known:
                    # Too few fixes to claim a speed yet. The vehicle is still
                    # in view and is listed, with no number rather than a wrong one.
                    speed = 0.0
                lat = self.laterals.setdefault(tr.track_id, SpeedEstimator())
                lat.add(t, offset)
                offset_mps = lat.speed() or 0.0
            else:
                speed = 0.0           # a still cannot measure it, and we do not invent it
                offset_mps = 0.0
                known = False
            x1, y1 = int(max(0, tr.box[0])), int(max(0, tr.box[1]))
            x2, y2 = int(min(frame.shape[1] - 1, tr.box[2])), int(min(frame.shape[0] - 1, tr.box[3]))
            unlit = False
            if night and x2 > x1 + 4 and y2 > y1 + 4:
                unlit = float(np.percentile(grey[y1:y2, x1:x2], 95)) < self.cfg.risk.unlit_box_brightness
            self.state.vehicles[tr.track_id] = Vehicle(
                track_id=tr.track_id,
                station_m=station,
                offset_m=offset,
                speed_mps=speed,
                box=tr.box,
                seen_at=now,
                offset_mps=offset_mps,
                unlit=unlit,
                class_name=tr.class_name,
                speed_known=known,
            )
        for vid in [v for v, veh in self.state.vehicles.items() if v not in seen and now - veh.seen_at > STALE_AFTER_S]:
            del self.state.vehicles[vid]
        for vid in [v for v in self.speeds if v not in seen]:
            del self.speeds[vid]
        for vid in [v for v in self.laterals if v not in seen]:
            del self.laterals[vid]
        self.state.updated_at = now
        self.state.source_t = t

        drawn = annotate(
            frame, cam, self.road, self.walker_station_m, self.cfg.walker.crossing_m,
            list(self.state.vehicles.values()), self.state.mode,
        )
        ok, jpg = cv2.imencode(".jpg", drawn, [int(cv2.IMWRITE_JPEG_QUALITY), 82])
        if ok:
            self.state.frame_jpeg = jpg.tobytes()


class Engine:
    """Runs every camera, and scores the walker's risk from the one watching them."""

    def __init__(
        self,
        cfg: AppConfig,
        sources: Optional[Dict[str, CameraSource]] = None,
        detector: Optional[Detector] = None,
        notifier: Optional[WhatsAppChannel] = None,
    ) -> None:
        self.cfg = cfg
        self.catalog = Catalog.load(cfg.catalog) if cfg.catalog else Catalog([])
        self.notifier = notifier if notifier is not None else WhatsAppChannel(cfg.whatsapp)
        self._detector = detector
        self.state = LiveState(cfg)
        self.state.catalog = self.catalog
        self.workers: Dict[str, CameraWorker] = {}
        for cam in cfg.cameras:
            worker = CameraWorker(cfg, cam, detector=detector, source=(sources or {}).get(cam.id))
            self.workers[cam.id] = worker
            self.state.cameras[cam.id] = worker.state
            self.state.sources[cam.id] = worker.source
        self.state.active_camera_id = cfg.camera_for(cfg.walker.start_m).id
        self._stop = threading.Event()
        self._threads: List[threading.Thread] = []
        self._walker_clock: Optional[float] = None
        self._walker_camera: Optional[str] = None

    # -- lifecycle -----------------------------------------------------
    def start(self) -> None:
        for worker in self.workers.values():
            worker.start()
        scorer = threading.Thread(target=self._score_loop, name="pathguard-scorer", daemon=True)
        self._threads.append(scorer)
        scorer.start()

    def stop(self) -> None:
        self._stop.set()
        for worker in self.workers.values():
            worker.stop()
        for thread in self._threads:
            thread.join(timeout=2.0)

    # -- scoring -------------------------------------------------------
    def _score_loop(self) -> None:
        last = time.time()
        while not self._stop.is_set():
            now = time.time()
            self.score(now - last)
            last = now
            time.sleep(1.0 / SCORE_HZ)

    def _walker_dt(self, wall_dt: float) -> float:
        """How far the walker moves this tick.

        For a recorded camera the walker keeps footage time, so the scene and the
        pedestrian stay in step even when the machine processes slower than real
        time. For a live camera footage time does not exist, so wall time is the
        only honest clock.
        """
        worker = self.workers[self.state.active_camera_id]
        if worker.state.mode == "presence" or worker.source.kind != "file":
            return wall_dt
        source_t = worker.state.source_t
        if source_t is None:
            return 0.0
        if self._walker_clock is None or self._walker_camera != self.state.active_camera_id:
            self._walker_clock = source_t
            self._walker_camera = self.state.active_camera_id
            return 0.0
        delta = source_t - self._walker_clock
        if delta < 0 or delta > 5.0:
            self._walker_clock = source_t
            return 0.0
        self._walker_clock = source_t
        return delta

    def _hold_banner(self, risk: Risk, now: float, worker: "CameraWorker", vehicles: list) -> None:
        """Keep a raised level on screen long enough to read. Display only.

        A higher level interrupts the held one and restarts the clock; a lower
        level waits its turn rather than replacing what the walker is reading.
        The held banner is re-read against this instant's vehicles so it never
        quotes numbers the table beside it contradicts.
        """
        state = self.state
        min_hold = self.cfg.ui.banner_min_hold_s
        raised = risk.level != "clear"
        if raised and (
            state.display_level == "clear"
            or RANK[risk.level] >= RANK[state.display_level]
            or now >= state.display_until
        ):
            state.display_risk_held = risk
            state.display_level = risk.level
            state.display_until = now + min_hold
        elif now < state.display_until and state.display_risk_held is not None:
            if worker.measured:
                state.display_risk_held = refresh(
                    state.display_risk_held, state.walker.station_m, vehicles, self.cfg.risk
                )
        else:
            state.display_risk_held = None
            state.display_level = "clear"

    def adopt(self, entry) -> Optional[CameraState]:
        """Start scanning a catalog camera. Its frames are fetched from its source now."""
        if entry.kind not in ("still", "stream") or not entry.url:
            return None
        if entry.id in self.workers:
            return self.workers[entry.id].state
        road = RoadConfig(points=((640, 0), (640, 720)), stations=(0.0, 60.0),
                          bearing_deg=0.0, name=entry.name)
        spec = SourceSpec(kind=entry.kind, url=entry.url, poll_s=entry.poll_s or 30.0)
        cam = CameraConfig(
            id=entry.id, name=entry.name, source=spec, crop=(0, 0, 1280, 720),
            road=road, covers_m=(0.0, 60.0), lat=entry.lat, lon=entry.lon,
            note="catalog camera, uncalibrated",
            # Adopted at run time from a catalog entry, which carries no
            # calibration for our corridor: its speeds are estimates, always.
            speed_is_estimate=True,
        )
        worker = CameraWorker(self.cfg, cam, detector=self._detector)
        self.workers[cam.id] = worker
        self.state.cameras[cam.id] = worker.state
        self.state.sources[cam.id] = worker.source
        self.state.extra[cam.id] = cam
        worker.start()
        return worker.state

    def set_shared_position(
        self, lat: float, lon: float, now: Optional[float] = None,
        name: str = "", address: str = "",
    ) -> dict:
        """Place a shared pin on the corridor and point the engine at that camera.

        The pin is projected onto every camera's road axis. The camera whose
        axis the pin is nearest to wins, as long as the pin is within
        `location.max_offset_m` of that axis and inside the stretch that camera
        covers. If the winner has produced no frames, that is reported: nothing
        falls back to another camera pretending to watch the same point. A pin
        that is near no configured axis falls to the public catalog, and there
        only to a camera within `location.max_catalog_m` of it.
        """
        now = time.time() if now is None else now
        with self.state.lock:
            best = None
            for cam in self.cfg.cameras:
                if not cam.has_coordinates:
                    continue
                station, offset = latlon_to_station(
                    lat, lon, cam.covers_m[0], cam.lat, cam.lon, cam.road.bearing_deg
                )
                inside = cam.covers_m[0] <= station <= cam.covers_m[1]
                if offset > self.cfg.location.max_offset_m:
                    continue
                score = (0 if inside else 1, offset)
                if best is None or score < best[0]:
                    best = (score, cam, station, offset, inside)
            if best is None:
                found = self.catalog.nearest(lat, lon)
                limit = self.cfg.location.max_catalog_m
                if found is not None:
                    entry, distance = found
                    if distance > limit:
                        # The catalog has no edge of its own, so a pin anywhere on
                        # earth would find a camera. A pedestrian's pin only picks
                        # a camera they could plausibly be standing at.
                        return {
                            "placed": False,
                            "nearest_camera": entry.id,
                            "nearest_m": round(distance, 1),
                            "reason": f"no camera covers that point: it is more than "
                                      f"{self.cfg.location.max_offset_m:.0f} m from every road axis here, "
                                      f"and the nearest public camera, {entry.id} {entry.name}, is "
                                      f"{distance / 1000:.1f} km away, past the "
                                      f"{limit / 1000:.1f} km a pedestrian's pin may reach",
                        }
                    selection = (
                        f"nearest public camera in the catalog, {distance:.0f} m from the shared pin; "
                        f"it covers the road there, not the person, and it is uncalibrated: "
                        f"speeds are estimates, no metres on our corridor"
                    )
                    if entry.kind not in MEASURABLE_KINDS:
                        # A still cannot measure speed: one picture every poll is
                        # not a sequence, so there is no motion to track. It is
                        # never the watching camera, and the answer says why.
                        cannot = (f"{entry.id} {entry.name} cannot measure speed: it publishes a "
                                  f"single still every {entry.poll_s:.0f} s, so there are no "
                                  f"consecutive frames to track")
                        alt = self.catalog.nearest(lat, lon, kinds=MEASURABLE_KINDS)
                        if alt is None or alt[1] > limit:
                            name_alt = (f"the nearest camera that can measure speed is "
                                        f"{alt[0].id} {alt[0].name}, {alt[1] / 1000:.1f} km away, "
                                        f"too far to use" if alt is not None else
                                        f"no camera in the catalog can measure speed")
                            return {"placed": False, "nearest_camera": entry.id,
                                    "reason": f"{cannot}, and {name_alt}"}
                        entry, distance = alt
                        selection = (
                            f"{cannot}; using the nearest camera that can measure, "
                            f"{distance:.0f} m from the shared pin; "
                            f"it covers the road there, not the person, and it is uncalibrated: "
                            f"speeds are estimates, no metres on our corridor"
                        )
                    state = self.adopt(entry)
                    if state is None:
                        return {"placed": False,
                                "reason": f"the nearest catalog camera, {entry.id} {entry.name}, "
                                          f"is not a source this build can scan"}
                    self.state.active_camera_id = entry.id
                    self.state.selection = selection
                    self.state.shared = {"lat": lat, "lon": lon,
                                         "station_m": self.state.walker.station_m,
                                         "offset_m": 0.0, "t": now, "camera": entry.id,
                                         "name": name, "address": address}
                    return {
                        "placed": True, "camera": entry.id, "camera_name": entry.name,
                        "catalog": True, "in_view": False, "uncalibrated": True,
                        "station_m": round(self.state.walker.station_m, 1),
                        "distance_to_crossing_m": round(self.state.walker.distance_to_crossing_m, 1),
                        "offset_m": 0.0,
                        "reason": self.state.selection,
                    }
                return {
                    "placed": False,
                    "reason": f"no camera covers that point: it is more than "
                              f"{self.cfg.location.max_offset_m:.0f} m from every road axis here",
                }
            _, cam, station, offset, inside = best
            worker = self.workers.get(cam.id)
            if worker is None or worker.state.frames == 0:
                return {
                    "placed": False,
                    "camera": cam.id,
                    "reason": f"the nearest camera, {cam.id} {cam.name}, has no usable source: "
                              f"it has produced no frames",
                }
            if not inside:
                return {
                    "placed": False,
                    "camera": cam.id,
                    "station_m": round(station, 1),
                    "not_in_view": True,
                    "reason": f"{cam.id} covers the road from {cam.covers_m[0]:.0f} m to "
                              f"{cam.covers_m[1]:.0f} m and does not see the point at {station:.0f} m, "
                              f"so there is no risk reading for it",
                }
            previous = self.state.active_camera_id
            if cam.id != previous:
                # The camera we are leaving may be one adopted from the catalog,
                # which lives in state.extra and not in the config: looking it up
                # in the config alone raised and took the webhook down with it.
                old = self.state.camera_config(previous)
                overlap = min(old.covers_m[1], cam.covers_m[1]) > max(old.covers_m[0], cam.covers_m[0])
                self.state.handoffs.append({
                    "t": round(now, 1),
                    "from": previous,
                    "to": cam.id,
                    "station_m": round(station, 1),
                    "kind": "handover" if overlap else "switch",
                })
                del self.state.handoffs[:-HANDOFF_HISTORY]
                self.state.active_camera_id = cam.id
            self.state.shared = {
                "lat": lat, "lon": lon, "station_m": station, "offset_m": offset,
                "t": now, "camera": cam.id, "name": name, "address": address,
            }
            self.state.selection = (
                f"nearest to the shared pin, {offset:.0f} m from its road axis, "
                f"covers {cam.covers_m[0]:.0f}-{cam.covers_m[1]:.0f} m"
            )
            self.state.walker.station_m = station
            self.state.walker.state = "crossing" if abs(self.cfg.walker.crossing_m - station) < 12 else "walking"
            return {
                "placed": True,
                "camera": cam.id,
                "station_m": round(station, 1),
                "offset_m": round(offset, 1),
                "distance_to_crossing_m": round(abs(self.cfg.walker.crossing_m - station), 1),
                "reason": self.state.selection,
            }

    def score(self, dt: float, now: Optional[float] = None) -> None:
        """Advance the walker, pick the camera watching them, score the risk."""
        now = time.time() if now is None else now
        with self.state.lock:
            source, station = self.state.position(now)
            on_catalog = self.state.active_camera_id in self.state.extra
            if source == "shared" and not on_catalog:
                self.state.walker.station_m = station
                self.state.walker.state = (
                    "crossing" if abs(self.cfg.walker.crossing_m - station) < 12 else "walking"
                )
            elif source == "simulated":
                self.state.walker.step(self._walker_dt(dt))
            # A catalog camera was chosen by the pin. The config's walker-to-camera
            # match would undo that on the next tick, so it only runs for the
            # calibrated corridor.
            cam = (self.state.camera_config(self.state.active_camera_id) if on_catalog
                   else self.cfg.camera_for(self.state.walker.station_m))
            if cam.id != self.state.active_camera_id:
                self.state.handoffs.append(
                    {
                        "t": round(now, 1),
                        "from": self.state.active_camera_id,
                        "to": cam.id,
                        "station_m": round(self.state.walker.station_m, 1),
                    }
                )
                del self.state.handoffs[:-HANDOFF_HISTORY]
                self.state.active_camera_id = cam.id
            for w in self.workers.values():
                w.walker_station_m = self.state.walker.station_m
            worker = self.workers[self.state.active_camera_id]
            vehicles = list(worker.state.vehicles.values())
            previous = self.state.risk.level
            raised = None
            if worker.measured:
                risk = assess(self.state.walker.station_m, vehicles, self.cfg.risk, night=False)
            else:
                risk = assess_presence(self.state.walker.station_m, vehicles, self.cfg.risk)
            if cam.speed_is_estimate and risk.speed_kmh is not None:
                # An estimate is never printed as a measurement.
                risk = replace(
                    risk,
                    message=risk.message.replace(" at ", " at about ", 1)
                                    .replace(" km/h", " km/h (estimated)", 1),
                    speed_is_estimate=True,
                )
            self.state.risk = risk
            self._hold_banner(risk, now, worker, vehicles)
            if cam.speed_is_estimate:
                # The banner holds the sentence it raised, so the estimate wording
                # has to be applied there too, not only to the live risk.
                held = self.state.display_risk_held
                if held is not None and held.speed_kmh is not None and not held.speed_is_estimate:
                    self.state.display_risk_held = replace(
                        held,
                        message=held.message.replace(" at ", " at about ", 1)
                                         .replace(" km/h", " km/h (estimated)", 1),
                        speed_is_estimate=True,
                    )
            if is_escalation(previous, risk.level):
                raised = {
                        "t": round(now, 1),
                        "level": risk.level,
                        "camera": cam.id,
                        "mode": worker.state.mode,
                        "ttc_s": risk.ttc_s,
                        "gap_m": None if risk.gap_m is None else round(risk.gap_m, 1),
                        "vehicle": risk.vehicle_id,
                        "speed_kmh": None if (risk.speed_kmh is None or not worker.measured) else round(risk.speed_kmh),
                        "reason": risk.reason,
                                "signals": [s.name for s in risk.signals],
                        "limit_kmh": risk.limit_kmh,
                        "message": risk.message,
                }
                self.state.alert_history.append(raised)
                del self.state.alert_history[:-ALERT_HISTORY]
            self.state.frame_risk = risk
            self.state.updated_at = now
        # Outside the lock on purpose: a network call must never hold the state
        # that the pages read, and the alert is already logged by this point.
        if raised is not None:
            self.notifier.on_alert(raised)
        else:
            self.notifier.flush()

    # -- what the pages and the tests read ------------------------------
    def snapshot(self, now: Optional[float] = None) -> dict:
        return self.state.snapshot(now)
