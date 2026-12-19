"""The runner: two cameras, one road, one alert path."""
from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from .core import (
    HandoffBus, RoadAxis, RogueRules, SpeedEstimator, Tracker, Track,
    appearance_signature,
)
from .detector import Detection, Detector


# --------------------------------------------------------------------------
@dataclass
class CameraConfig:
    id: str
    name: str
    source: str
    crop: Tuple[int, int, int, int]
    role: str = "upstream"          # "upstream" | "downstream"
    detect_roi: Optional[Tuple[int, int, int, int]] = None
    pedestrian_zone: Optional[Tuple[int, int, int, int]] = None
    publish_station: Optional[float] = None
    publish_station_max: Optional[float] = None
    match_station_min: Optional[float] = None
    alert_station: Optional[float] = None


@dataclass
class Event:
    t: float
    kind: str
    text: str


@dataclass
class FrameState:
    t: float
    frame: np.ndarray
    cameras: Dict[str, dict] = field(default_factory=dict)
    events: List[Event] = field(default_factory=list)
    alert: Optional[dict] = None
    threats: List[dict] = field(default_factory=list)
    handoffs: List[dict] = field(default_factory=list)
    pedestrians: int = 0


class Runner:
    def __init__(self, config: dict, model_path: Optional[str] = None) -> None:
        self.config = config
        det_cfg = config.get("detector", {})
        self.detector = Detector(
            model_path or det_cfg.get("model", "models/yolox.onnx"),
            input_size=int(det_cfg.get("input_size", 640)),
            score_threshold=float(det_cfg.get("score_threshold", 0.35)),
            nms_threshold=float(det_cfg.get("nms_threshold", 0.45)),
        )
        road_cfg = config["road"]
        self.road = RoadAxis(road_cfg["points"], float(road_cfg.get("total_metres", 0)), road_cfg.get("stations"))
        self.expected_direction = int(road_cfg.get("expected_direction", 1))
        lim = config.get("limits", {})
        self.rules = RogueRules(
            speed_limit_kmh=float(lim.get("speed_kmh", 50)),
            speed_tolerance_kmh=float(lim.get("tolerance_kmh", 8)),
            wrong_way_seconds=float(lim.get("wrong_way_seconds", 0.8)),
        )
        self.bus = HandoffBus(
            max_age_s=float(config.get("handoff", {}).get("max_age_s", 8)),
            min_appearance=float(config.get("handoff", {}).get("min_appearance", 0.35)),
            max_station_error_m=float(config.get("handoff", {}).get("max_station_error_m", 40)),
        )
        self.cameras = [CameraConfig(**c) for c in config["cameras"]]
        self.alert_cfg = config.get("alert", {})
        self.trackers = {c.id: Tracker() for c in self.cameras}
        self.speed_est = {c.id: {} for c in self.cameras}
        self.events: List[Event] = []
        self.threat_log: List[dict] = []
        self.alerts: Dict[str, dict] = {}
        self.late: List[dict] = []
        self.alert: Optional[dict] = None
        self._published: Dict[int, str] = {}
        self.pedestrian_counts: Dict[str, int] = {}
        self._caps: Dict[str, cv2.VideoCapture] = {}
        self.fps = float(config.get("fps", 30))
        self.stride = int(config.get("stride", 3))

    # -- io ------------------------------------------------------------
    def _cap(self, path: str) -> cv2.VideoCapture:
        if path not in self._caps:
            cap = cv2.VideoCapture(path)
            if not cap.isOpened():
                raise RuntimeError(f"cannot open source: {path}")
            self._caps[path] = cap
        return self._caps[path]

    def close(self) -> None:
        for cap in self._caps.values():
            cap.release()
        self._caps.clear()

    # -- helpers -------------------------------------------------------
    def _event(self, t: float, kind: str, text: str) -> None:
        ev = Event(t=t, kind=kind, text=text)
        self.events.append(ev)
        if len(self.events) > 200:
            self.events = self.events[-200:]

    def _crop(self, frame: np.ndarray, crop: Sequence[int]) -> np.ndarray:
        x, y, w, h = [int(v) for v in crop]
        return frame[y : y + h, x : x + w]

    def _detect_for(self, frame: np.ndarray, roi: Sequence[int]) -> List[Detection]:
        x, y, w, h = [int(v) for v in roi]
        sub = frame[y : y + h, x : x + w]
        dets = self.detector.detect(sub)
        for d in dets:
            d.x1 += x; d.x2 += x; d.y1 += y; d.y2 += y
        return dets

    # -- one frame -----------------------------------------------------
    def step(self, t: float, frame: np.ndarray) -> FrameState:
        state = FrameState(t=t, frame=frame)

        # group cameras by source so a shared feed is decoded and detected once
        by_source: Dict[str, List[CameraConfig]] = {}
        for cam in self.cameras:
            by_source.setdefault(cam.source, []).append(cam)

        for source, cams in by_source.items():
            roi = self._union_roi(cams)
            dets = self._detect_for(frame, roi)
            people = [d for d in dets if d.class_name == "person"]
            vehicles = [d for d in dets if d.class_name != "person"]

            for cam in cams:
                cx, cy, cw, ch = cam.crop
                inside = [
                    d for d in vehicles
                    if cx <= d.ground_point[0] < cx + cw and cy <= d.ground_point[1] < cy + ch
                ]
                tracks = self.trackers[cam.id].update(inside, t, cam.id)
                for tr in tracks:
                    station, offset = self.road.project(*tr.ground)
                    tr.station, tr.offset = station, offset
                    est = self.speed_est[cam.id].setdefault(tr.track_id, SpeedEstimator())
                    est.add(t, station)
                    tr.speed_mps = est.speed()
                    if tr.signature is None and tr.hits >= 3:
                        tr.signature = appearance_signature(frame, tr.box)
                    self.rules.apply(tr, t, self.expected_direction)

                # pedestrians in this camera's zone
                ped_count = 0
                if cam.pedestrian_zone:
                    px, py, pw, ph = cam.pedestrian_zone
                    ped_count = sum(
                        1 for p in people
                        if px <= p.ground_point[0] < px + pw and py <= p.ground_point[1] < py + ph
                    )
                self.pedestrian_counts[cam.id] = ped_count

                if cam.role == "upstream":
                    self._publish(cam, tracks, t)
                else:
                    self._match(cam, tracks, t)

                state.cameras[cam.id] = {
                    "config": cam,
                    "tracks": tracks,
                    "pedestrians": ped_count,
                }

        state.pedestrians = sum(self.pedestrian_counts.values())
        self._update_alert(state, t)
        self.bus.prune(t)
        state.events = self.events[-8:]
        state.threats = self.threat_log[-6:]
        state.handoffs = [
            {"threat_id": m.threat_id, "track": m.downstream_track, "t": m.t,
             "latency": m.latency_s, "appearance": m.appearance, "score": m.score}
            for m in self.bus.matches[-6:]
        ]
        state.alert = self.alert
        return state

    def _union_roi(self, cams: Sequence[CameraConfig]) -> Tuple[int, int, int, int]:
        rois = [c.detect_roi or c.crop for c in cams]
        x1 = min(r[0] for r in rois); y1 = min(r[1] for r in rois)
        x2 = max(r[0] + r[2] for r in rois); y2 = max(r[1] + r[3] for r in rois)
        return (x1, y1, x2 - x1, y2 - y1)

    def _publish(self, cam: CameraConfig, tracks: Sequence[Track], t: float) -> None:
        for tr in tracks:
            if not tr.rogue:
                continue
            if tr.track_id in self._published:
                self.bus.refresh(self._published[tr.track_id], tr, t)
                continue
            if cam.publish_station is not None and tr.station < cam.publish_station:
                continue
            if cam.publish_station_max is not None and tr.station > cam.publish_station_max:
                continue
            th = self.bus.publish(cam.id, tr, t)
            self._published[tr.track_id] = th.threat_id
            eta = None
            if cam.alert_station is not None and tr.speed_mps:
                eta = (float(crossing) - tr.station) / tr.speed_mps
            self.threat_log.append({
                "t": t, "threat_id": th.threat_id, "track": tr.track_id,
                "camera": cam.id, "reason": tr.rogue_reason,
                "speed": tr.speed_kmh, "station": tr.station, "eta": eta,
            })
            self._event(t, "THREAT",
                        f"{cam.id} track {tr.track_id}: {tr.rogue_reason} at {tr.station:.0f} m")
            self._predict_alert(cam, tr, t, th.threat_id)

    def _predict_alert(self, cam: CameraConfig, tr: Track, t: float, threat_id: str) -> None:
        """Fire the crossing alert from the upstream camera, on prediction."""
        crossing = cam.alert_station if cam.alert_station is not None else self.alert_cfg.get("station")
        if crossing is None or not tr.speed_mps or tr.speed_mps < 3.0:
            return
        existing = self.alerts.get(threat_id)
        if existing and existing.get("active"):
            return
        if sum(1 for a in self.alerts.values() if a.get("active")) >= int(self.alert_cfg.get("max_concurrent", 2)):
            return
        eta = (float(crossing) - tr.station) / tr.speed_mps
        max_lead = float(self.alert_cfg.get("max_lead_s", 12.0))
        max_offset = float(self.alert_cfg.get("max_offset_m", 7.0))
        if not (0.5 <= eta <= max_lead):
            return
        if abs(tr.offset) > max_offset:
            return
        self._start_alert(t, cam, tr, threat_id, source="upstream prediction", eta=eta)
        self._event(t, "PREDICT",
                    f"alert raised from {cam.id} on prediction, ETA {eta:.1f}s "
                    f"({tr.speed_kmh:.0f} km/h, {float(crossing) - tr.station:.0f} m to the crossing)")

    def _match(self, cam: CameraConfig, tracks: Sequence[Track], t: float) -> None:
        for tr in tracks:
            if cam.match_station_min is not None and tr.station < cam.match_station_min:
                continue
            m = self.bus.try_match(cam.id, tr, t)
            if m is None:
                continue
            self._event(
                t, "HANDOFF",
                f"{m.threat_id} position-matched at {cam.id} track {tr.track_id} "
                f"({m.latency_s:.1f}s after upstream, appearance {m.appearance:.2f} - not identity)",
            )
            existing = self.alerts.get(m.threat_id)
            if existing and existing.get("active"):
                existing["confirmed"] = True
                existing["confirm_t"] = t
                existing["track"] = tr.track_id
                existing["source"] = "upstream prediction, confirmed by handoff"
                self._event(t, "CONFIRM", f"{m.threat_id} confirmed at {cam.id} track {tr.track_id}")
            elif self.alert_cfg.get("alert_on_handoff_only", False):
                self._start_alert(t, cam, tr, m.threat_id, source="handoff", confirmed=True)
            else:
                eta = None
                if cam.alert_station is not None and tr.speed_mps and tr.speed_mps > 0.5:
                    eta = max(0.0, (cam.alert_station - tr.station) / tr.speed_mps)
                self.late.append({"t": t, "threat_id": m.threat_id, "eta": eta})
                self._event(t, "LATE",
                            f"{m.threat_id} only reached {cam.id} with "
                            f"{(eta or 0):.1f}s to spare - too late to warn anyone")

    def _start_alert(self, t: float, cam: CameraConfig, tr: Track, threat_id: str,
                     source: str, eta: Optional[float] = None, confirmed: bool = False) -> None:
        if eta is None and cam.alert_station is not None and tr.speed_mps and tr.speed_mps > 0.5:
            eta = max(0.0, (cam.alert_station - tr.station) / tr.speed_mps)
        self.alerts[threat_id] = {
            "active": True, "start": t, "end": t + float(self.alert_cfg.get("hold_s", 6.0)),
            "camera": cam.id, "track": tr.track_id, "threat_id": threat_id,
            "speed_kmh": tr.speed_kmh, "eta": eta, "source": source,
            "confirmed": confirmed, "eta_at_fire": eta, "lead_s": None,
            "pedestrians": self.pedestrian_counts.get(cam.id, 0),
            "text": "VEHICLE APPROACHING CROSSING",
        }
        self._event(t, "ALERT",
                    f"pedestrian alert at {cam.id}: {tr.rogue_reason}"
                    + (f", ETA {eta:.1f}s" if eta is not None else ""))

    def _update_alert(self, state: FrameState, t: float) -> None:
        for tid, al in list(self.alerts.items()):
            if not al.get("active"):
                continue
            if al.get("lead_s") is None:
                for cid, info in state.cameras.items():
                    cam = info.get("config")
                    if cam is None or cam.alert_station is None:
                        continue
                    for tr in info.get("tracks", []):
                        band = float(self.alert_cfg.get("lead_band_m", 6.0))
                        if tr.matched_threat == tid and tr.station >= cam.alert_station - band:
                            lead = t - al["start"]
                            al["lead_s"] = lead
                            self._event(t, "CROSSING",
                                        f"{tid} reached the crossing {lead:.1f}s after the alert")
                            break
            if t > al["end"]:
                al["active"] = False
        active = [a for a in self.alerts.values() if a.get("active")]
        active.sort(key=lambda a: (a.get("eta") if a.get("eta") is not None else 99))
        self.alert = active[0] if active else None
        if self.alert:
            self.alert["pedestrians"] = self.pedestrian_counts.get(self.alert["camera"], 0)


# --------------------------------------------------------------------------
def load_config(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as fh:
        cfg = json.load(fh)
    base = os.path.dirname(os.path.abspath(path))
    root = os.path.dirname(base)
    for cam in cfg.get("cameras", []):
        cam["crop"] = tuple(cam["crop"])
        if cam.get("detect_roi"):
            cam["detect_roi"] = tuple(cam["detect_roi"])
        if cam.get("pedestrian_zone"):
            cam["pedestrian_zone"] = tuple(cam["pedestrian_zone"])
        src = cam["source"]
        if not os.path.isabs(src):
            cam["source"] = os.path.normpath(os.path.join(root, src))
    if "model" in cfg.get("detector", {}) and not os.path.isabs(cfg["detector"]["model"]):
        cfg["detector"]["model"] = os.path.normpath(os.path.join(root, cfg["detector"]["model"]))
    return cfg
