"""Dark-theme console rendering: two camera panels, the blind gap, the alert."""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from .core import RoadAxis, Track
from .pipeline import CameraConfig, FrameState

BG = (23, 17, 13)          # BGR of #0d1117
PANEL = (32, 26, 20)
TEXT = (235, 235, 235)
DIM = (150, 150, 150)
ACCENT = (196, 138, 59)    # blue-ish in BGR -> #3b8ac4
RED = (54, 54, 214)
GREEN = (110, 200, 110)
AMBER = (60, 190, 240)
YELLOW = (60, 220, 240)

W, H = 1280, 720


class Renderer:
    def __init__(self, config: dict, road: RoadAxis) -> None:
        self.config = config
        self.road = road
        self.cams: List[CameraConfig] = [CameraConfig(**c) for c in config["cameras"]]
        self.alert_cfg = config.get("alert", {})
        self._station_range = {c.id: self._cam_station_range(c) for c in self.cams}

    def _cam_station_range(self, cam: CameraConfig) -> Tuple[float, float]:
        x, y, w, h = cam.crop
        pts = [(x, y), (x + w, y), (x, y + h), (x + w, y + h)]
        stations = [self.road.project(px, py)[0] for px, py in pts]
        return min(stations), max(stations)

    # -- helpers -------------------------------------------------------
    @staticmethod
    def _text(img, s, xy, scale=0.5, color=TEXT, thick=1, font=cv2.FONT_HERSHEY_DUPLEX):
        cv2.putText(img, s, xy, font, scale, color, thick, cv2.LINE_AA)

    def _panel(self, canvas, cam: CameraConfig, info: dict, t: float) -> None:
        pass

    # -- main ----------------------------------------------------------
    def draw(self, state: FrameState) -> np.ndarray:
        canvas = np.full((H, W, 3), BG, dtype=np.uint8)
        t = state.t
        mm, ss = divmod(int(t), 60)
        hh, mm = divmod(mm, 60)

        # header
        self._text(canvas, "ROADSAFE", (24, 34), 0.95, (255, 255, 255), 2)
        self._text(canvas, "multi-camera pedestrian alert", (236, 33), 0.5, DIM, 1)
        self._text(canvas, "simulated 2-camera network on real city traffic footage", (236, 50), 0.4, (120, 120, 120), 1)
        clock = f"{hh:02d}:{mm:02d}:{ss:02d}"
        self._text(canvas, clock, (W - 130, 34), 0.7, TEXT, 1)
        n_cam = len(self.cams)
        road_total = self.road.total_metres
        self._text(canvas, f"{n_cam} cameras  |  {road_total:.0f} m corridor",
                   (W - 330, 56), 0.42, DIM, 1)

        # camera panels
        panel_w, panel_h = 612, 344
        positions = [(16, 58), (652, 58)]
        for cam, (px, py) in zip(self.cams, positions):
            info = state.cameras.get(cam.id, {})
            view = self._render_view(cam, info, t)
            view = cv2.resize(view, (panel_w, panel_h))
            canvas[py:py + panel_h, px:px + panel_w] = view
            # frame + label
            cv2.rectangle(canvas, (px - 1, py - 1), (px + panel_w, py + panel_h), (60, 60, 60), 1)
            label = cam.name
            cv2.rectangle(canvas, (px, py), (px + panel_w, py + 26), (18, 14, 10), -1)
            self._text(canvas, label, (px + 10, py + 18), 0.5, TEXT, 1)
            role = "UPSTREAM" if cam.role == "upstream" else "DOWNSTREAM"
            col = ACCENT if cam.role == "upstream" else GREEN
            self._text(canvas, role, (px + panel_w - 215, py + 18), 0.45, col, 1)
            tracks = info.get("tracks", [])
            self._text(canvas, f"{len(tracks)} tracked", (px + panel_w - 92, py + 18), 0.42, DIM, 1)
            if cam.role == "downstream":
                self._text(canvas, f"pedestrians in zone: {info.get('pedestrians', 0)}",
                           (px + 10, py + panel_h + 16), 0.42,
                           AMBER if info.get('pedestrians') else DIM, 1)

        self._draw_blind_gap(canvas, 628, 58, 24, 344)
        self._draw_minimap(canvas, state)
        self._draw_alert(canvas, state, t)
        self._draw_log(canvas, state)
        return canvas

    # -- pieces --------------------------------------------------------
    def _render_view(self, cam: CameraConfig, info: dict, t: float) -> np.ndarray:
        frame = info.get("frame")
        if frame is None:
            view = np.full((360, 640, 3), 18, np.uint8)
            return view
        view = frame.copy()
        x, y, w, h = cam.crop

        # pedestrian zone shading
        if cam.pedestrian_zone:
            px, py, pw, ph = cam.pedestrian_zone
            overlay = view.copy()
            cv2.rectangle(overlay, (px, py), (px + pw, py + ph), (0, 90, 140), -1)
            view = cv2.addWeighted(overlay, 0.25, view, 0.75, 0)
            cv2.rectangle(view, (px, py), (px + pw, py + ph), (0, 160, 220), 1)
            cv2.putText(view, "PEDESTRIAN ZONE", (px + 6, py + 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 180, 240), 1, cv2.LINE_AA)

        # station lines
        for station, colour, label in self._lines_for(cam):
            a = self.road.point_at(station - 1.0)
            b = self.road.point_at(station + 1.0)
            cv2.line(view, (int(a[0]), int(a[1])), (int(b[0]), int(b[1])), colour, 2)
            cv2.putText(view, label, (int(b[0]) + 6, int(b[1]) - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.45, colour, 1, cv2.LINE_AA)

        for tr in info.get("tracks", []):
            x1, y1, x2, y2 = [int(v) for v in tr.box]
            if tr.rogue:
                colour = RED
                thick = 2
            elif tr.matched_threat:
                colour = AMBER
                thick = 2
            else:
                colour = (140, 200, 120)
                thick = 1
            cv2.rectangle(view, (x1, y1), (x2, y2), colour, thick)
            label = f"#{tr.track_id}"
            if tr.speed_kmh is not None:
                label += f" {tr.speed_kmh:.0f}km/h"
            if tr.matched_threat:
                label += f" {tr.matched_threat}"
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.42, 1)
            cv2.rectangle(view, (x1, y1 - th - 6), (x1 + tw + 6, y1), colour, -1)
            cv2.putText(view, label, (x1 + 3, y1 - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (10, 10, 10), 1, cv2.LINE_AA)

        return view[y : y + h, x : x + w]

    def _lines_for(self, cam: CameraConfig) -> List[Tuple[float, Tuple[int, int, int], str]]:
        out = []
        if cam.publish_station is not None:
            out.append((cam.publish_station, (196, 138, 59), "THREAT LINE"))
        if cam.alert_station is not None:
            out.append((cam.alert_station, (60, 60, 220), "CROSSING"))
        return out

    def _draw_blind_gap(self, canvas, x, y, w, h) -> None:
        a = self._station_range.get(self.cams[0].id) if self.cams else None
        gap_txt = "BLIND GAP"
        cv2.rectangle(canvas, (x, y), (x + w, y + h), (10, 10, 10), -1)
        # vertical dashed bar
        for yy in range(y + 6, y + h - 6, 14):
            cv2.line(canvas, (x + w // 2, yy), (x + w // 2, yy + 7), (90, 90, 90), 2)
        label = "BLIND GAP"
        for i, ch in enumerate(label):
            cv2.putText(canvas, ch, (x + 7, y + 90 + i * 15), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (120, 120, 120), 1, cv2.LINE_AA)

    def _draw_minimap(self, canvas, state: FrameState) -> None:
        x0, x1 = 40, 1240
        y = 428
        total = self.road.total_metres
        cv2.rectangle(canvas, (x0, y), (x1, y + 26), (30, 30, 30), -1)

        def mx(m):
            return int(x0 + (x1 - x0) * min(max(m / total, 0.0), 1.0))

        ranges = [self._station_range[c.id] for c in self.cams]
        a_lo, a_hi = ranges[0]
        b_lo, b_hi = ranges[1]
        cv2.rectangle(canvas, (mx(a_lo), y), (mx(a_hi), y + 26), (60, 40, 25), -1)
        cv2.rectangle(canvas, (mx(b_lo), y), (mx(b_hi), y + 26), (25, 55, 35), -1)
        # gap
        g0, g1 = min(a_hi, b_hi), max(a_lo, b_lo)
        gap_start, gap_end = a_hi, b_lo if b_lo > a_hi else b_hi
        cv2.rectangle(canvas, (mx(gap_start), y), (mx(gap_end), y + 26), (18, 18, 18), -1)
        for xx in range(mx(gap_start), mx(gap_end), 8):
            cv2.line(canvas, (xx, y), (xx + 4, y + 26), (70, 70, 70), 1)
        gap_m = abs(gap_end - gap_start)
        self._text(canvas, f"BLIND {gap_m:.0f} m", (mx(gap_start) + 4, y - 6), 0.4, (150, 150, 150), 1)

        if self.alert_cfg.get("station") is not None:
            ax = mx(float(self.alert_cfg["station"]))
            cv2.line(canvas, (ax, y - 4), (ax, y + 30), (60, 60, 220), 2)
            self._text(canvas, "crossing", (ax - 22, y + 44), 0.4, (60, 60, 220), 1)

        for cam_id, info in state.cameras.items():
            for tr in info.get("tracks", []):
                px = mx(tr.station)
                col = RED if tr.rogue else (150, 200, 140)
                cv2.circle(canvas, (px, y + 13), 4 if not tr.rogue else 6, col, -1)
                if tr.matched_threat:
                    cv2.circle(canvas, (px, y + 13), 9, AMBER, 1)
        self._text(canvas, "0 m", (x0 - 4, y + 42), 0.36, (110, 110, 110), 1)
        self._text(canvas, f"{total:.0f} m", (x1 - 34, y + 42), 0.36, (110, 110, 110), 1)

    def _draw_alert(self, canvas, state: FrameState, t: float) -> None:
        y0, y1 = 482, 560
        alert = state.alert
        if alert and alert.get("active"):
            flash = int(t * 4) % 2 == 0
            bg = (40, 40, 200) if flash else (70, 30, 150)
            cv2.rectangle(canvas, (16, y0), (W - 16, y1), bg, -1)
            state_txt = "CONFIRMED" if alert.get("confirmed") else "PREDICTED"
            self._text(canvas, "PEDESTRIAN ALERT", (40, y0 + 34), 0.95, (255, 255, 255), 2)
            self._text(canvas, state_txt, (330, y0 + 34), 0.6, (255, 255, 255), 1)
            parts = []
            if alert.get("speed_kmh"):
                parts.append(f"{alert['speed_kmh']:.0f} km/h")
            if alert.get("eta") is not None:
                parts.append(f"ETA {alert['eta']:.1f} s")
            parts.append(f"{alert.get('pedestrians', 0)} pedestrian(s) in zone")
            parts.append(f"{alert.get('camera')} track {alert.get('track')}")
            if alert.get("lead_s") is not None:
                parts.append(f"crossed {alert['lead_s']:.1f}s after alert")
            self._text(canvas, "   ".join(parts), (40, y0 + 62), 0.55, (255, 255, 255), 1)
            self._text(canvas, f"threat {alert.get('threat_id')} - {alert.get('source','')}", (700, y0 + 62), 0.45, (255, 220, 220), 1)
        else:
            cv2.rectangle(canvas, (16, y0), (W - 16, y1), (28, 28, 28), -1)
            self._text(canvas, "SYSTEM ARMED", (40, y0 + 34), 0.8, (120, 200, 120), 2)
            self._text(canvas, "watching for wrong-way and speeding vehicles; alert fires ahead of the crossing",
                       (40, y0 + 62), 0.48, DIM, 1)

    def _draw_log(self, canvas, state: FrameState) -> None:
        cv2.rectangle(canvas, (16, 572), (W - 16, 708), (24, 22, 20), -1)
        self._text(canvas, "EVENT LOG", (32, 594), 0.5, (170, 170, 170), 1)
        y = 616
        for ev in state.events[-6:]:
            mm, ss = divmod(int(ev.t), 60)
            colour = {"THREAT": (60, 190, 240), "HANDOFF": (110, 200, 110), "ALERT": (54, 54, 214)}.get(ev.kind, DIM)
            self._text(canvas, f"{mm:02d}:{ss:02d}", (32, y), 0.45, (120, 120, 120), 1)
            self._text(canvas, ev.kind, (96, y), 0.45, colour, 1)
            self._text(canvas, ev.text[:118], (176, y), 0.45, (200, 200, 200), 1)
            y += 15
