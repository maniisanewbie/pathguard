"""The whole loop, without a model and without footage.

A fake camera and a fake detector drive the real engine: detection offsets,
tracking, projection, speed, risk and the alert log all run as they do live.
"""
import json
import os
import tempfile
import time
import unittest

import numpy as np

from pathguard.config import load_config
from pathguard.detection import Detection
from pathguard.engine import Engine
from pathguard.sources import CameraSource, Frame


class FakeSource(CameraSource):
    kind = "file"

    def __init__(self):
        self.closed = False

    @property
    def label(self):
        return "fake"

    def frames(self):
        return iter(())

    def close(self):
        self.closed = True


class FakeDetector:
    """One car driving towards the walker at a known speed."""

    def __init__(self, speed_mps=10.0, start_station=20.0):
        self.speed_mps = speed_mps
        self.start_station = start_station
        self.t0 = None

    def detect(self, image):
        # The test road is the segment x=100, y 0..200 mapped to 0..100 m,
        # so station s sits at y = 2 * s.
        if self.t0 is None:
            self.t0 = 0.0
        station = self.start_station + self.speed_mps * self.t
        y = 2.0 * station
        return [Detection(90.0, y - 20.0, 110.0, y, 0.9, 2, "car")]


CONFIG = {
    "camera": {
        "id": "CAM-T",
        "name": "test camera",
        "lat": 47.5,
        "lon": -122.1,
        "source": {"kind": "file", "path": "unused.mp4"},
        "crop": [0, 0, 200, 200],
    },
    "detector": {"model": "unused.onnx", "score_threshold": 0.3},
    "road": {"points": [[100, 0], [100, 200]], "stations": [0, 100], "bearing_deg": 200.0},
    "walker": {"start_m": 90.0, "speed_mps": 1.0, "crossing_m": 100.0,
               "route_start_m": 0.0, "route_end_m": 120.0},
    "risk": {"danger_s": 3.0, "warn_s": 5.5, "watch_s": 9.0, "max_gap_m": 140.0,
             "max_offset_m": 60.0, "min_speed_kmh": 7.0, "min_gap_m": 2.0},
}


class EngineTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        os.makedirs(os.path.join(self.tmp, "configs"))
        self.path = os.path.join(self.tmp, "configs", "test.json")
        with open(self.path, "w", encoding="utf-8") as fh:
            json.dump(CONFIG, fh)
        cfg = load_config(self.path)
        self.detector = FakeDetector()
        self.engine = Engine(cfg, source=FakeSource(), detector=self.detector)

    def run_loop(self, seconds=9.0, dt=0.1):
        frame = np.zeros((200, 200, 3), dtype=np.uint8)
        levels = []
        t = 0.0
        while t < seconds:
            self.detector.t = t
            with self.engine.state.lock:
                self.engine.state.walker.step(dt)
            self.engine._process(frame, t)
            levels.append(self.engine.state.risk.level)
            t += dt
        return levels

    def test_a_car_closing_in_raises_the_alarm(self):
        levels = self.run_loop()
        self.assertIn("danger", levels)
        self.assertEqual(levels.index("danger") > levels.index("clear"), True)

    def test_the_measured_speed_matches_the_truth(self):
        self.run_loop(seconds=3.0)
        vehicles = list(self.engine.state.vehicles.values())
        self.assertTrue(vehicles)
        self.assertAlmostEqual(vehicles[0].speed_mps, 10.0, delta=1.5)

    def test_only_escalations_are_logged(self):
        self.run_loop()
        alerts = self.engine.state.alert_history
        self.assertTrue(alerts)
        self.assertTrue(all(a["level"] != "clear" for a in alerts))
        self.assertEqual([a["level"] for a in alerts], sorted(
            [a["level"] for a in alerts], key=["watch", "warn", "danger"].index))
        for a in alerts:
            self.assertIsNotNone(a["ttc_s"])
            self.assertIsNotNone(a["vehicle"])

    def test_the_snapshot_carries_what_the_pages_need(self):
        self.run_loop(seconds=4.0)
        snap = self.engine.state.snapshot()
        for key in ("walker", "camera", "risk", "vehicles", "alerts", "fps"):
            self.assertIn(key, snap)
        self.assertAlmostEqual(snap["walker"]["station_m"], 90.0 + 4.0, delta=0.5)
        self.assertNotEqual(snap["walker"]["lat"], 0.0)
        self.assertLess(snap["walker"]["distance_to_crossing_m"], 10.0)

    def test_the_pages_quote_the_frame_they_show(self):
        self.run_loop(seconds=6.0)
        snap = self.engine.state.snapshot()
        frame_risk = self.engine.state.frame_risk
        self.assertIsNotNone(frame_risk)
        self.assertEqual(snap["risk"]["ttc_s"], frame_risk.ttc_s)
        self.assertEqual(snap["risk"]["gap_m"], frame_risk.gap_m)
        self.assertEqual(snap["risk"]["level"], frame_risk.level)

    def test_the_walker_loops_the_route(self):
        walker = self.engine.state.walker
        walker.station_m = 119.5
        walker.step(1.0)
        self.assertLess(walker.station_m, 5.0)


if __name__ == "__main__":
    unittest.main()
