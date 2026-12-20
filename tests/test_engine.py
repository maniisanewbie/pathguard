"""The whole loop, without a model and without footage.

Fake cameras and a fake detector drive the real engine: two cameras, the walker
matched to the one covering their metre, the handover when they walk into the
next stretch, and a still camera that is honest about not measuring speed.
"""
import json
import os
import tempfile
import unittest

import numpy as np

from pathguard.config import load_config
from pathguard.detection import Detection
from pathguard.risk import Risk
from pathguard.engine import Engine
from pathguard.sources import CameraSource


class FakeSource(CameraSource):
    def __init__(self, kind="file"):
        self.kind = kind
        self.closed = False

    @property
    def label(self):
        return f"fake {self.kind}"

    def frames(self):
        return iter(())

    def close(self):
        self.closed = True


class FakeDetector:
    """One car, at a station the test sets directly."""

    def __init__(self, speed_mps=10.0, start_station=0.0):
        self.speed_mps = speed_mps
        self.start_station = start_station
        self.t = 0.0

    def detect(self, image):
        # The test road is x=100, y 0..200 mapped to 0..100 m, so station s is
        # at y = 2 * s.
        station = self.start_station + self.speed_mps * self.t
        y = 2.0 * station
        return [Detection(90.0, y - 20.0, 110.0, y, 0.9, 2, "car")]


ROAD = {"points": [[100, 0], [100, 200]], "stations": [0, 100], "bearing_deg": 200.0}

CONFIG = {
    "detector": {"model": "unused.onnx", "score_threshold": 0.3},
    "road": ROAD,
    "cameras": [
        {"id": "CAM-1", "name": "first stretch", "source": {"kind": "file", "path": "unused.mp4"},
         "crop": [0, 0, 200, 200], "covers_m": [0, 50]},
        {"id": "CAM-2", "name": "second stretch", "source": {"kind": "file", "path": "unused.mp4"},
         "crop": [0, 0, 200, 200], "covers_m": [50, 100]},
    ],
    "walker": {"start_m": 10.0, "speed_mps": 1.0, "crossing_m": 60.0,
               "route_start_m": 0.0, "route_end_m": 100.0},
    "risk": {"danger_s": 3.0, "warn_s": 5.5, "watch_s": 9.0, "max_gap_m": 140.0,
             "max_offset_m": 60.0, "min_speed_kmh": 7.0, "min_gap_m": 2.0,
             "expected_speed_kmh": 45.0},
}


class EngineTest(unittest.TestCase):
    def build(self, config=None, kinds=("file", "file")):
        self.tmp = tempfile.mkdtemp()
        os.makedirs(os.path.join(self.tmp, "configs"), exist_ok=True)
        path = os.path.join(self.tmp, "configs", "test.json")
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(config or CONFIG, fh)
        cfg = load_config(path)
        self.detector = FakeDetector()
        sources = {cam.id: FakeSource(kind) for cam, kind in zip(cfg.cameras, kinds)}
        return Engine(cfg, sources=sources, detector=self.detector)

    def drive(self, engine, seconds=6.0, dt=0.1):
        frame = np.zeros((200, 200, 3), dtype=np.uint8)
        t = 0.0
        while t < seconds:
            self.detector.t = t
            for worker in engine.workers.values():
                worker.process(frame, t)
            engine.score(dt)
            t += dt
        return t

    def test_the_walker_is_matched_to_the_camera_covering_them(self):
        engine = self.build()
        self.assertEqual(engine.state.active_camera_id, "CAM-1")
        self.drive(engine, seconds=45.0)          # 45 s at 1 m/s walks past 50 m
        self.assertEqual(engine.state.active_camera_id, "CAM-2")

    def test_the_handover_is_recorded(self):
        engine = self.build()
        self.drive(engine, seconds=45.0)
        self.assertTrue(engine.state.handoffs)
        first = engine.state.handoffs[0]
        self.assertEqual((first["from"], first["to"]), ("CAM-1", "CAM-2"))
        self.assertGreaterEqual(first["station_m"], 50.0)

    def test_a_measured_camera_reports_a_speed(self):
        engine = self.build()
        self.drive(engine, seconds=4.0)
        vehicles = list(engine.workers["CAM-1"].state.vehicles.values())
        self.assertTrue(vehicles)
        self.assertAlmostEqual(vehicles[0].speed_mps, 10.0, delta=1.5)
        self.assertEqual(engine.workers["CAM-1"].state.mode, "measured")

    def test_a_still_camera_measures_no_speed_and_says_so(self):
        engine = self.build(kinds=("still", "still"))
        self.drive(engine, seconds=3.0)
        snap = engine.snapshot()
        self.assertEqual(snap["risk"]["mode"], "presence")
        self.assertIsNone(snap["risk"]["ttc_s"])
        for row in snap["vehicles"]:
            self.assertIsNone(row["speed_kmh"])
        self.assertIn("presence only", snap["risk"]["message"].lower())

    def test_a_still_camera_still_warns_when_a_vehicle_is_close(self):
        config = json.loads(json.dumps(CONFIG))
        config["walker"]["start_m"] = 12.0
        engine = self.build(config=config, kinds=("still", "still"))
        self.drive(engine, seconds=1.0)
        self.assertNotEqual(engine.state.risk.level, "clear")

    def test_alerts_name_the_camera_and_the_reason(self):
        engine = self.build()
        self.drive(engine, seconds=6.0)
        alerts = engine.state.alert_history
        self.assertTrue(alerts)
        for alert in alerts:
            self.assertIn("camera", alert)
            self.assertTrue(alert["reason"])
            self.assertNotEqual(alert["level"], "clear")

    def test_the_pages_quote_the_risk_they_show(self):
        engine = self.build()
        self.drive(engine, seconds=5.0)
        snap = engine.snapshot()
        shown = engine.state.display_risk()
        self.assertEqual(snap["risk"]["level"], shown.level)
        self.assertEqual(snap["risk"]["gap_m"], shown.gap_m)

    def test_a_raised_level_stays_on_screen_long_enough_to_read(self):
        # Display only: the banner holds, the risk itself goes on being honest.
        engine = self.build()
        engine.state.risk = Risk()
        engine.state.display_risk_held = Risk(level="warn", message="held", gap_m=20.0)
        engine.state.display_level = "warn"
        engine.state.display_until = 100.0
        self.assertEqual(engine.state.display_risk(now=99.0).level, "warn")
        self.assertEqual(engine.state.risk.level, "clear")
        self.assertEqual(engine.state.display_risk(now=101.0).level, "clear")

    def test_the_walker_loops_the_route(self):
        engine = self.build()
        worker = engine.workers["CAM-1"]
        worker.state.source_t = 0.0
        engine.score(0.1)
        engine.state.walker.station_m = 99.5
        worker.state.source_t = 1.0
        engine.score(0.1)
        self.assertLess(engine.state.walker.station_m, 5.0)

    def test_a_recorded_camera_moves_the_walker_in_footage_time(self):
        engine = self.build()
        worker = engine.workers["CAM-1"]
        worker.state.source_t = 0.0
        engine.score(0.1)
        start = engine.state.walker.station_m
        worker.state.source_t = 2.0
        engine.score(0.1)
        self.assertAlmostEqual(engine.state.walker.station_m - start, 2.0, delta=0.2)


if __name__ == "__main__":
    unittest.main()
