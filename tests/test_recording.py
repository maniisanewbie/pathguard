"""A recording of a live public traffic camera: what it is, and what it never claims."""
import json
import os
import tempfile
import unittest

from pathguard.config import SourceSpec, load_config
from pathguard.detection import Detection
from pathguard.engine import Engine
from pathguard.sources import CameraSource, open_source


class FakeSource(CameraSource):
    kind = "recording"

    def __init__(self, spec=None):
        self.spec = spec

    @property
    def label(self):
        return "fake recording"

    def frames(self):
        return iter(())

    def close(self):
        pass


class FakeDetector:
    def detect(self, image):
        return [Detection(90.0, 150.0, 110.0, 190.0, 0.9, 2, "car")]


def build(source_kind="recording", **extra):
    tmp = tempfile.mkdtemp()
    os.makedirs(os.path.join(tmp, "configs"), exist_ok=True)
    camera = {
        "id": "CAM-R", "name": "MG Road junction",
        "source": {"kind": source_kind, "path": "unused.mp4"},
        "crop": [0, 0, 200, 200], "covers_m": [0, 50],
        "road": {"points": [[100, 0], [100, 200]], "stations": [0, 100], "bearing_deg": 90.0},
    }
    camera.update(extra)
    cfg = {
        "detector": {"model": "unused.onnx"},
        "cameras": [camera],
        "walker": {"start_m": 10.0, "speed_mps": 1.0, "crossing_m": 60.0,
                   "route_start_m": 0.0, "route_end_m": 100.0},
        "risk": {"danger_s": 3.0, "warn_s": 5.5, "watch_s": 9.0},
    }
    path = os.path.join(tmp, "configs", "test.json")
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(cfg, fh)
    return load_config(path)


class RecordingConfigTest(unittest.TestCase):
    def test_the_provenance_is_read_from_the_config(self):
        cfg = build(source_url="https://example.invalid/cam-7", place="MG Road, Bengaluru",
                    captured_at="2026-12-20 21:10 IST")
        cam = cfg.cameras[0]
        self.assertTrue(cam.is_recording)
        self.assertEqual(cam.source_url, "https://example.invalid/cam-7")
        self.assertEqual(cam.place, "MG Road, Bengaluru")
        self.assertEqual(cam.captured_at, "2026-12-20 21:10 IST")

    def test_a_recording_source_is_its_own_kind(self):
        src = open_source(SourceSpec(kind="recording", path="data/demo_junction.mp4"))
        try:
            self.assertEqual(src.kind, "recording")
        finally:
            src.close()

    def test_a_recording_without_provenance_is_refused(self):
        from pathguard.config import ConfigError
        with self.assertRaises(ConfigError) as caught:
            build(place="MG Road, Bengaluru")
        self.assertIn("source_url", str(caught.exception))
        self.assertIn("captured_at", str(caught.exception))

    def test_a_live_file_is_not_a_recording(self):
        self.assertFalse(build(source_kind="file").cameras[0].is_recording)


class RecordingSnapshotTest(unittest.TestCase):
    def engine(self):
        cfg = build(source_url="https://example.invalid/cam-7", place="MG Road, Bengaluru",
                    captured_at="2026-12-20 21:10 IST")
        engine = Engine(cfg, sources={"CAM-R": FakeSource()}, detector=FakeDetector())
        engine.workers["CAM-R"].state.frames = 5
        return engine

    def test_it_is_never_called_live(self):
        cam = self.engine().snapshot(now=1000.0)["camera"]
        self.assertTrue(cam["recorded"])
        self.assertFalse(cam["live"])
        self.assertEqual(cam["source_url"], "https://example.invalid/cam-7")
        self.assertEqual(cam["place"], "MG Road, Bengaluru")
        self.assertEqual(cam["captured_at"], "2026-12-20 21:10 IST")

    def test_it_still_measures(self):
        # Consecutive frames are what speed needs, and a recording has them.
        cam = self.engine().snapshot(now=1000.0)["camera"]
        self.assertEqual(cam["mode"], "measured")


if __name__ == "__main__":
    unittest.main()
