"""Config: the file is validated, and its paths resolve from the repo root."""
import json
import os
import tempfile
import unittest

from pathguard.config import ConfigError, SourceSpec, load_config


def write_config(tmpdir, **overrides):
    cfg = {
        "camera": {
            "id": "CAM-1",
            "name": "test camera",
            "lat": 47.5,
            "lon": -122.1,
            "source": {"kind": "file", "path": "data/clip.mp4"},
            "crop": [0, 0, 100, 100],
        },
        "detector": {"model": "models/yolox.onnx", "score_threshold": 0.3},
        "road": {"points": [[0, 0], [0, 100]], "stations": [0, 50]},
        "walker": {"start_m": 10},
        "risk": {"danger_s": 3.0, "warn_s": 5.0, "watch_s": 9.0},
    }
    cfg.update(overrides)
    path = os.path.join(tmpdir, "configs", "test.json")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(cfg, fh)
    return path


class ConfigTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()

    def test_paths_resolve_from_repository_root(self):
        cfg = load_config(write_config(self.tmp))
        self.assertEqual(cfg.cameras[0].source.path, os.path.join(self.tmp, "data", "clip.mp4"))
        self.assertEqual(cfg.detector.model, os.path.join(self.tmp, "models", "yolox.onnx"))

    def test_defaults_are_filled(self):
        cfg = load_config(write_config(self.tmp))
        self.assertEqual(cfg.cameras[0].id, "CAM-1")
        self.assertEqual(cfg.cameras[0].roi, cfg.cameras[0].crop)
        self.assertAlmostEqual(cfg.walker.speed_mps, 1.35)

    def test_missing_camera_is_an_error(self):
        path = write_config(self.tmp)
        with open(path, encoding="utf-8") as fh:
            raw = json.load(fh)
        del raw["camera"]
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(raw, fh)
        with self.assertRaises(ConfigError):
            load_config(path)

    def test_station_count_must_match_points(self):
        path = write_config(self.tmp)
        with open(path, encoding="utf-8") as fh:
            raw = json.load(fh)
        raw["road"]["stations"] = [0, 10, 20]
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(raw, fh)
        with self.assertRaises(ConfigError):
            load_config(path)

    def test_risk_thresholds_must_be_ordered(self):
        with self.assertRaises(ConfigError):
            load_config(write_config(self.tmp, risk={"danger_s": 6, "warn_s": 5, "watch_s": 9}))

    def test_unknown_source_kind_is_rejected(self):
        with self.assertRaises(ConfigError):
            SourceSpec(kind="carrier-pigeon", url="http://example.com/a.jpg")

    def test_a_file_source_needs_a_path(self):
        with self.assertRaises(ConfigError):
            SourceSpec(kind="file")

    def test_a_camera_without_coordinates_says_so(self):
        path = write_config(self.tmp)
        with open(path, encoding="utf-8") as fh:
            raw = json.load(fh)
        del raw["camera"]["lat"], raw["camera"]["lon"]
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(raw, fh)
        cfg = load_config(path)
        self.assertFalse(cfg.cameras[0].has_coordinates)
        self.assertIsNone(cfg.cameras[0].lat)

    def test_a_camera_with_coordinates_has_them(self):
        self.assertTrue(load_config(write_config(self.tmp)).cameras[0].has_coordinates)

    def test_two_cameras_and_the_one_watching_a_metre(self):
        path = write_config(self.tmp)
        with open(path, encoding="utf-8") as fh:
            raw = json.load(fh)
        raw["cameras"] = [
            dict(raw["camera"], id="CAM-1", covers_m=[0, 150]),
            dict(raw["camera"], id="CAM-2", covers_m=[150, 260]),
        ]
        del raw["camera"]
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(raw, fh)
        cfg = load_config(path)
        self.assertEqual([c.id for c in cfg.cameras], ["CAM-1", "CAM-2"])
        self.assertEqual(cfg.camera_for(20).id, "CAM-1")
        self.assertEqual(cfg.camera_for(200).id, "CAM-2")

    def test_duplicate_camera_ids_are_refused(self):
        path = write_config(self.tmp)
        with open(path, encoding="utf-8") as fh:
            raw = json.load(fh)
        raw["cameras"] = [dict(raw["camera"], id="CAM-1"), dict(raw["camera"], id="CAM-1")]
        del raw["camera"]
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(raw, fh)
        with self.assertRaises(ConfigError):
            load_config(path)

    def test_covers_must_run_forwards(self):
        path = write_config(self.tmp)
        with open(path, encoding="utf-8") as fh:
            raw = json.load(fh)
        raw["camera"]["covers_m"] = [100, 50]
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(raw, fh)
        with self.assertRaises(ConfigError):
            load_config(path)

    def test_demo_config_loads(self):
        cfg = load_config("configs/semi_rural_junction.json")
        self.assertEqual(cfg.cameras[0].source.kind, "file")
        self.assertTrue(os.path.isabs(cfg.cameras[0].source.path))
        self.assertGreater(len(cfg.cameras[0].road.stations), 2)


if __name__ == "__main__":
    unittest.main()
