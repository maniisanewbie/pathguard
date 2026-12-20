"""Validation: a config that cannot be true must not start the run."""
import json
import os
import tempfile
import unittest

from pathguard.config import ConfigError, load_config
from pathguard.validate import assert_runnable, check_config


def base_config(tmpdir, **camera_overrides):
    cfg = {
        "detector": {"model": "models/yolox.onnx", "score_threshold": 0.3},
        "road": {"points": [[100, 0], [100, 200]], "stations": [0, 100]},
        "camera": {
            "id": "CAM-1",
            "name": "test",
            "source": {"kind": "file", "path": "data/clip.mp4"},
            "crop": [50, 0, 100, 200],
            "covers_m": [0, 100],
        },
        "walker": {"start_m": 10, "crossing_m": 90, "route_start_m": 0, "route_end_m": 100},
    }
    cfg["camera"].update(camera_overrides)
    path = os.path.join(tmpdir, "configs", "test.json")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(cfg, fh)
    return path


class ValidateTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()

    def test_a_sane_config_passes(self):
        path = base_config(self.tmp)
        os.makedirs(os.path.join(self.tmp, "models"), exist_ok=True)
        open(os.path.join(self.tmp, "models", "yolox.onnx"), "w").close()
        os.makedirs(os.path.join(self.tmp, "data"), exist_ok=True)
        open(os.path.join(self.tmp, "data", "clip.mp4"), "w").close()
        cfg = load_config(path)
        assert_runnable(cfg)          # does not raise
        self.assertTrue(all(c.ok for c in check_config(cfg)))

    def test_an_axis_off_the_road_is_caught(self):
        path = base_config(self.tmp, crop=[900, 0, 100, 200])
        cfg = load_config(path)
        failed = [c.name for c in check_config(cfg) if not c.ok]
        self.assertTrue(any("axis passes through" in name for name in failed))

    def test_an_absurd_scale_is_caught(self):
        path = base_config(self.tmp)
        with open(path, encoding="utf-8") as fh:
            raw = json.load(fh)
        raw["road"]["stations"] = [0, 900]      # 200 px for 900 m
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(raw, fh)
        cfg = load_config(path)
        failed = [c.name for c in check_config(cfg) if not c.ok]
        self.assertTrue(any("scale is plausible" in name for name in failed))

    def test_an_unwatched_route_is_caught(self):
        path = base_config(self.tmp, covers_m=[0, 40])
        cfg = load_config(path)
        failed = [c.name for c in check_config(cfg) if not c.ok]
        self.assertTrue(any("route" in name for name in failed))

    def test_a_missing_clip_is_caught(self):
        path = base_config(self.tmp)
        cfg = load_config(path)
        failed = [c.name for c in check_config(cfg) if not c.ok]
        self.assertTrue(any("clip exists" in name for name in failed))

    def test_assert_runnable_names_every_failure(self):
        path = base_config(self.tmp, crop=[900, 0, 100, 200], covers_m=[0, 40])
        cfg = load_config(path)
        with self.assertRaises(ConfigError) as ctx:
            assert_runnable(cfg)
        message = str(ctx.exception)
        self.assertIn("axis passes through", message)
        self.assertIn("route", message)


if __name__ == "__main__":
    unittest.main()
