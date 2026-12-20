"""Calibration tooling: a traced axis becomes a config that can be checked."""
import json
import os
import tempfile
import unittest

import cv2
import numpy as np

from pathguard.calibrate import build_config, dump_frame, report, stations_from_points, write_config
from pathguard.config import load_config


class StationsTest(unittest.TestCase):
    def test_explicit_stations_are_used(self):
        self.assertEqual(stations_from_points([[0, 0], [0, 10], [0, 20]], [0, 5, 12]), [0.0, 5.0, 12.0])

    def test_a_repeating_ruler_gives_equal_stations(self):
        self.assertEqual(stations_from_points([[0, 0], [0, 10], [0, 20]], ruler_m=12), [0.0, 12.0, 24.0])

    def test_one_or_the_other_is_required(self):
        with self.assertRaises(ValueError):
            stations_from_points([[0, 0], [0, 10]])
        with self.assertRaises(ValueError):
            stations_from_points([[0, 0], [0, 10]], [0])


class BuildTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()

    def test_it_writes_a_config_that_loads(self):
        config = build_config(
            clip="data/clip.mp4",
            camera_id="CAM-9",
            name="test junction",
            points=[[100, 50], [120, 150], [140, 250]],
            stations=[0, 20, 40],
        )
        path = write_config(config, os.path.join(self.tmp, "configs", "new.json"))
        cfg = load_config(path)
        self.assertEqual(cfg.cameras[0].id, "CAM-9")
        self.assertEqual(list(cfg.cameras[0].road.stations), [0.0, 20.0, 40.0])
        self.assertGreater(cfg.walker.crossing_m, cfg.walker.route_start_m)

    def test_the_crop_covers_the_traced_points(self):
        config = build_config(
            clip="clip.mp4", camera_id="C", name="n",
            points=[[100, 50], [200, 250]], stations=[0, 30],
        )
        x, y, w, h = config["cameras"][0]["crop"]
        self.assertLessEqual(x, 100)
        self.assertLessEqual(y, 50)
        self.assertGreaterEqual(x + w, 200)
        self.assertGreaterEqual(y + h, 250)

    def test_coordinates_are_optional(self):
        config = build_config(clip="c.mp4", camera_id="C", name="n", points=[[0, 0], [0, 100]], stations=[0, 10])
        self.assertNotIn("lat", config["cameras"][0])
        with_latlon = build_config(clip="c.mp4", camera_id="C", name="n", points=[[0, 0], [0, 100]],
                                   stations=[0, 10], lat=47.5, lon=-122.1)
        self.assertEqual(with_latlon["cameras"][0]["lat"], 47.5)

    def test_too_few_points_is_refused(self):
        with self.assertRaises(ValueError):
            build_config(clip="c.mp4", camera_id="C", name="n", points=[[0, 0]], stations=[0])

    def test_the_report_reads_the_config(self):
        config = build_config(clip="c.mp4", camera_id="C", name="n", points=[[0, 0], [0, 100]], stations=[0, 10])
        path = write_config(config, os.path.join(self.tmp, "configs", "r.json"))
        text = report(load_config(path))
        self.assertIn("scale is plausible", text)
        self.assertIn("clip exists", text)


class FrameTest(unittest.TestCase):
    def test_a_frame_is_written_with_a_grid(self):
        tmp = tempfile.mkdtemp()
        clip = os.path.join(tmp, "clip.avi")
        writer = cv2.VideoWriter(clip, cv2.VideoWriter_fourcc(*"MJPG"), 10.0, (120, 80))
        for _ in range(10):
            writer.write(np.full((80, 120, 3), 90, dtype=np.uint8))
        writer.release()
        out = dump_frame(clip, at_s=0.2, out_path=os.path.join(tmp, "frame.png"), grid=40)
        self.assertTrue(os.path.exists(out))
        image = cv2.imread(out)
        self.assertEqual(image.shape[:2], (80, 120))


if __name__ == "__main__":
    unittest.main()
