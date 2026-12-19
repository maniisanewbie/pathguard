import unittest

import numpy as np

from roadsafe.core import (
    HandoffBus, RoadAxis, RogueRules, SpeedEstimator, Tracker, Track,
    appearance_signature, signature_similarity, iou,
)
from roadsafe.detector import Detection


def det(x, y, w=40, h=30, cls="car"):
    return Detection(x, y, x + w, y + h, 0.9, 2 if cls == "car" else 0, cls)


class TestRoadAxis(unittest.TestCase):
    def test_linear_axis_stations(self):
        axis = RoadAxis([[0, 0], [100, 0]], total_metres=100)
        self.assertAlmostEqual(axis.project(0, 0)[0], 0.0, places=3)
        self.assertAlmostEqual(axis.project(50, 0)[0], 50.0, places=3)
        self.assertAlmostEqual(axis.project(100, 0)[0], 100.0, places=3)

    def test_non_uniform_stations(self):
        axis = RoadAxis([[0, 0], [100, 0], [200, 0]], stations=[0, 10, 50])
        self.assertAlmostEqual(axis.project(50, 0)[0], 5.0, places=3)
        self.assertAlmostEqual(axis.project(150, 0)[0], 30.0, places=3)

    def test_inverse_roundtrip(self):
        axis = RoadAxis([[0, 0], [100, 50], [200, 60]], stations=[0, 30, 50])
        for s in (0, 12, 29, 44, 50):
            x, y = axis.point_at(s)
            self.assertAlmostEqual(axis.project(x, y)[0], s, places=2)


class TestSpeed(unittest.TestCase):
    def test_constant_speed(self):
        est = SpeedEstimator(window_s=2.0, min_samples=3)
        for i in range(10):
            est.add(i * 0.1, 10.0 * i * 0.1)   # 10 m/s
        self.assertAlmostEqual(est.speed(), 10.0, places=2)

    def test_not_enough_samples(self):
        est = SpeedEstimator()
        est.add(0.0, 0.0)
        self.assertIsNone(est.speed())


class TestTracker(unittest.TestCase):
    def test_keeps_id_across_frames(self):
        tr = Tracker(min_hits=2, max_age=3)
        ids = []
        for i in range(6):
            tracks = tr.update([det(100 + 5 * i, 100)], t=i * 0.1)
            if tracks:
                ids.append(tracks[0].track_id)
        self.assertEqual(len(set(ids)), 1)

    def test_new_object_gets_new_id(self):
        tr = Tracker(min_hits=1, max_age=1)
        a = tr.update([det(100, 100)], t=0.0)[0]
        b = tr.update([det(600, 400)], t=0.1)[0]
        self.assertNotEqual(a.track_id, b.track_id)

    def test_iou(self):
        self.assertAlmostEqual(iou((0, 0, 10, 10), (0, 0, 10, 10)), 1.0)
        self.assertEqual(iou((0, 0, 10, 10), (20, 20, 30, 30)), 0.0)


class TestRules(unittest.TestCase):
    def test_speeding(self):
        r = RogueRules(speed_limit_kmh=40, speed_tolerance_kmh=5)
        t = Track(track_id=1, class_name="car", box=(0, 0, 10, 10), t=0.0)
        t.speed_mps = 50 / 3.6
        r.apply(t, 1.0, expected_direction=1)
        self.assertTrue(t.speeding)
        self.assertTrue(t.rogue)

    def test_wrong_way_needs_sustained_motion(self):
        r = RogueRules(wrong_way_seconds=1.0, min_speed_kmh=5)
        t = Track(track_id=1, class_name="car", box=(0, 0, 10, 10), t=0.0)
        t.speed_mps = -8.0
        r.apply(t, 0.5, expected_direction=1)
        self.assertFalse(t.wrong_way)
        r.apply(t, 1.6, expected_direction=1)
        self.assertTrue(t.wrong_way)

    def test_correct_direction_is_not_wrong_way(self):
        r = RogueRules()
        t = Track(track_id=1, class_name="car", box=(0, 0, 10, 10), t=0.0)
        t.speed_mps = 8.0
        for k in range(10):
            r.apply(t, k * 0.2, expected_direction=1)
        self.assertFalse(t.wrong_way)


class TestHandoff(unittest.TestCase):
    def _sig(self, seed):
        rng = np.random.default_rng(seed)
        v = rng.random(64).astype(np.float32)
        return v / np.linalg.norm(v)

    def test_matches_same_vehicle_downstream(self):
        bus = HandoffBus(max_age_s=10, min_appearance=0.5, max_station_error_m=40)
        up = Track(track_id=7, class_name="car", box=(0, 0, 10, 10), t=0.0)
        up.station, up.speed_mps, up.signature, up.rogue_reason = 20.0, 12.0, self._sig(1), "speeding"
        th = bus.publish("CAM-1", up, 0.0)

        down = Track(track_id=99, class_name="car", box=(0, 0, 10, 10), t=3.0)
        down.station, down.signature, down.speed_mps = 20.0 + 12.0 * 3.0, self._sig(1), 12.0
        m = bus.try_match("CAM-2", down, 3.0)
        self.assertIsNotNone(m)
        self.assertEqual(m.threat_id, th.threat_id)
        self.assertAlmostEqual(m.latency_s, 3.0, places=3)

    def test_rejects_wrong_appearance(self):
        bus = HandoffBus(min_appearance=0.9, max_station_error_m=40)
        up = Track(track_id=7, class_name="car", box=(0, 0, 10, 10), t=0.0)
        up.station, up.speed_mps, up.signature = 20.0, 12.0, self._sig(1)
        bus.publish("CAM-1", up, 0.0)
        down = Track(track_id=99, class_name="car", box=(0, 0, 10, 10), t=3.0)
        down.station, down.signature, down.speed_mps = 56.0, self._sig(2), 12.0
        self.assertIsNone(bus.try_match("CAM-2", down, 3.0))

    def test_rejects_same_camera(self):
        bus = HandoffBus()
        up = Track(track_id=7, class_name="car", box=(0, 0, 10, 10), t=0.0)
        up.station, up.speed_mps, up.signature = 20.0, 12.0, self._sig(1)
        bus.publish("CAM-1", up, 0.0)
        same = Track(track_id=8, class_name="car", box=(0, 0, 10, 10), t=3.0)
        same.station, same.signature, same.speed_mps = 56.0, self._sig(1), 12.0
        self.assertIsNone(bus.try_match("CAM-1", same, 3.0))


class TestAppearance(unittest.TestCase):
    def test_signature_similarity_bounds(self):
        frame = np.zeros((100, 100, 3), np.uint8)
        frame[:, :50] = (0, 0, 255)
        a = appearance_signature(frame, (0, 0, 50, 50))
        b = appearance_signature(frame, (50, 0, 100, 50))
        self.assertLess(signature_similarity(a, b), 0.99)
        self.assertAlmostEqual(signature_similarity(a, a), 1.0, places=5)


if __name__ == "__main__":
    unittest.main()
