"""Tracking: the same car keeps its id, and a lost one is dropped."""
import unittest

from pathguard.detection import Detection
from pathguard.tracking import Tracker, iou


def car(x, y, w=40, h=30):
    return Detection(x, y, x + w, y + h, 0.9, 2, "car")


class IoUTest(unittest.TestCase):
    def test_identical_boxes(self):
        self.assertAlmostEqual(iou((0, 0, 10, 10), (0, 0, 10, 10)), 1.0)

    def test_disjoint_boxes(self):
        self.assertEqual(iou((0, 0, 10, 10), (20, 20, 30, 30)), 0.0)

    def test_half_overlap(self):
        self.assertAlmostEqual(iou((0, 0, 10, 10), (5, 0, 15, 10)), 1 / 3, places=4)


class TrackerTest(unittest.TestCase):
    def test_ids_are_stable_for_a_moving_car(self):
        tracker = Tracker(min_hits=2)
        ids = set()
        for frame in range(8):
            tracks = tracker.update([car(100 + frame * 5, 100)], t=frame * 0.1)
            ids.update(tr.track_id for tr in tracks)
        self.assertEqual(len(ids), 1)

    def test_two_cars_get_two_ids(self):
        tracker = Tracker(min_hits=2)
        tracks = []
        for frame in range(6):
            tracks = tracker.update([car(50 + frame * 4, 100), car(300, 100 + frame * 4)], t=frame * 0.1)
        self.assertEqual(len({tr.track_id for tr in tracks}), 2)

    def test_a_track_is_dropped_after_it_disappears(self):
        tracker = Tracker(min_hits=1, max_age=2)
        for frame in range(3):
            tracker.update([car(100, 100)], t=frame * 0.1)
        self.assertEqual(len(tracker.tracks), 1)
        for frame in range(3, 8):
            tracker.update([], t=frame * 0.1)
        self.assertEqual(len(tracker.tracks), 0)

    def test_a_new_track_is_not_reported_before_it_is_confirmed(self):
        tracker = Tracker(min_hits=3)
        self.assertEqual(tracker.update([car(100, 100)], t=0.0), [])
        self.assertEqual(tracker.update([car(100, 100)], t=0.1), [])
        self.assertEqual(len(tracker.update([car(100, 100)], t=0.2)), 1)

    def test_different_classes_do_not_share_a_track(self):
        tracker = Tracker(min_hits=1)
        tracker.update([car(100, 100)], t=0.0)
        truck = Detection(100, 100, 140, 130, 0.9, 7, "truck")
        tracks = tracker.update([truck], t=0.1)
        self.assertEqual(len(tracks), 1)
        self.assertEqual(tracks[0].class_name, "truck")


if __name__ == "__main__":
    unittest.main()
