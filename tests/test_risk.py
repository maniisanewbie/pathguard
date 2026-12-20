"""Risk: the number the walker acts on, and the cases that must not raise it."""
import unittest

from pathguard.config import RiskConfig
from pathguard.risk import Risk, Vehicle, assess, candidates, classify, is_escalation, refresh


def vehicle(track_id=1, station=0.0, offset=0.0, speed_mps=10.0):
    return Vehicle(
        track_id=track_id,
        station_m=station,
        offset_m=offset,
        speed_mps=speed_mps,
        box=(0.0, 0.0, 10.0, 10.0),
        seen_at=0.0,
    )


class ClassifyTest(unittest.TestCase):
    def setUp(self):
        self.cfg = RiskConfig(danger_s=3.0, warn_s=5.5, watch_s=9.0)

    def test_thresholds_are_inclusive(self):
        self.assertEqual(classify(3.0, self.cfg), "danger")
        self.assertEqual(classify(3.01, self.cfg), "warn")
        self.assertEqual(classify(5.5, self.cfg), "warn")
        self.assertEqual(classify(5.51, self.cfg), "watch")
        self.assertEqual(classify(9.0, self.cfg), "watch")
        self.assertEqual(classify(9.01, self.cfg), "clear")


class AssessTest(unittest.TestCase):
    def setUp(self):
        self.cfg = RiskConfig()

    def test_nothing_in_view_is_clear(self):
        risk = assess(100.0, [], self.cfg)
        self.assertEqual(risk.level, "clear")
        self.assertIsNone(risk.ttc_s)

    def test_time_to_conflict_is_gap_over_speed(self):
        risk = assess(100.0, [vehicle(station=50.0, speed_mps=10.0)], self.cfg)
        self.assertAlmostEqual(risk.ttc_s, 5.0, places=3)
        self.assertEqual(risk.level, "warn")

    def test_the_nearest_conflict_wins(self):
        risk = assess(
            100.0,
            [vehicle(1, station=90.0, speed_mps=10.0), vehicle(2, station=40.0, speed_mps=20.0)],
            self.cfg,
        )
        self.assertEqual(risk.vehicle_id, 1)
        self.assertEqual(risk.level, "danger")

    def test_a_vehicle_ahead_is_not_a_threat(self):
        self.assertEqual(assess(100.0, [vehicle(station=130.0)], self.cfg).level, "clear")

    def test_a_parked_vehicle_is_not_a_threat(self):
        self.assertEqual(assess(100.0, [vehicle(station=90.0, speed_mps=0.0)], self.cfg).level, "clear")

    def test_a_vehicle_in_the_other_carriageway_is_ignored(self):
        self.assertEqual(assess(100.0, [vehicle(station=90.0, offset=70.0)], self.cfg).level, "clear")

    def test_a_vehicle_too_far_back_is_ignored(self):
        self.assertEqual(assess(100.0, [vehicle(station=0.0, speed_mps=1.0)], self.cfg).level, "clear")

    def test_a_vehicle_that_already_passed_is_ignored(self):
        self.assertEqual(assess(100.0, [vehicle(station=100.5, speed_mps=10.0)], self.cfg).level, "clear")

    def test_candidates_are_ordered_by_time(self):
        found = candidates(
            100.0,
            [vehicle(1, station=20.0, speed_mps=10.0), vehicle(2, station=90.0, speed_mps=5.0)],
            self.cfg,
        )
        self.assertEqual([v.track_id for _, _, v in found], [2, 1])


class RefreshTest(unittest.TestCase):
    def test_the_numbers_follow_the_vehicle_in_view(self):
        risk = Risk(level="danger", ttc_s=3.0, gap_m=26.0, vehicle_id=17, speed_kmh=35.0, message="raised")
        out = refresh(risk, 100.0, [vehicle(17, station=83.0, speed_mps=31.0 / 3.6)])
        self.assertAlmostEqual(out.gap_m, 17.0, places=1)
        self.assertAlmostEqual(out.speed_kmh, 31.0, places=1)
        self.assertEqual(out.ttc_s, round(17.0 / (31.0 / 3.6), 1))
        self.assertEqual(out.level, "danger")

    def test_every_surface_gets_the_same_rounded_number(self):
        risk = assess(100.0, [vehicle(station=83.0, speed_mps=8.61)], RiskConfig())
        self.assertEqual(risk.ttc_s, round(risk.ttc_s, 1))
        self.assertEqual(risk.gap_m, round(risk.gap_m, 1))

    def test_a_vehicle_that_has_gone_keeps_the_numbers_it_was_raised_with(self):
        risk = Risk(level="danger", ttc_s=2.0, gap_m=20.0, vehicle_id=17, speed_kmh=35.0, message="raised")
        self.assertEqual(refresh(risk, 100.0, []), risk)

    def test_a_vehicle_now_ahead_is_not_quoted_as_approaching(self):
        risk = Risk(level="danger", ttc_s=2.0, gap_m=20.0, vehicle_id=17, speed_kmh=35.0, message="raised")
        out = refresh(risk, 100.0, [vehicle(17, station=110.0)])
        self.assertEqual(out.gap_m, 20.0)


class EscalationTest(unittest.TestCase):
    def test_a_new_level_is_logged(self):
        self.assertTrue(is_escalation("clear", "watch"))
        self.assertTrue(is_escalation("warn", "danger"))

    def test_repeats_and_recoveries_are_not(self):
        self.assertFalse(is_escalation("warn", "warn"))
        self.assertFalse(is_escalation("danger", "clear"))
        self.assertFalse(is_escalation("clear", "clear"))


if __name__ == "__main__":
    unittest.main()
