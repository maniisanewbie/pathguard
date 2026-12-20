"""Risk: the signals that fire, the ones that must not, and the worst-wins rule."""
import unittest

from pathguard.config import RiskConfig
from pathguard.risk import (
    Risk,
    Vehicle,
    assess,
    candidates,
    classify,
    is_escalation,
    refresh,
    signals_for,
    speed_is_plausible,
)


def vehicle(track_id=1, station=0.0, offset=0.0, speed_mps=10.0, offset_mps=0.0, unlit=False):
    return Vehicle(
        track_id=track_id,
        station_m=station,
        offset_m=offset,
        speed_mps=speed_mps,
        box=(0.0, 0.0, 10.0, 10.0),
        seen_at=0.0,
        offset_mps=offset_mps,
        unlit=unlit,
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

    def test_a_vehicle_ahead_is_not_on_a_conflict_path(self):
        risk = assess(100.0, [vehicle(station=130.0)], self.cfg)
        self.assertEqual(risk.level, "clear")

    def test_a_parked_vehicle_is_not_a_threat(self):
        self.assertEqual(assess(100.0, [vehicle(station=90.0, speed_mps=0.0)], self.cfg).level, "clear")

    def test_a_vehicle_in_the_other_carriageway_is_ignored(self):
        self.assertEqual(assess(100.0, [vehicle(station=90.0, offset=70.0)], self.cfg).level, "clear")

    def test_a_vehicle_too_far_back_is_ignored(self):
        self.assertEqual(assess(100.0, [vehicle(station=0.0, speed_mps=1.0)], self.cfg).level, "clear")

    def test_a_vehicle_moving_away_ahead_is_ignored(self):
        self.assertEqual(assess(100.0, [vehicle(station=120.0, speed_mps=10.0)], self.cfg).level, "clear")

    def test_a_vehicle_that_passes_close_warns_whatever_its_heading(self):
        risk = assess(100.0, [vehicle(station=100.5, speed_mps=10.0)], self.cfg)
        self.assertEqual(risk.level, "danger")
        self.assertEqual(risk.reason, "close to you")

    def test_candidates_are_ordered_by_time(self):
        found = candidates(
            100.0,
            [vehicle(1, station=20.0, speed_mps=10.0), vehicle(2, station=90.0, speed_mps=5.0)],
            self.cfg,
        )
        self.assertEqual([v.track_id for _, _, v in found], [2, 1])


class SignalTest(unittest.TestCase):
    """Each signal has to be able to fire on its own."""

    def setUp(self):
        self.cfg = RiskConfig()

    def test_speeding_alone(self):
        # Ahead of the walker and pulling away, so only the speed signal applies.
        risk = assess(100.0, [vehicle(station=125.0, speed_mps=70 / 3.6)], self.cfg)
        self.assertEqual([s.name for s in risk.signals], ["speeding"])
        self.assertEqual(risk.level, "warn")

    def test_wrong_way_alone(self):
        risk = assess(100.0, [vehicle(station=160.0, speed_mps=-12.0, offset=5.0)], self.cfg)
        self.assertEqual(risk.reason, "wrong way")
        self.assertEqual(risk.level, "warn")

    def test_drifting_alone(self):
        risk = assess(100.0, [vehicle(station=70.0, offset=18.0, speed_mps=2.2, offset_mps=-0.6)], self.cfg)
        self.assertEqual(risk.reason, "drifting towards you")

    def test_no_lights_alone(self):
        risk = assess(100.0, [vehicle(station=70.0, speed_mps=2.2, unlit=True)], self.cfg, night=True)
        self.assertEqual(risk.reason, "no lights")

    def test_proximity_alone(self):
        risk = assess(100.0, [vehicle(station=108.0, speed_mps=2.2)], self.cfg)
        self.assertEqual(risk.reason, "close to you")

    def test_a_parked_car_is_not_a_proximity_threat(self):
        self.assertEqual(assess(100.0, [vehicle(station=104.0, speed_mps=0.0)], self.cfg).level, "clear")

    def test_the_worst_signal_wins(self):
        risk = assess(100.0, [vehicle(station=60.0, speed_mps=20.0)], self.cfg)
        names = [s.name for s in risk.signals]
        self.assertIn("conflict path", names)
        self.assertIn("speeding", names)
        self.assertEqual(risk.level, "danger")
        self.assertEqual(risk.reason, "conflict path")

    def test_the_message_says_why(self):
        risk = assess(100.0, [vehicle(station=125.0, speed_mps=70 / 3.6)], self.cfg)
        self.assertIn("speeding", risk.message)

    def test_the_alert_leads_with_the_vehicle_its_speed_and_the_limit(self):
        # The product is the speeding vehicle: which one, how fast, in what
        # limit, and how far from the person.
        risk = assess(100.0, [vehicle(station=125.0, speed_mps=70 / 3.6)], self.cfg)
        limit = f"{self.cfg.expected_speed_kmh:.0f} km/h zone"
        self.assertIn(f"Vehicle ", risk.message)
        self.assertIn("at 70 km/h", risk.message)
        self.assertIn(limit, risk.message)
        self.assertIn("25 m away", risk.message)
        self.assertLess(risk.message.index("70 km/h"), risk.message.index("m away"))
        self.assertEqual(risk.limit_kmh, round(self.cfg.expected_speed_kmh))


class RefreshTest(unittest.TestCase):
    def test_the_numbers_follow_the_vehicle_in_view(self):
        risk = Risk(level="danger", ttc_s=3.0, gap_m=26.0, vehicle_id=17, speed_kmh=35.0, message="raised")
        out = refresh(risk, 100.0, [vehicle(17, station=83.0, speed_mps=31.0 / 3.6)])
        self.assertAlmostEqual(out.gap_m, 17.0, places=1)
        self.assertAlmostEqual(out.speed_kmh, 31.0, places=1)
        self.assertEqual(out.ttc_s, round(17.0 / (31.0 / 3.6), 1))
        self.assertEqual(out.level, "danger")
        self.assertIn("17 m away", out.message)
        self.assertNotIn("26 m", out.message)

    def test_a_vehicle_that_has_gone_keeps_the_numbers_it_was_raised_with(self):
        risk = Risk(level="danger", ttc_s=2.0, gap_m=20.0, vehicle_id=17, speed_kmh=35.0, message="raised")
        self.assertEqual(refresh(risk, 100.0, []), risk)

    def test_a_vehicle_now_ahead_keeps_the_level_but_drops_the_countdown(self):
        risk = Risk(level="danger", ttc_s=2.0, gap_m=20.0, vehicle_id=17, speed_kmh=35.0, message="raised")
        out = refresh(risk, 100.0, [vehicle(17, station=110.0)])
        self.assertEqual(out.gap_m, -10.0)
        self.assertIsNone(out.ttc_s)

    def test_every_surface_gets_the_same_rounded_number(self):
        risk = assess(100.0, [vehicle(station=83.0, speed_mps=8.61)], RiskConfig())
        self.assertEqual(risk.ttc_s, round(risk.ttc_s, 1))
        self.assertEqual(risk.gap_m, round(risk.gap_m, 1))


class EscalationTest(unittest.TestCase):
    def test_a_new_level_is_logged(self):
        self.assertTrue(is_escalation("clear", "watch"))
        self.assertTrue(is_escalation("warn", "danger"))

    def test_repeats_and_recoveries_are_not(self):
        self.assertFalse(is_escalation("warn", "warn"))
        self.assertFalse(is_escalation("danger", "clear"))
        self.assertFalse(is_escalation("clear", "clear"))


class SpeedCeilingTest(unittest.TestCase):
    """A speed far above what the road carries is an error, not a vehicle."""

    def setUp(self):
        self.cfg = RiskConfig(expected_speed_kmh=45.0, speed_ceiling_ratio=2.0)

    def test_a_plausible_speed_passes(self):
        self.assertTrue(speed_is_plausible(vehicle(speed_mps=12.0), self.cfg))

    def test_a_box_jump_is_not_a_speed(self):
        self.assertFalse(speed_is_plausible(vehicle(speed_mps=38.0), self.cfg))   # 138 km/h

    def test_an_impossible_speed_raises_no_speed_signal(self):
        v = vehicle(track_id=7, station=60.0, speed_mps=38.0)
        names = [sig.name for sig in signals_for(100.0, v, self.cfg)]
        self.assertNotIn("speeding", names)
        self.assertNotIn("conflict path", names)

    def test_an_impossible_speed_is_shown_as_no_number(self):
        v = vehicle(track_id=7, station=8.0, speed_mps=38.0)
        risk = assess(12.0, [v], self.cfg)
        self.assertNotEqual(risk.level, "clear")
        self.assertIsNone(risk.speed_kmh)
        self.assertIsNone(risk.ttc_s)
        self.assertIn("speed unreadable", risk.message)
        self.assertNotIn("km/h", risk.message)


if __name__ == "__main__":
    unittest.main()
