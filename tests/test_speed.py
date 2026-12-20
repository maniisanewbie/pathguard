"""Speed: metres per second from a short window of positions."""
import unittest

from pathguard.speed import SpeedEstimator


class SpeedTest(unittest.TestCase):
    def test_constant_motion_is_recovered(self):
        est = SpeedEstimator(window_s=2.0)
        for i in range(11):
            est.add(i * 0.1, 10.0 * i * 0.1)      # 10 m/s
        self.assertAlmostEqual(est.speed(), 10.0, places=3)

    def test_nothing_is_claimed_from_one_sample(self):
        est = SpeedEstimator()
        est.add(0.0, 5.0)
        self.assertIsNone(est.speed())

    def test_nothing_is_claimed_without_time_spread(self):
        est = SpeedEstimator()
        for _ in range(10):
            est.add(1.0, 5.0)
        self.assertIsNone(est.speed())

    def test_a_stopped_vehicle_reads_zero(self):
        est = SpeedEstimator()
        for i in range(10):
            est.add(i * 0.1, 42.0)
        self.assertAlmostEqual(est.speed(), 0.0, places=3)

    def test_no_speed_until_a_track_has_real_time_behind_it(self):
        # 6 fps with a jittery box: half a second of samples is not a speed.
        est = SpeedEstimator()
        jitter = [0.0, 2.1, -1.4, 1.6]
        for i, j in enumerate(jitter):
            est.add(i / 6.0, 60.0 - 8.0 * i / 6.0 + j)
        self.assertIsNone(est.speed())
        for i in range(4, 12):
            est.add(i / 6.0, 60.0 - 8.0 * i / 6.0)
        self.assertAlmostEqual(est.speed(), -8.0, delta=1.5)

    def test_old_samples_leave_the_window(self):
        est = SpeedEstimator(window_s=1.0)
        for i in range(20):
            est.add(i * 0.1, 0.0)                 # stopped for 2 s
        for i in range(20, 30):
            est.add(i * 0.1, 20.0 * (i - 20) * 0.1)   # then 20 m/s
        self.assertAlmostEqual(est.speed(), 20.0, places=1)


if __name__ == "__main__":
    unittest.main()
