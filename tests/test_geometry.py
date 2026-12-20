"""Geometry: image points to metres along the road, and back again."""
import unittest

from pathguard.geometry import RoadAxis, in_region, station_to_latlon


class RoadAxisTest(unittest.TestCase):
    def setUp(self):
        # A straight 200 px line from the top of the frame to the bottom,
        # surveyed as 100 m of road.
        self.road = RoadAxis([[100, 0], [100, 200]], stations=[0, 100])

    def test_midpoint_is_half_way_along(self):
        station, offset = self.road.project(100, 100)
        self.assertAlmostEqual(station, 50.0, places=3)
        self.assertAlmostEqual(offset, 0.0, places=3)

    def test_offset_grows_away_from_the_line(self):
        near = self.road.project(110, 50)[1]
        far = self.road.project(130, 50)[1]
        self.assertGreater(abs(far), abs(near))
        self.assertGreater(abs(far), 0)

    def test_point_at_inverts_project(self):
        for station in (0, 12.5, 50, 87.5, 100):
            x, y = self.road.point_at(station)
            back, _ = self.road.project(x, y)
            self.assertAlmostEqual(back, station, places=2)

    def test_uneven_stations_are_respected(self):
        # Two segments of equal pixel length, but 10 m and 90 m of road.
        road = RoadAxis([[0, 0], [0, 100], [0, 200]], stations=[0, 10, 100])
        self.assertAlmostEqual(road.project(0, 100)[0], 10.0, places=3)
        self.assertAlmostEqual(road.project(0, 150)[0], 55.0, places=3)

    def test_projection_clamps_to_the_ends(self):
        self.assertAlmostEqual(self.road.project(100, -50)[0], 0.0, places=3)
        self.assertAlmostEqual(self.road.project(100, 260)[0], 100.0, places=3)

    def test_station_range(self):
        self.assertEqual(self.road.station_range, (0.0, 100.0))

    def test_in_region(self):
        self.assertTrue(in_region((10, 10), (0, 0, 20, 20)))
        self.assertFalse(in_region((25, 10), (0, 0, 20, 20)))


class MapTest(unittest.TestCase):
    def test_walking_north_raises_latitude(self):
        lat, lon = station_to_latlon(100, 0, 47.0, -122.0, bearing_deg=0.0)
        self.assertGreater(lat, 47.0)
        self.assertAlmostEqual(lat, 47.0 + 100 / 111320.0, places=6)
        self.assertAlmostEqual(lon, -122.0, places=6)

    def test_bearing_turns_the_step(self):
        lat_east, lon_east = station_to_latlon(100, 0, 47.0, -122.0, bearing_deg=90.0)
        self.assertAlmostEqual(lat_east, 47.0, places=6)
        self.assertGreater(lon_east, -122.0)

    def test_no_movement_at_the_reference_station(self):
        lat, lon = station_to_latlon(236, 236, 47.58, -122.14, bearing_deg=200.0)
        self.assertAlmostEqual(lat, 47.58, places=9)
        self.assertAlmostEqual(lon, -122.14, places=9)


if __name__ == "__main__":
    unittest.main()
