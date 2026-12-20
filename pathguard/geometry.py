"""Road geometry: one polyline, measured in metres, plus the local map maths.

A full homography needs four surveyed points and a flat road. A 1-D road axis
needs a handful of points along the carriageway and survives the fisheye edges
of a traffic camera, which is why it is what the station numbers here rest on.
"""
from __future__ import annotations

import math
from typing import Optional, Sequence, Tuple

import numpy as np

METRES_PER_DEGREE_LAT = 111_320.0


class RoadAxis:
    """A polyline along the carriageway, measured in metres from station 0.

    Image points project onto the polyline; the fraction along it, scaled by
    the surveyed stations, gives a station in metres. The perpendicular
    distance is the offset, positive to the left of travel, which lets callers
    reject a vehicle in the opposite carriageway.
    """

    def __init__(
        self,
        points: Sequence[Sequence[float]],
        stations: Optional[Sequence[float]] = None,
        total_metres: float = 0.0,
    ) -> None:
        self.points = np.asarray(points, dtype=np.float64)
        if len(self.points) < 2:
            raise ValueError("road axis needs at least two points")
        if stations is not None:
            if len(stations) != len(self.points):
                raise ValueError("stations must have one entry per point")
            self.stations: Optional[np.ndarray] = np.asarray(stations, dtype=np.float64)
            self.total_metres = float(self.stations[-1])
        else:
            self.stations = None
            self.total_metres = float(total_metres)
        seg = np.diff(self.points, axis=0)
        self.seg_len = np.linalg.norm(seg, axis=1)
        self.cum = np.concatenate([[0.0], np.cumsum(self.seg_len)])
        self.length_px = float(self.cum[-1])
        self.metres_per_px = self.total_metres / max(self.length_px, 1e-6)

    # -- image <-> station ---------------------------------------------
    def project(self, x: float, y: float) -> Tuple[float, float]:
        """Return (station_m, offset_m) for an image point."""
        p = np.array([x, y], dtype=np.float64)
        best = (1e18, 0.0, 0.0)
        best_i = 0
        for i in range(len(self.points) - 1):
            a, b = self.points[i], self.points[i + 1]
            ab = b - a
            denom = float(ab @ ab) or 1e-9
            t = float(np.clip((p - a) @ ab / denom, 0.0, 1.0))
            d = float(np.linalg.norm(p - (a + t * ab)))
            if d < best[0]:
                cross = float(ab[0] * (p - a)[1] - ab[1] * (p - a)[0])
                best = (d, self.cum[i] + t * self.seg_len[i], d if cross > 0 else -d)
                best_i = i
        _, along_px, offset_px = best
        if self.stations is not None:
            i = best_i
            span = max(self.seg_len[i], 1e-9)
            t = (along_px - self.cum[i]) / span
            station = self.stations[i] + t * (self.stations[i + 1] - self.stations[i])
            per_px = (self.stations[i + 1] - self.stations[i]) / span
            return float(station), float(offset_px * per_px)
        return float(along_px * self.metres_per_px), float(offset_px * self.metres_per_px)

    def point_at(self, station_m: float) -> Tuple[float, float]:
        """Inverse of project(), for drawing the walker and the crossing."""
        if self.stations is not None:
            station_m = float(np.clip(station_m, self.stations[0], self.stations[-1]))
            i = int(np.searchsorted(self.stations, station_m, side="right") - 1)
            i = max(0, min(i, len(self.stations) - 2))
            span = max(self.stations[i + 1] - self.stations[i], 1e-9)
            t = (station_m - self.stations[i]) / span
        else:
            target = np.clip(station_m / max(self.total_metres, 1e-9), 0.0, 1.0) * self.length_px
            i = int(np.searchsorted(self.cum, target, side="right") - 1)
            i = max(0, min(i, len(self.points) - 2))
            t = (target - self.cum[i]) / max(self.seg_len[i], 1e-9)
        p = self.points[i] + t * (self.points[i + 1] - self.points[i])
        return float(p[0]), float(p[1])

    @property
    def station_range(self) -> Tuple[float, float]:
        if self.stations is None:
            return 0.0, self.total_metres
        return float(self.stations[0]), float(self.stations[-1])


def in_region(point: Tuple[float, float], region: Tuple[int, int, int, int]) -> bool:
    """True when a ground point falls inside (x, y, w, h)."""
    px, py = point
    rx, ry, rw, rh = region
    return rx <= px < rx + rw and ry <= py < ry + rh


def station_to_latlon(
    station_m: float,
    ref_station_m: float,
    cam_lat: float,
    cam_lon: float,
    bearing_deg: float,
) -> Tuple[float, float]:
    """Approximate map coordinates a distance along the road from the camera.

    A local flat-earth step along the road bearing. Good to a few metres over
    the couple of hundred metres a walker covers, which is all the phone page
    needs; it is not a substitute for a real GPS fix.
    """
    d = station_m - ref_station_m
    rad = math.radians(bearing_deg)
    lat = cam_lat + (d * math.cos(rad)) / METRES_PER_DEGREE_LAT
    lon = cam_lon + (d * math.sin(rad)) / (
        METRES_PER_DEGREE_LAT * math.cos(math.radians(cam_lat))
    )
    return lat, lon


def latlon_to_station(
    lat: float,
    lon: float,
    ref_station_m: float,
    cam_lat: float,
    cam_lon: float,
    bearing_deg: float,
) -> Tuple[float, float]:
    """Where a map point falls on the road axis: (station, distance from the axis).

    The inverse of `station_to_latlon`, in the same local flat-earth frame: the
    along-axis component gives the station, the cross-axis component is how far
    the point is from the road. Nothing is snapped; a point far from the axis
    comes back with a large distance and the caller decides what to say.
    """
    rad = math.radians(bearing_deg)
    north = (lat - cam_lat) * METRES_PER_DEGREE_LAT
    east = (lon - cam_lon) * METRES_PER_DEGREE_LAT * math.cos(math.radians(cam_lat))
    along = north * math.cos(rad) + east * math.sin(rad)
    across = -north * math.sin(rad) + east * math.cos(rad)
    return ref_station_m + along, abs(across)
