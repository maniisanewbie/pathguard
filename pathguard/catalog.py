"""A catalog of real public traffic cameras, and the honest status of each.

The two calibrated demo cameras live in the config. This is the layer around
them: a file fetched from a transport authority, one entry per camera with its
coordinates and a fetchable image, plus our demo cameras so the demo still runs
offline. The location path uses it to find a camera that covers a shared pin, and
the chat uses it to answer which cameras are near the walker.

Nothing here claims a camera is watching. A camera is watching when its worker
has produced a frame; until then it is `unreachable` or `not adopted`, and both
the console and the chat say so.
"""
from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple


@dataclass(frozen=True)
class Entry:
    id: str
    name: str
    lat: float
    lon: float
    url: str = ""
    kind: str = "still"          # "still" | "stream" | "file"
    poll_s: float = 30.0
    path: str = ""
    note: str = ""


def metres_between(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    lat1, lon1, lat2, lon2 = map(math.radians, (lat1, lon1, lat2, lon2))
    h = math.sin((lat2 - lat1) / 2) ** 2 + math.cos(lat1) * math.cos(lat2) * math.sin((lon2 - lon1) / 2) ** 2
    return 2 * 6_371_000 * math.asin(math.sqrt(h))


class Catalog:
    """The camera list, with the source it came from and its licence."""

    def __init__(self, entries: List[Entry], meta: Optional[Dict[str, object]] = None) -> None:
        self.entries = entries
        self.meta = meta or {}

    @classmethod
    def load(cls, path: str) -> "Catalog":
        if not path or not os.path.exists(path):
            return cls([])
        with open(path, "r", encoding="utf-8") as fh:
            raw = json.load(fh)
        entries = [
            Entry(
                id=str(c["id"]), name=str(c.get("name", c["id"])),
                lat=float(c["lat"]), lon=float(c["lon"]),
                url=str(c.get("url", "")), kind=str(c.get("kind", "still")),
                poll_s=float(c.get("poll_s", 30.0)), path=str(c.get("path", "")),
                note=str(c.get("note", "")),
            )
            for c in raw.get("cameras", [])
        ]
        return cls(entries, {k: v for k, v in raw.items() if k != "cameras"})

    def __len__(self) -> int:
        return len(self.entries)

    def get(self, camera_id: str) -> Optional[Entry]:
        for entry in self.entries:
            if entry.id == camera_id:
                return entry
        return None

    def nearest(self, lat: float, lon: float, kinds: Tuple[str, ...] = ("still", "stream")) -> Optional[Tuple[Entry, float]]:
        best: Optional[Tuple[Entry, float]] = None
        for entry in self.entries:
            if entry.kind not in kinds:
                continue
            distance = metres_between(lat, lon, entry.lat, entry.lon)
            if best is None or distance < best[1]:
                best = (entry, distance)
        return best

    def near(self, lat: float, lon: float, limit: int = 6) -> List[Tuple[Entry, float]]:
        ranked = sorted(
            ((e, metres_between(lat, lon, e.lat, e.lon)) for e in self.entries),
            key=lambda pair: pair[1],
        )
        return ranked[:limit]
