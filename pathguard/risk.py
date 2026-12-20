"""Turning vehicle positions into one number a walker can act on.

The number is seconds until a vehicle reaches the walker, and it is the only
thing the phone page shows large. Everything else - speed, distance, level -
is detail around it.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, List, Optional, Tuple

from .config import RiskConfig

TTC_PLACES = 1
GAP_PLACES = 1

LEVELS: Tuple[str, ...] = ("clear", "watch", "warn", "danger")
RANK = {level: i for i, level in enumerate(LEVELS)}


@dataclass(frozen=True)
class Vehicle:
    """One tracked vehicle, in road coordinates."""

    track_id: int
    station_m: float
    offset_m: float
    speed_mps: float
    box: Tuple[float, float, float, float]
    seen_at: float

    @property
    def speed_kmh(self) -> float:
        return self.speed_mps * 3.6


@dataclass(frozen=True)
class Risk:
    level: str = "clear"
    ttc_s: Optional[float] = None
    gap_m: Optional[float] = None
    vehicle_id: Optional[int] = None
    speed_kmh: Optional[float] = None
    message: str = "No vehicle on a conflict path"

    @property
    def actionable(self) -> bool:
        return self.level != "clear"


def classify(ttc_s: float, cfg: RiskConfig) -> str:
    """Map seconds-to-conflict onto a level."""
    if ttc_s <= cfg.danger_s:
        return "danger"
    if ttc_s <= cfg.warn_s:
        return "warn"
    if ttc_s <= cfg.watch_s:
        return "watch"
    return "clear"


def candidates(
    walker_station_m: float, vehicles: Iterable[Vehicle], cfg: RiskConfig
) -> List[Tuple[float, float, Vehicle]]:
    """Vehicles that could reach the walker, nearest conflict first.

    A vehicle counts when it is behind the walker (so it can reach them),
    close enough to matter, in the same part of the carriageway, and actually
    moving. Parked cars and the opposite carriageway are filtered out here
    rather than in the scoring, so the console can show what was rejected.
    """
    out: List[Tuple[float, float, Vehicle]] = []
    for v in vehicles:
        if v.speed_mps < cfg.min_speed_kmh / 3.6:
            continue
        if abs(v.offset_m) > cfg.max_offset_m:
            continue
        gap = walker_station_m - v.station_m
        if gap < cfg.min_gap_m or gap > cfg.max_gap_m:
            continue
        out.append((gap / v.speed_mps, gap, v))
    out.sort(key=lambda item: item[0])
    return out


def assess(walker_station_m: float, vehicles: Iterable[Vehicle], cfg: RiskConfig) -> Risk:
    """Score the walker's exposure to the vehicles currently in view."""
    found = candidates(walker_station_m, vehicles, cfg)
    if not found:
        return Risk()
    ttc, gap, v = found[0]
    ttc, gap = round(ttc, TTC_PLACES), round(gap, GAP_PLACES)
    level = classify(ttc, cfg)
    if level == "clear":
        return Risk(
            level="clear",
            ttc_s=ttc,
            gap_m=gap,
            vehicle_id=v.track_id,
            speed_kmh=v.speed_kmh,
            message=f"Vehicle {v.track_id} at {gap:.0f} m, no conflict",
        )
    return Risk(
        level=level,
        ttc_s=ttc,
        gap_m=gap,
        vehicle_id=v.track_id,
        speed_kmh=v.speed_kmh,
        message=f"Vehicle {v.track_id} at {v.speed_kmh:.0f} km/h, {gap:.0f} m behind",
    )


def refresh(risk: Risk, walker_station_m: float, vehicles: Iterable[Vehicle]) -> Risk:
    """Re-read a risk against the vehicles of this instant.

    A held alert must not quote numbers from six seconds ago while the table
    beside it shows now. When the vehicle is still in view and still behind the
    walker, the numbers come from it; when it has gone, the alert keeps the
    numbers it was raised with and says so.
    """
    if risk.vehicle_id is None:
        return risk
    for v in vehicles:
        if v.track_id != risk.vehicle_id:
            continue
        gap = walker_station_m - v.station_m
        if gap <= 0 or v.speed_mps <= 0:
            return risk
        return Risk(
            level=risk.level,
            ttc_s=round(gap / v.speed_mps, TTC_PLACES),
            gap_m=round(gap, GAP_PLACES),
            vehicle_id=v.track_id,
            speed_kmh=v.speed_kmh,
            message=f"Vehicle {v.track_id} at {v.speed_kmh:.0f} km/h, {gap:.0f} m behind",
        )
    return risk


def is_escalation(previous_level: str, level: str) -> bool:
    """True when an alert should be raised: a new non-clear level."""
    return level != "clear" and level != previous_level
