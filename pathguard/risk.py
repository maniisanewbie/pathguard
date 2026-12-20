"""Turning what the camera sees into one number a walker can act on.

A vehicle does not have to be on a collision path to be dangerous near a
pedestrian. The system therefore scores several signals and takes the worst of
them: a conflict path (the honest seconds-to-conflict number), closing faster
than the road expects, coming the wrong way, drifting towards the walker,
running without lights at night, or simply being close. Each signal names
itself, so the phone can say why it warned.
"""
from __future__ import annotations

from dataclasses import dataclass, field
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
    offset_mps: float = 0.0     # lateral speed, positive away from the axis
    unlit: bool = False         # no bright cluster in the box, measured on a dark frame
    class_name: str = "vehicle"  # the detector's own class, never a guess
    speed_known: bool = True     # False until there are enough fixes to measure it

    @property
    def speed_kmh(self) -> float:
        return self.speed_mps * 3.6


@dataclass(frozen=True)
class Signal:
    """One reason to warn, with the level it justifies on its own."""

    name: str
    level: str
    detail: str
    vehicle_id: int


@dataclass(frozen=True)
class Risk:
    level: str = "clear"
    ttc_s: Optional[float] = None
    gap_m: Optional[float] = None
    vehicle_id: Optional[int] = None
    speed_kmh: Optional[float] = None
    message: str = "No vehicle near you"
    signals: Tuple[Signal, ...] = ()
    limit_kmh: Optional[float] = None
    speed_is_estimate: bool = False

    @property
    def actionable(self) -> bool:
        return self.level != "clear"

    @property
    def reason(self) -> str:
        return self.signals[0].name if self.signals else ""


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
    """Vehicles that could reach the walker, nearest conflict first."""
    out: List[Tuple[float, float, Vehicle]] = []
    for v in vehicles:
        if not v.speed_known:
            continue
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


def _near(walker_station_m: float, v: Vehicle, cfg: RiskConfig) -> Optional[float]:
    """Distance to the walker if the vehicle is near them at all, else None."""
    gap = walker_station_m - v.station_m
    if abs(v.offset_m) > cfg.max_offset_m:
        return None
    if abs(gap) > cfg.max_gap_m:
        return None
    return gap


def speed_is_plausible(v: Vehicle, cfg: RiskConfig) -> bool:
    """Whether this measured speed can be true on this road.

    A track whose box jumps between frames can read far above anything the road
    carries. That is a measurement error, and the honest answer is no speed at
    all: the ceiling comes from the road's own expected speed rather than a
    constant, so a 30 km/h street and an 80 km/h highway each judge their own.
    """
    if cfg.expected_speed_kmh <= 0:
        return True
    return abs(v.speed_kmh) <= cfg.expected_speed_kmh * cfg.speed_ceiling_ratio


def signals_for(
    walker_station_m: float, v: Vehicle, cfg: RiskConfig, night: bool = False
) -> List[Signal]:
    """Every signal this one vehicle raises, strongest first."""
    found: List[Signal] = []
    gap = _near(walker_station_m, v, cfg)
    if gap is None:
        return found
    behind = gap > 0
    kmh = v.speed_kmh
    # Everything below that needs a speed needs a speed that can be true.
    plausible = speed_is_plausible(v, cfg)

    # 1. A conflict path: it will reach the walker, and here is how long.
    if plausible and behind and v.speed_mps > 0 and gap > cfg.min_gap_m:
        ttc = gap / v.speed_mps
        level = classify(ttc, cfg)
        if level != "clear":
            found.append(Signal("conflict path", level, f"{round(ttc, TTC_PLACES)} s", v.track_id))

    # 2. Closing faster than this road expects.
    if plausible and v.speed_mps > 0 and cfg.expected_speed_kmh > 0:
        ratio = kmh / cfg.expected_speed_kmh
        if ratio >= cfg.speeding_warn_ratio:
            found.append(Signal("speeding", "warn", f"{kmh:.0f} km/h in a {cfg.expected_speed_kmh:.0f} zone", v.track_id))
        elif ratio >= cfg.speeding_watch_ratio:
            found.append(Signal("speeding", "watch", f"{kmh:.0f} km/h in a {cfg.expected_speed_kmh:.0f} zone", v.track_id))

    # 3. Coming the wrong way along the road the walker is on.
    if plausible and v.speed_mps < -(cfg.min_speed_kmh / 3.6) and abs(v.offset_m) <= cfg.wrong_way_offset_m:
        level = "danger" if abs(gap) <= cfg.wrong_way_danger_m else "warn"
        found.append(Signal("wrong way", level, f"{abs(kmh):.0f} km/h against the flow", v.track_id))

    # 4. Drifting towards the walker's line.
    if plausible and abs(gap) <= cfg.drift_within_m and v.offset_mps * v.offset_m < 0:
        if abs(v.offset_mps) >= cfg.drift_mps:
            level = "warn" if abs(gap) <= cfg.drift_within_m / 2 else "watch"
            found.append(Signal("drifting towards you", level, f"{abs(v.offset_mps):.1f} m/s sideways", v.track_id))

    # 5. No lights on a dark frame.
    if night and v.unlit and abs(gap) <= cfg.unlit_within_m:
        found.append(Signal("no lights", "watch", "dark frame, no bright cluster", v.track_id))

    # 6. Simply close, whatever direction it is going - but only if it moves.
    moving = abs(v.speed_mps) >= cfg.min_speed_kmh / 3.6
    if moving and abs(gap) <= cfg.proximity_danger_m:
        found.append(Signal("close to you", "danger", f"{abs(gap):.0f} m away", v.track_id))
    elif moving and abs(gap) <= cfg.proximity_warn_m:
        found.append(Signal("close to you", "warn", f"{abs(gap):.0f} m away", v.track_id))

    found.sort(key=lambda s: RANK[s.level], reverse=True)
    return found


def _describe(v: Vehicle, gap: float, signal: Signal, cfg: Optional[RiskConfig]) -> Tuple[str, Optional[float]]:
    """The sentence a walker reads, and the speed it may quote.

    One builder for the live risk and for a held banner, so the number in the
    sentence and the number in the signal's detail are always this instant's.
    """
    away = f"{abs(gap):.0f} m away"
    detail = signal.detail.strip()
    # A detail that no longer holds at this instant is dropped, not quoted stale.
    tail = "" if not detail or detail == away else f" ({detail})"
    if abs(v.speed_kmh) < 0.5:
        # Held from a moment when it was moving, and it has stopped since: say
        # so, or the sentence reads "0 km/h ... danger" and looks wrong.
        tail = (tail[:-1] + ", stopped now)") if tail else " (stopped now)"
    if cfg is not None and not speed_is_plausible(v, cfg):
        return (
            f"Vehicle {v.track_id} {away} - {signal.name}{tail}; speed unreadable, so no countdown",
            None,
        )
    # A walker needs a magnitude and a direction in words, never a minus sign.
    direction = " against the flow" if v.speed_mps < 0 else ""
    speed = f"{abs(v.speed_kmh):.0f} km/h{direction}"
    if tail and tail.strip(" ()") in speed:
        tail = ""       # the sentence already says it; do not say it twice
    if cfg is not None and cfg.expected_speed_kmh > 0:
        # The alert is the vehicle: which one, how fast, against what limit, and
        # how far it is from the person. The signal that raised it follows.
        if signal.name == "speeding":
            tail = ""       # the sentence already gives the speed and the zone
        return (
            f"Vehicle {v.track_id} at {speed} in a {cfg.expected_speed_kmh:.0f} km/h zone, "
            f"{away} - {signal.name}{tail}",
            round(v.speed_kmh),
        )
    return (
        f"Vehicle {v.track_id} at {speed}, {away} - {signal.name}{tail}",
        round(v.speed_kmh),
    )


def assess(
    walker_station_m: float, vehicles: Iterable[Vehicle], cfg: RiskConfig, night: bool = False
) -> Risk:
    """Score the walker's exposure: the worst signal from the nearest vehicle."""
    best: Optional[Tuple[Signal, Vehicle, float, List[Signal]]] = None
    for v in vehicles:
        gap = _near(walker_station_m, v, cfg)
        if gap is None:
            continue
        found = signals_for(walker_station_m, v, cfg, night=night)
        for signal in found:
            if best is None or RANK[signal.level] > RANK[best[0].level]:
                best = (signal, v, gap, found)
    if best is None:
        return Risk()

    signal, v, gap, found = best
    plausible = speed_is_plausible(v, cfg)
    ttc = None
    if plausible and gap > cfg.min_gap_m and v.speed_mps > 0:
        ttc = round(gap / v.speed_mps, TTC_PLACES)
    message, speed_kmh = _describe(v, gap, signal, cfg)
    return Risk(
        level=signal.level,
        ttc_s=ttc,
        gap_m=round(gap, GAP_PLACES),
        vehicle_id=v.track_id,
        speed_kmh=speed_kmh,
        message=message,
        signals=tuple(found),
        limit_kmh=round(cfg.expected_speed_kmh, 0) if cfg.expected_speed_kmh > 0 else None,
    )


def assess_presence(
    walker_station_m: float, vehicles: Iterable[Vehicle], cfg: RiskConfig
) -> Risk:
    """Score a camera that cannot measure motion.

    A refreshing still gives one frame per refresh. Between frames there is no
    motion to measure, so there is no speed, no time-to-conflict and no speeding
    or wrong-way signal. What is left is honest: a vehicle is there, and here is
    how far away it is.
    """
    best = None
    for v in vehicles:
        gap = _near(walker_station_m, v, cfg)
        if gap is None:
            continue
        distance = abs(gap)
        if distance <= cfg.proximity_danger_m:
            signal = Signal("close to you", "danger", f"{distance:.0f} m away", v.track_id)
        elif distance <= cfg.proximity_warn_m:
            signal = Signal("close to you", "warn", f"{distance:.0f} m away", v.track_id)
        elif distance <= cfg.presence_watch_m:
            signal = Signal("vehicle near you", "watch", f"{distance:.0f} m away", v.track_id)
        else:
            continue
        if best is None or RANK[signal.level] > RANK[best[0].level] or (
            RANK[signal.level] == RANK[best[0].level] and distance < abs(best[2])
        ):
            best = (signal, v, gap)
    if best is None:
        return Risk(message="No vehicle in your stretch")
    signal, v, gap = best
    return Risk(
        level=signal.level,
        ttc_s=None,
        gap_m=round(gap, GAP_PLACES),
        vehicle_id=v.track_id,
        speed_kmh=None,
        message=f"Vehicle {v.track_id} about {abs(gap):.0f} m away - presence only, no speed",
        signals=(signal,),
    )


def refresh(risk: Risk, walker_station_m: float, vehicles: Iterable[Vehicle],
            cfg: Optional[RiskConfig] = None, night: bool = False) -> Risk:
    """Re-read a held alert against the vehicles of this instant.

    A held alert must not quote numbers from six seconds ago while the table
    beside it shows now. When the vehicle is still in view the numbers come
    from it; when it has gone, the alert keeps the numbers it was raised with.
    """
    if risk.vehicle_id is None:
        return risk
    for v in vehicles:
        if v.track_id != risk.vehicle_id:
            continue
        gap = walker_station_m - v.station_m
        plausible = True if cfg is None else speed_is_plausible(v, cfg)
        ttc = None
        if plausible and gap > 0 and v.speed_mps > 0:
            ttc = round(gap / v.speed_mps, TTC_PLACES)
        # The reason stays; every number in it is this instant's number.
        signals = list(risk.signals)
        message = risk.message
        speed_kmh = risk.speed_kmh
        if signals:
            if cfg is not None:
                fresh = {sig.name: sig for sig in signals_for(walker_station_m, v, cfg, night=night)}
                # The reason stays even when the signal no longer fires; its
                # detail is this instant's, or nothing at all.
                held = fresh.get(signals[0].name)
                detail = held.detail if held is not None else ""
                signals[0] = Signal(signals[0].name, signals[0].level, detail, v.track_id)
        reason = signals[0] if signals else Signal(risk.reason, risk.level, "", v.track_id)
        message, speed_kmh = _describe(v, gap, reason, cfg)
        return Risk(
            level=risk.level,
            ttc_s=ttc,
            gap_m=round(gap, GAP_PLACES),
            vehicle_id=v.track_id,
            speed_kmh=speed_kmh,
            message=message,
            signals=tuple(signals),
        )
    return risk


def is_escalation(previous_level: str, level: str) -> bool:
    """True when an alert should be raised: a new non-clear level."""
    return level != "clear" and level != previous_level
