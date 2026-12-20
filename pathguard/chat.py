"""Answer, in words, the questions the console and the phone page answer on screen.

The bot is the delivery; the pages stay as the operator view and as what the
recorded demo shows. Both read the same snapshot, so an answer in chat and the
screen cannot disagree: this module reads the snapshot the pages already have
and turns it into a short message. It computes nothing of its own, and it sends
nothing - delivery lives in `pathguard/notify.py`, behind the same off-by-default
switch.

Two audiences:

- **walker**: where am I, how far to the crossing, which camera is watching me,
  what is coming, what just fired.
- **operator**: what the junction is doing, which cameras are active, what the
  vehicles in view are, what the last alerts were.

Anything it cannot answer gets the list of what it can, rather than a guess.
"""
from __future__ import annotations

from typing import Dict, List, Optional

WALKER = "walker"
OPERATOR = "operator"

HELP_WALKER = (
    "I can tell you where you are, how far the crossing is, which camera is "
    "watching you, what vehicles are near, and the last alerts."
)
HELP_OPERATOR = (
    "I can tell you what the junction is doing, which cameras are active, what "
    "vehicles are in view, and the last alerts."
)


def _level(snapshot: Dict[str, object]) -> str:
    return str((snapshot.get("risk") or {}).get("level", "clear"))


def _risk(snapshot: Dict[str, object]) -> Dict[str, object]:
    return snapshot.get("risk") or {}


def _walker(snapshot: Dict[str, object]) -> Dict[str, object]:
    return snapshot.get("walker") or {}


def _camera(snapshot: Dict[str, object]) -> Dict[str, object]:
    return snapshot.get("camera") or {}


def _vehicles(snapshot: Dict[str, object]) -> List[Dict[str, object]]:
    return list(snapshot.get("vehicles") or [])


def _alerts(snapshot: Dict[str, object]) -> List[Dict[str, object]]:
    return list(snapshot.get("alerts") or [])


def _metres(value: object) -> str:
    try:
        return f"{abs(float(value)):.0f} m"
    except (TypeError, ValueError):
        return "an unknown distance"


def _state(snapshot: Dict[str, object]) -> str:
    level = _level(snapshot)
    sentence = str(_risk(snapshot).get("message") or "").strip().rstrip(".")
    if not sentence:
        return level.upper() + "." if level != "clear" else "Clear."
    head = "Clear" if level == "clear" else level.upper()
    return f"{head}. {sentence}."


def _vehicle_line(row: Dict[str, object], measured: bool = True) -> str:
    ident = row.get("id")
    gap = row.get("gap_m")
    if gap is None:
        where = "an unknown distance away"
    elif float(gap) <= 0:
        where = "level with you or just past"
    else:
        where = f"{_metres(gap)} away"
    if not measured or row.get("speed_kmh") is None:
        return f"#{ident} {where} (presence only, no speed)"
    return f"#{ident} at {abs(float(row['speed_kmh'])):.0f} km/h, {where}"


# -- walker ------------------------------------------------------------
def _where(snapshot: Dict[str, object]) -> str:
    walker = _walker(snapshot)
    station = walker.get("station_m")
    state = str(walker.get("state", "walking"))
    if station is None:
        return "I do not have your position along the route yet."
    return f"You are {float(station):.0f} m along the route, {state}."


def _crossing(snapshot: Dict[str, object]) -> str:
    distance = _walker(snapshot).get("distance_to_crossing_m")
    if distance is None:
        return "I do not have the distance to the crossing yet."
    if float(distance) <= 0:
        return "You are at the crossing."
    return f"The crossing is {_metres(distance)} ahead."


def _watching(snapshot: Dict[str, object]) -> str:
    cam = _camera(snapshot)
    if not cam:
        return "No camera is watching this stretch."
    mode = str(cam.get("mode", ""))
    if mode == "measured":
        return f"{cam.get('id')} {cam.get('name')} is watching you - measured, so speeds and a countdown are real."
    return f"{cam.get('id')} {cam.get('name')} is watching you - presence only, so distance and no countdown."


def _coming(snapshot: Dict[str, object]) -> str:
    vehicles = _vehicles(snapshot)
    measured = str(_camera(snapshot).get("mode", "")) != "presence"
    moving = [v for v in vehicles if v.get("moving")]
    if not vehicles:
        return "No vehicle in your stretch right now."
    if not moving:
        return f"{len(vehicles)} vehicles in view, none of them moving."
    lines = "; ".join(_vehicle_line(v, measured) for v in moving[:3])
    return f"{len(moving)} moving of {len(vehicles)} in view: {lines}."


def _last_alerts(snapshot: Dict[str, object], count: int = 3) -> str:
    alerts = _alerts(snapshot)
    if not alerts:
        return "No alerts yet in this run."
    rows = alerts[-count:]
    lines = "; ".join(
        f"{str(a.get('level', '')).upper()} on {a.get('camera')} - {a.get('message') or a.get('reason')}"
        for a in rows
    )
    return f"Last {len(rows)}: {lines}."


# -- operator ----------------------------------------------------------
def _junction(snapshot: Dict[str, object]) -> str:
    vehicles = _vehicles(snapshot)
    moving = [v for v in vehicles if v.get("moving")]
    cam = _camera(snapshot)
    fps = snapshot.get("fps")
    speed = f"{float(fps):.1f} fps" if fps else "unknown fps"
    return (
        f"{_state(snapshot)} {len(vehicles)} in view, {len(moving)} moving, "
        f"{speed}, camera {cam.get('id')} active."
    )


def _cameras(snapshot: Dict[str, object]) -> str:
    rows = list(snapshot.get("cameras") or [])
    if not rows:
        return "No cameras configured."
    parts = []
    for row in rows:
        flag = "active" if row.get("active") else "idle"
        parts.append(f"{row.get('id')} {row.get('mode')} {flag}, {row.get('vehicles', 0)} in view")
    return "; ".join(parts) + "."


def _vehicles_table(snapshot: Dict[str, object]) -> str:
    vehicles = _vehicles(snapshot)
    if not vehicles:
        return "No vehicles in view."
    measured = str(_camera(snapshot).get("mode", "")) != "presence"
    return "; ".join(_vehicle_line(v, measured) for v in vehicles[:5]) + "."


ROUTES = (
    (WALKER, ("where", "position", "along"), _where),
    (WALKER, ("crossing", "far"), _crossing),
    (WALKER, ("camera", "watching"), _watching),
    (WALKER, ("vehicle", "coming", "traffic", "near"), _coming),
    (WALKER, ("alert", "warning", "fired", "risk", "danger"), _last_alerts),
    (WALKER, ("status", "now", "doing"), _state),
    (OPERATOR, ("junction", "doing", "status", "now"), _junction),
    (OPERATOR, ("camera", "active"), _cameras),
    (OPERATOR, ("vehicle", "view", "traffic"), _vehicles_table),
    (OPERATOR, ("alert", "fired", "today", "history"), _last_alerts),
)


def _hits(words: set, keywords) -> bool:
    """A keyword matches the word or its plural: 'alert' answers 'alerts'."""
    for keyword in keywords:
        if keyword in words or f"{keyword}s" in words:
            return True
    return False


def answer(text: str, snapshot: Dict[str, object], audience: str = WALKER) -> str:
    """Answer one question from the snapshot the pages are showing."""
    words = {w.strip(".,?!").lower() for w in (text or "").split()}
    audience = OPERATOR if audience == OPERATOR else WALKER
    for who, keywords, handler in ROUTES:
        if who != audience:
            continue
        if _hits(words, keywords):
            reply = handler(snapshot)
            return reply if isinstance(reply, str) else reply[0]
    return HELP_OPERATOR if audience == OPERATOR else HELP_WALKER
