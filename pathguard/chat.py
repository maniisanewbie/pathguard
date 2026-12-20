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

import json
import os
import time
import urllib.request
from typing import Callable, Dict, List, Optional

from .config import ChatConfig

WALKER = "walker"
OPERATOR = "operator"

OPENAI_CHAT = "https://api.openai.com/v1/chat/completions"
MAX_QUESTION_CHARS = 300
SYSTEM_PROMPT = (
    "You answer one question about a pedestrian road-safety system, using only the "
    "facts provided. Two sentences at most, plain text, no lists and no markdown. "
    "Never invent a number, a vehicle or an alert that is not in the facts. If the "
    "question names a vehicle that is not in the facts, say it is not in view and "
    "name the ones that are. If the facts cannot answer the question, say what you "
    "can see and stop."
)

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


def _uncalibrated(snapshot: Dict[str, object]) -> bool:
    """True when the camera watching has no metre scale on our corridor."""
    return bool(_camera(snapshot).get("uncalibrated"))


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
    if _uncalibrated(snapshot):
        return ("I do not have your position in metres: the camera watching that point "
                "is not calibrated to this route.")
    walker = _walker(snapshot)
    station = walker.get("station_m")
    state = str(walker.get("state", "walking"))
    if station is None:
        return "I do not have your position along the route yet."
    return f"You are {float(station):.0f} m along the route, {state}."


def _crossing(snapshot: Dict[str, object]) -> str:
    if _uncalibrated(snapshot):
        return ("I cannot say how far the crossing is: the camera watching that point "
                "is not calibrated to this route.")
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
    head = f"{cam.get('id')} {cam.get('name')} covers the stretch of road you are on"
    if cam.get("speed_is_estimate"):
        # Measured means calibrated, and this camera is not: say what it is.
        return (head + " - it is a recording of a live camera, and it is not calibrated, so the "
                       "speeds it gives are estimates. It sees the road there, not you."
                if cam.get("recorded") else
                head + " - it is not calibrated, so the speeds it gives are estimates. "
                       "It sees the road there, not you.")
    if mode == "measured":
        return head + " - measured, so speeds and a countdown are real. It sees the road there, not you."
    return head + " - presence only, so distance and no countdown. It sees the road there, not you."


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


def _can_you_see_me(snapshot: Dict[str, object]) -> str:
    cam = _camera(snapshot)
    return (f"No. {cam.get('id')} covers the road at your position, not you: it is a fixed public "
            f"camera aimed at the carriageway, and nothing here identifies a person or follows one "
            f"from camera to camera.")


def _catalog(snapshot: Dict[str, object]) -> Dict[str, object]:
    return snapshot.get("catalog") or {}


def _nearby_cameras(snapshot: Dict[str, object]) -> str:
    catalog = _catalog(snapshot)
    rows = catalog.get("cameras") or []
    if not rows:
        return "No camera catalog is loaded in this build."
    parts = [
        f"{r.get('id')} {r.get('name')}, {r.get('distance_m')} m, {r.get('status')}"
        for r in rows[:3]
    ]
    return (f"{catalog.get('count', len(rows))} cameras in the catalog; nearest: "
            + "; ".join(parts) + ".")


def _nearest_camera(snapshot: Dict[str, object]) -> str:
    rows = (_catalog(snapshot).get("cameras") or [])
    if not rows:
        return "No camera catalog is loaded in this build."
    row = rows[0]
    return (f"The nearest camera is {row.get('id')} {row.get('name')}, "
            f"{row.get('distance_m')} m away, {row.get('status')}.")


def _named_camera(snapshot: Dict[str, object], text: str) -> Optional[str]:
    """An answer about a camera the question names, or None if it names none."""
    lowered = (text or "").lower()
    rows = (_catalog(snapshot).get("cameras") or [])
    for row in rows:
        ident = str(row.get("id", "")).lower()
        if ident and ident in lowered:
            return (f"{row.get('id')} {row.get('name')} is {row.get('distance_m')} m away, "
                    f"{row.get('status')}.")
    import re
    match = re.search(r"camera\s+([a-z0-9.\-]{3,})", lowered)
    if match and match.group(1) not in ("is", "watching", "near", "me", "the"):
        return f"I do not have a camera called {match.group(1)}."
    return None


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


def _asked_vehicle(text: str) -> Optional[int]:
    """The vehicle id a question is about, if it names one: '#23', 'vehicle 23'."""
    import re

    lowered = (text or "").lower()
    match = re.search(r"#\s*(\d{1,4})\b", lowered) or re.search(
        r"\b(?:vehicle|veh|car|bike|scooter|truck|bus)\s*#?\s*(\d{1,4})\b", lowered
    )
    return int(match.group(1)) if match else None


def _one_vehicle(snapshot: Dict[str, object], ident: int) -> str:
    measured = str(_camera(snapshot).get("mode", "")) != "presence"
    rows = [v for v in _vehicles(snapshot) if int(v.get("id", -1)) == ident]
    if not rows:
        others = ", ".join(f"#{v.get('id')}" for v in _vehicles(snapshot)[:5]) or "none"
        return f"Vehicle {ident} is not in view right now. In view: {others}."
    row = rows[0]
    if not measured or row.get("speed_kmh") is None:
        return f"Vehicle {ident} is in view, {_metres(row.get('gap_m'))} away. Presence only, so no speed."
    offset = row.get("offset_m")
    side = "" if offset is None else f", {_metres(offset)} off the road axis"
    return f"Vehicle {ident} is in view at {abs(float(row['speed_kmh'])):.0f} km/h, {_metres(row.get('gap_m'))} away{side}."


def _speeding(snapshot: Dict[str, object]) -> str:
    """Which vehicles are over the limit, and what that means when none are."""
    limit = _risk(snapshot).get("limit_kmh")
    vehicles = _vehicles(snapshot)
    est = bool(_camera(snapshot).get("speed_is_estimate"))
    if limit is None:
        return "I do not have a speed limit for this camera, so I will not call anything speeding."
    tag = " (estimated)" if est else ""
    over = [v for v in vehicles if v.get("speed_kmh") is not None and abs(float(v["speed_kmh"])) > float(limit)]
    if over:
        rows = ", ".join(f"vehicle {v['id']} at about {abs(float(v['speed_kmh'])):.0f} km/h{tag}"
                         for v in over[:4])
        return (f"Over the {float(limit):.0f} km/h limit right now: {rows}. "
                f"That is what raises the speeding alert.")
    fastest = max((abs(float(v["speed_kmh"])) for v in vehicles if v.get("speed_kmh") is not None), default=None)
    if fastest is None:
        return (f"No vehicle in view is being tracked fast enough to read a speed. The limit here is "
                f"{float(limit):.0f} km/h, and nothing has been reported above it.")
    return (f"Nothing in view is over the {float(limit):.0f} km/h limit. The fastest tracked vehicle is "
            f"about {fastest:.0f} km/h{tag}, so no speeding alert has fired in this footage.")



def _typed(snapshot: Dict[str, object]) -> List[Dict[str, object]]:
    return [v for v in _vehicles(snapshot) if v.get("type")]


def _types(snapshot: Dict[str, object]) -> str:
    """What kinds of vehicle are in view, from the detector's own classes."""
    rows = _typed(snapshot)
    if not rows:
        return "No vehicle is in view right now, so I have no types to report."
    counted: Dict[str, int] = {}
    for row in rows:
        counted[str(row["type"])] = counted.get(str(row["type"]), 0) + 1
    parts = ", ".join(f"{n} {kind}" + ("s" if n > 1 and not kind.endswith("s") else "")
                      for kind, n in sorted(counted.items()))
    est = " (estimated)" if _camera(snapshot).get("speed_is_estimate") else ""
    speeds = ", ".join(
        f"#{row['id']} {row['type']} about {abs(float(row['speed_kmh'])):.0f} km/h{est}"
        for row in rows[:5] if row.get("speed_kmh") is not None)
    return (f"In view: {parts}. " + (f"{speeds}. " if speeds else "")
            + "Types come from the detector's own classes, so a car is reported as a car even "
              "when it might be an auto-rickshaw.")


def _how_many(snapshot: Dict[str, object], word: str) -> Optional[str]:
    """How many of one kind are in view, when the question names a kind."""
    rows = _typed(snapshot)
    wanted = {"two-wheelers": "two-wheeler", "two-wheeler": "two-wheeler",
              "bikes": "two-wheeler", "bike": "two-wheeler", "motorcycle": "two-wheeler",
              "motorcycles": "two-wheeler", "cars": "car", "car": "car",
              "trucks": "truck", "truck": "truck", "lorries": "truck", "lorry": "truck",
              "buses": "bus", "bus": "bus"}.get(word)
    if wanted is None:
        return None
    same = [row for row in rows if str(row.get("type")) == wanted]
    if not same:
        return f"No {wanted} in view right now."
    est = " (estimated)" if _camera(snapshot).get("speed_is_estimate") else ""
    speeds = ", ".join(f"#{row['id']} about {abs(float(row['speed_kmh'])):.0f} km/h{est}"
                       for row in same if row.get("speed_kmh") is not None)
    return (f"{len(same)} {wanted}{'s' if len(same) > 1 and not wanted.endswith('s') else ''} in view"
            + (f": {speeds}." if speeds else "."))


ROUTES = (
    (WALKER, ("types", "type", "kinds", "kind"), _types),
    (WALKER, ("speeding", "speed", "fast", "limit", "overspeed"), _speeding),
    (WALKER, ("where", "position", "along"), _where),
    (WALKER, ("crossing", "far"), _crossing),
    (WALKER, ("see", "seen", "recognise", "identify"), _can_you_see_me),
    (WALKER, ("nearby", "near", "other", "catalog", "cameras"), _nearby_cameras),
    (WALKER, ("nearest",), _nearest_camera),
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
    named = _named_camera(snapshot, text)
    if named is not None and audience == WALKER:
        return named
    ident = _asked_vehicle(text)
    if ident is not None and audience == WALKER:
        return _one_vehicle(snapshot, ident)
    # "how many two-wheelers", "how fast is the truck": a kind of vehicle was
    # named, so answer about that kind rather than the scene as a whole.
    lowered = (text or "").lower()
    if audience == WALKER and ("how many" in lowered or "count" in lowered
                               or "fast" in lowered or "speed" in lowered):
        for word in ("two-wheelers", "two-wheeler", "motorcycles", "bikes", "bike",
                     "cars", "car", "trucks", "truck", "lorries", "lorry", "buses", "bus"):
            if word in words:
                typed = _how_many(snapshot, word)
                if typed:
                    return typed
    for who, keywords, handler in ROUTES:
        if who != audience:
            continue
        if _hits(words, keywords):
            reply = handler(snapshot)
            return reply if isinstance(reply, str) else reply[0]
    return HELP_OPERATOR if audience == OPERATOR else HELP_WALKER


# -- the optional language-model layer ---------------------------------
def facts(snapshot: Dict[str, object], audience: str = WALKER) -> Dict[str, object]:
    """The live state as structured facts, never a transcript.

    Every vehicle in view carries its own row, so a question about "the one at
    32" or "number 23" can be answered from what is actually there. Small on
    purpose: a question cannot turn into a long conversation.
    """
    cam = _camera(snapshot)
    risk = _risk(snapshot)
    vehicles = _vehicles(snapshot)
    alerts = _alerts(snapshot)
    walker = _walker(snapshot)
    out: Dict[str, object] = {
        "audience": OPERATOR if audience == OPERATOR else WALKER,
        "risk": {
            "level": _level(snapshot),
            "sentence": str(risk.get("message") or ""),
            "signals": [str(sig) for sig in (risk.get("signals") or [])],
            "reason": str(risk.get("reason") or ""),
            "seconds_to_conflict": risk.get("ttc_s"),
        },
        "camera_watching": {"id": cam.get("id"), "name": cam.get("name"), "mode": cam.get("mode")},
        "vehicles_in_view": len(vehicles),
        "moving": len([v for v in vehicles if v.get("moving")]),
        "vehicles": [
            {
                "id": v.get("id"),
                "speed_kmh": None if v.get("speed_kmh") is None else round(float(v["speed_kmh"])),
                "gap_m": None if v.get("gap_m") is None else round(float(v["gap_m"]), 1),
                "offset_m": None if v.get("offset_m") is None else round(float(v["offset_m"]), 1),
                "moving": bool(v.get("moving")),
            }
            for v in vehicles[:8]
        ],
        "catalog": {
            "count": (snapshot.get("catalog") or {}).get("count", 0),
            "cameras": [
                {"id": c.get("id"), "name": c.get("name"), "distance_m": c.get("distance_m"),
                 "kind": c.get("kind"), "status": c.get("status")}
                for c in ((snapshot.get("catalog") or {}).get("cameras") or [])[:6]
            ],
        },
        "last_alerts": [
            {
                "time": a.get("t"),
                "level": a.get("level"),
                "vehicle": a.get("vehicle"),
                "camera": a.get("camera"),
                "reason": a.get("reason"),
                "what": a.get("message") or a.get("reason"),
            }
            for a in alerts[-4:]
        ],
        "walker": {
            "station_m": walker.get("station_m"),
            "state": walker.get("state"),
            "distance_to_crossing_m": walker.get("distance_to_crossing_m"),
            "position_source": walker.get("position_source", "simulated"),
        },
    }
    if out["audience"] == OPERATOR:
        out["cameras"] = [
            {"id": c.get("id"), "mode": c.get("mode"), "active": bool(c.get("active")), "vehicles": c.get("vehicles")}
            for c in list(snapshot.get("cameras") or [])[:4]
        ]
        out["fps"] = snapshot.get("fps")
    return out


def post_completion(url: str, token: str, payload: Dict[str, object], timeout_s: float) -> Dict[str, object]:
    """POST to the chat completions endpoint. Raises on any failure."""
    request = urllib.request.Request(
        url,
        data=json.dumps(payload).encode(),
        headers={"Authorization": f"Bearer {token}", "Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=timeout_s) as response:
        return json.loads(response.read().decode() or "{}")


class LlmChat:
    """Templated answers, optionally re-worded by a small model.

    Every path that is not a successful, cheap, rate-allowed model call returns
    the templated answer instead, so the chat cannot fail because a model did.
    """

    def __init__(
        self,
        cfg: Optional[ChatConfig] = None,
        token: Optional[str] = None,
        post: Optional[Callable[..., Dict[str, object]]] = None,
        clock: Callable[[], float] = time.time,
    ) -> None:
        self.cfg = cfg or ChatConfig()
        self._token = token if token is not None else os.environ.get(self.cfg.token_env, "")
        self._post = post or post_completion
        self._clock = clock
        self._last: Dict[str, float] = {}
        self.model_calls = 0
        self.last_error = ""

    @property
    def enabled(self) -> bool:
        return bool(self.cfg.enabled)

    @property
    def available(self) -> bool:
        return bool(self.cfg.enabled and self._token)

    def answer(self, question: str, snapshot: Dict[str, object], audience: str = WALKER,
               sender: str = "") -> str:
        """A sentence for this question, from these facts. Never raises."""
        fallback = answer(question, snapshot, audience)
        if not self.available:
            return fallback
        now = self._clock()
        if now - self._last.get(sender, 0.0) < self.cfg.min_interval_s:
            return fallback
        self._last[sender] = now
        try:
            reply = self._compose(question, snapshot, audience)
        except Exception as exc:                      # noqa: BLE001 - a model must never break the chat
            self.last_error = f"{type(exc).__name__}: {exc}"
            return fallback
        if not reply:
            return fallback
        self.model_calls += 1
        self.last_error = ""
        return reply

    def _compose(self, question: str, snapshot: Dict[str, object], audience: str) -> str:
        asked = (question or "").strip()[:MAX_QUESTION_CHARS]
        payload = {
            "model": self.cfg.model,
            "max_tokens": self.cfg.max_tokens,
            "temperature": 0,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": json.dumps(facts(snapshot, audience)) + "\nQuestion: " + asked},
            ],
        }
        data = self._post(OPENAI_CHAT, self._token, payload, self.cfg.timeout_s)
        choices = data.get("choices") or []
        if not choices:
            return ""
        message = choices[0].get("message") or {}
        return str(message.get("content") or "").strip()
