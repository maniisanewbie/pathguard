"""The inbound side of the WhatsApp channel: Meta posts, the bot answers.

Two requests arrive here, and nothing else does:

- **GET** is Meta's subscription handshake. `hub.verify_token` must equal the
  configured `whatsapp.verify_token`; the reply is `hub.challenge` as plain
  text, or 403.
- **POST** is a Cloud API message payload. If an app secret is in the
  environment (`PATHGUARD_WHATSAPP_APP_SECRET` by default) the
  `X-Hub-Signature-256` header must match an HMAC of the raw body, or the
  request is refused. Each text message is routed to the chat handler against
  the same live state the console reads, and the answer is sent back through
  the same Cloud API path the alerts use.

A delivery that cannot happen - no token, no network, Meta refusing - is
logged and reported in the response body. It is never a 500: Meta retries a 500,
and retrying an answer the walker already has is worse than a missing reply.
"""
from __future__ import annotations

import hashlib
import hmac
import json
import os
from typing import Dict, List, Optional, Tuple
from urllib.parse import parse_qs

from .chat import OPERATOR, WALKER, LlmChat, answer as templated
from .config import WhatsAppConfig
from .notify import WhatsAppChannel


def parse_events(payload: Dict[str, object]) -> List[Dict[str, object]]:
    """Every inbound message as a dict: text, or a shared location."""
    found: List[Dict[str, object]] = []
    for entry in payload.get("entry") or []:
        for change in entry.get("changes") or []:
            value = change.get("value") or {}
            for message in value.get("messages") or []:
                sender = str(message.get("from", ""))
                if not sender:
                    continue
                kind = str(message.get("type", "text"))
                if kind == "text":
                    body = (message.get("text") or {}).get("body") or ""
                    if body:
                        found.append({"from": sender, "type": "text", "text": str(body)})
                elif kind == "location":
                    loc = message.get("location") or {}
                    if loc.get("latitude") is not None and loc.get("longitude") is not None:
                        found.append({
                            "from": sender,
                            "type": "location",
                            "lat": float(loc["latitude"]),
                            "lon": float(loc["longitude"]),
                            "name": str(loc.get("name", "") or ""),
                            "address": str(loc.get("address", "") or ""),
                        })
    return found


def parse_messages(payload: Dict[str, object]) -> List[Tuple[str, str]]:
    """(sender, text) for every text message in a Cloud API payload."""
    found: List[Tuple[str, str]] = []
    for entry in payload.get("entry") or []:
        for change in entry.get("changes") or []:
            value = change.get("value") or {}
            for message in value.get("messages") or []:
                if str(message.get("type", "text")) != "text":
                    continue
                body = (message.get("text") or {}).get("body") or ""
                sender = str(message.get("from", ""))
                if sender and body:
                    found.append((sender, str(body)))
    return found


def signature_ok(secret: str, raw: bytes, header: Optional[str]) -> bool:
    """Meta's X-Hub-Signature-256: sha256=<hex hmac of the raw body>."""
    if not secret:
        return True
    if not header or not header.startswith("sha256="):
        return False
    expected = hmac.new(secret.encode(), raw, hashlib.sha256).hexdigest()
    return hmac.compare_digest(expected, header.split("=", 1)[1].strip())


class Webhook:
    """Answers inbound WhatsApp messages from the live state. Never raises."""

    def __init__(
        self,
        cfg: WhatsAppConfig,
        channel: Optional[WhatsAppChannel] = None,
        chat: Optional[LlmChat] = None,
        state: Optional[callable] = None,
        secret: Optional[str] = None,
        on_location: Optional[callable] = None,
    ) -> None:
        self.cfg = cfg
        self.channel = channel if channel is not None else WhatsAppChannel(cfg)
        self.chat = chat if chat is not None else LlmChat()
        self._state = state
        self._on_location = on_location
        self._secret = os.environ.get(cfg.app_secret_env, "") if secret is None else secret
        self.handled = 0
        self.delivered = 0
        self.last_error = ""

    # -- GET: the subscription handshake -------------------------------
    def verify(self, query: str) -> Tuple[int, str]:
        params = parse_qs(query or "")
        mode = (params.get("hub.mode") or [""])[0]
        token = (params.get("hub.verify_token") or [""])[0]
        challenge = (params.get("hub.challenge") or [""])[0]
        if mode != "subscribe":
            return 403, "unsupported mode"
        if not self.cfg.verify_token or token != self.cfg.verify_token:
            return 403, "bad verify token"
        return 200, challenge

    # -- POST: messages -------------------------------------------------
    def receive(self, raw: bytes, headers: Dict[str, str]) -> Tuple[int, Dict[str, object]]:
        lowered = {k.lower(): v for k, v in headers.items()}
        if self._secret and not signature_ok(self._secret, raw, lowered.get("x-hub-signature-256")):
            return 403, {"status": "bad signature"}
        try:
            payload = json.loads(raw.decode() or "{}")
        except (ValueError, UnicodeDecodeError):
            return 200, {"status": "ignored", "reason": "not json"}   # Meta retries on 5xx
        snapshot = self._state() if callable(self._state) else {}
        replies = []
        for event in parse_events(payload):
            sender = str(event["from"])
            if event["type"] == "location":
                reply = self._place_location(event)
            else:
                reply = self.chat.answer(str(event["text"]), snapshot, WALKER, sender=sender)
            self.handled += 1
            delivered = self.channel.send_text(sender, reply)
            if delivered:
                self.delivered += 1
            else:
                self.last_error = self.channel.last_error or "not delivered"
            replies.append({
                "from": sender,
                "question": str(event.get("text") or "shared a location"),
                "answer": reply,
                "delivered": delivered,
            })
        return 200, {"status": "ok", "replies": replies, "delivered": bool(replies) and self.delivered > 0}

    def _place_location(self, event: Dict[str, object]) -> str:
        """Put a shared pin on the corridor and answer with what it means."""
        if not callable(self._on_location):
            return ("I can read a shared location, but this build has nowhere to put it: "
                    "no position handler is attached.")
        result = self._on_location(
            float(event["lat"]), float(event["lon"]),
            name=str(event.get("name", "")), address=str(event.get("address", "")),
        ) or {}
        if not result.get("placed"):
            return f"I could not use that location. {result.get('reason', 'no reason given')}."
        snapshot = self._state() if callable(self._state) else {}
        risk = snapshot.get("risk") or {}
        level = str(risk.get("level", "clear")).upper()
        sentence = str(risk.get("message") or "").strip().rstrip(".")
        return (
            f"You are {result['station_m']:.0f} m along the corridor, "
            f"{result['distance_to_crossing_m']:.0f} m from the crossing. "
            f"Risk: {level}. {sentence + '.' if sentence else ''} "
            + (f"Position from the pin you shared. {result['camera']} covers the road at that point, "
               f"not you." if result.get("in_view") is False else
               f"Position from the pin you shared; {result['camera']} covers that stretch of road.")
        )
