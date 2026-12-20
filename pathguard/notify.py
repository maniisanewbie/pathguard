"""A second copy of the warning, on the walker's WhatsApp.

The phone page is the warning. This module sends the same alert to a WhatsApp
number, for a walker who has the page closed or the phone in a pocket. It is a
delivery channel, not a second opinion: the text it sends is the sentence the
page shows, and it never changes a level, a score or an alert.

Three rules hold whatever the network does:

- **Off unless a config says on.** `whatsapp.enabled` defaults to false, and the
  token comes from the environment, never from the repository. A deployment that
  has not opted in cannot send, which is why the hosted demo sends nothing.
- **One message per level change.** The engine calls this once per logged
  escalation, never once per frame, and a minimum interval between messages
  stops a flickering level from becoming a burst.
- **A failure is not an alert failure.** A send that times out, is refused or
  has no token is recorded and swallowed. The page alert, the console and the
  alert log are already written by then and do not depend on this.
"""
from __future__ import annotations

import json
import os
import time
import urllib.request
from typing import Callable, Dict, Optional

from .config import WhatsAppConfig

RANK = {"clear": 0, "watch": 1, "warn": 2, "danger": 3}

GRAPH = "https://graph.facebook.com"


def message_text(alert: Dict[str, object]) -> str:
    """The alert as the page words it, with the level in front of it."""
    level = str(alert.get("level", "")).upper() or "ALERT"
    sentence = str(alert.get("message") or "").strip()
    if not sentence:
        sentence = "Vehicle {v} - {why}".format(
            v=alert.get("vehicle", "unknown"), why=alert.get("reason", "no reason recorded")
        )
    return f"PathGuard {level}: {sentence}"


def post_json(url: str, token: str, payload: Dict[str, object], timeout_s: float) -> Dict[str, object]:
    """POST a JSON body with a bearer token. Raises on any failure."""
    body = json.dumps(payload).encode()
    request = urllib.request.Request(
        url,
        data=body,
        headers={"Authorization": f"Bearer {token}", "Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=timeout_s) as response:
        return json.loads(response.read().decode() or "{}")


class WhatsAppChannel:
    """Sends one WhatsApp message per alert level change. Never raises."""

    def __init__(
        self,
        cfg: Optional[WhatsAppConfig] = None,
        token: Optional[str] = None,
        post: Optional[Callable[..., Dict[str, object]]] = None,
        clock: Callable[[], float] = time.time,
    ) -> None:
        self.cfg = cfg or WhatsAppConfig()
        self._token = token if token is not None else os.environ.get(self.cfg.token_env, "")
        self._post = post or post_json
        self._clock = clock
        self.sent = 0
        self.last_error = ""
        self.last_sent_at = 0.0
        self.last_level = "clear"
        self.pending: Optional[Dict[str, object]] = None

    # -- what the caller asks ------------------------------------------
    @property
    def enabled(self) -> bool:
        return bool(self.cfg.enabled)

    @property
    def ready(self) -> bool:
        """Configured, switched on, and holding a token."""
        return bool(self.cfg.enabled and self._token)

    def status(self) -> Dict[str, object]:
        return {
            "enabled": self.enabled,
            "ready": self.ready,
            "sent": self.sent,
            "last_error": self.last_error,
        }

    def summary(self) -> str:
        if not self.cfg.enabled:
            return "off"
        if not self._token:
            return f"on, but no token in ${self.cfg.token_env}"
        return f"on -> {self.cfg.to} (sent {self.sent}, last error: {self.last_error or 'none'})"

    # -- the two calls the engine makes --------------------------------
    def on_alert(self, alert: Dict[str, object]) -> bool:
        """Take one alert. Send it now, or hold it until the interval allows.

        A rate limit must not lose a danger: the held alert is the worst one
        seen while waiting, and `flush` sends it the moment the interval is up.
        """
        if not self.cfg.enabled:
            return False
        level = str(alert.get("level", ""))
        if level == self.last_level and self.pending is None:
            return False
        if self.pending is not None and RANK.get(level, 0) > RANK.get(str(self.pending.get("level", "")), 0):
            self.pending = alert
        elif self.pending is None:
            self.pending = alert
        if not self._token:
            self.last_error = f"no token in ${self.cfg.token_env}"
            return False
        if self._clock() - self.last_sent_at < self.cfg.min_interval_s:
            return False
        return self.flush()

    def flush(self) -> bool:
        """Send the held alert if there is one and the interval allows it."""
        if self.pending is None or not self.cfg.enabled or not self._token:
            return False
        if self._clock() - self.last_sent_at < self.cfg.min_interval_s:
            return False
        alert = self.pending
        self.pending = None
        try:
            self._post(
                self._url(),
                self._token,
                {
                    "messaging_product": "whatsapp",
                    "recipient_type": "individual",
                    "to": self.cfg.to,
                    "type": "text",
                    "text": {"preview_url": False, "body": message_text(alert)},
                },
                self.cfg.timeout_s,
            )
        except Exception as exc:                      # noqa: BLE001 - a send must never stop the loop
            self.last_error = f"{type(exc).__name__}: {exc}"
            return False
        self.sent += 1
        self.last_error = ""
        self.last_sent_at = self._clock()
        self.last_level = str(alert.get("level", ""))
        return True

    def send_text(self, to: str, text: str) -> bool:
        """Send one plain message to one number. False (never raises) on failure."""
        if not self._token:
            self.last_error = f"no token in ${self.cfg.token_env}"
            return False
        try:
            self._post(
                self._url(),
                self._token,
                {
                    "messaging_product": "whatsapp",
                    "recipient_type": "individual",
                    "to": to,
                    "type": "text",
                    "text": {"preview_url": False, "body": text},
                },
                self.cfg.timeout_s,
            )
        except Exception as exc:                      # noqa: BLE001 - a reply must never 500 the webhook
            self.last_error = f"{type(exc).__name__}: {exc}"
            return False
        self.sent += 1
        self.last_error = ""
        return True

    def _url(self) -> str:
        return f"{GRAPH}/{self.cfg.api_version}/{self.cfg.phone_number_id}/messages"
