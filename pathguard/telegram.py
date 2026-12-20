"""Telegram as another door into the same chat.

Off unless TELEGRAM_BOT_TOKEN is in the environment. When it is, one thread
long-polls getUpdates, feeds every text into the same handler the web page and
the WhatsApp webhook use, and replies through sendMessage. A location message is
put through the same pin handler, so the answer is the one every other channel
gives.

Nothing here needs a token to be tested: `TelegramBot(...).step()` takes the
updates it is given, so the parsing and the reply shape are covered without a
network or an account.
"""
from __future__ import annotations

import json
import os
import threading
import time
import urllib.parse
import urllib.request
from typing import Callable, Dict, List, Optional

API = "https://api.telegram.org/bot{token}/{method}"


VIDEO_WORDS = ("video", "clip", "footage", "recording", "record", "film", "movie", "stream")
PHOTO_WORDS = ("picture", "photo", "still", "frame", "image", "screenshot", "snap", "shot")


def wants_media(text: str) -> Optional[str]:
    """What kind of footage the message is asking for, if any.

    Deliberately simple and predictable: a question about the road that also
    names a video or a picture. Anything else gets the normal text answer.
    """
    lowered = (text or "").lower()
    if any(word in lowered for word in VIDEO_WORDS):
        return "video"
    if any(word in lowered for word in PHOTO_WORDS):
        return "photo"
    return None


def parse_update(update: Dict[str, object]) -> Optional[Dict[str, object]]:
    """One Telegram update as {chat_id, text} or {chat_id, lat, lon}, or None."""
    message = update.get("message") or update.get("edited_message") or {}
    if not isinstance(message, dict):
        return None
    chat = message.get("chat") or {}
    chat_id = chat.get("id") if isinstance(chat, dict) else None
    if chat_id is None:
        return None
    location = message.get("location")
    if isinstance(location, dict) and "latitude" in location:
        return {"chat_id": chat_id, "lat": float(location["latitude"]),
                "lon": float(location["longitude"])}
    text = message.get("text")
    if not isinstance(text, str) or not text.strip():
        return None
    return {"chat_id": chat_id, "text": text.strip()[:300]}


class TelegramBot:
    """Long-poll Telegram and answer with the same chat the web page uses."""

    def __init__(
        self,
        answer: Callable[[str], str],
        on_location: Optional[Callable[[float, float], str]] = None,
        media: Optional[Callable[[str], Optional[Dict[str, object]]]] = None,
        token: Optional[str] = None,
        post: Optional[Callable[[str, Dict[str, object]], Dict[str, object]]] = None,
        token_env: str = "TELEGRAM_BOT_TOKEN",
        clock: Callable[[], float] = time.time,
    ) -> None:
        self._token = token if token is not None else os.environ.get(token_env, "")
        self.answer = answer
        self.on_location = on_location
        self.media = media
        self._post = post or self._http_post
        self._clock = clock
        self._thread: Optional[threading.Thread] = None
        self._stop = threading.Event()
        self.offset = 0
        self.handled = 0
        self.last_error = ""

    @property
    def enabled(self) -> bool:
        return bool(self._token)

    # -- the loop -------------------------------------------------------
    def start(self) -> bool:
        """Start polling if a token is configured. False means it stays off."""
        if not self.enabled:
            return False
        self._thread = threading.Thread(target=self._run, name="pathguard-telegram", daemon=True)
        self._thread.start()
        return True

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=3.0)

    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                updates = self._post("getUpdates", {"timeout": 25, "offset": self.offset}) or {}
            except Exception as exc:                      # noqa: BLE001 - never die silently
                self.last_error = f"getUpdates failed: {exc}"
                print(f"[telegram] {self.last_error}", flush=True)
                self._stop.wait(5.0)
                continue
            for update in updates.get("result") or []:
                try:
                    self.step(update)
                except Exception as exc:                  # noqa: BLE001
                    self.last_error = f"update failed: {exc}"
                    print(f"[telegram] {self.last_error}", flush=True)
            self._stop.wait(0.5)

    # -- one update -----------------------------------------------------
    def step(self, update: Dict[str, object]) -> Optional[str]:
        """Handle one update and return the reply that was sent, if any."""
        self.offset = max(self.offset, int(update.get("update_id", 0)) + 1)
        event = parse_update(update)
        if event is None:
            return None
        if "text" in event:
            text = str(event["text"])
            kind = wants_media(text)
            item = None
            if kind and callable(self.media):
                item = self.media(kind)
            if item:
                self.send_media(event["chat_id"], item)
                self.handled += 1
                return str(item.get("caption") or "")
            if kind and item is None and callable(self.media):
                reply = ("I do not have footage for that camera: the catalog has its live or still "
                         "endpoint, not a clip I can send. Ask me about the camera that is watching "
                         "and I will send what this build actually has.")
                self._post("sendMessage", {"chat_id": event["chat_id"], "text": reply})
                self.handled += 1
                return reply
            reply = self.answer(text)
        elif callable(self.on_location):
            reply = self.on_location(float(event["lat"]), float(event["lon"]))
        else:
            reply = "I cannot read a location in this build."
        self._post("sendMessage", {"chat_id": event["chat_id"], "text": reply})
        self.handled += 1
        return reply

    # -- footage --------------------------------------------------------
    def send_media(self, chat_id: object, item: Dict[str, object]) -> Dict[str, object]:
        """Send the clip or the still itself, with the honest caption."""
        method = "sendVideo" if str(item.get("kind")) == "video" else "sendPhoto"
        field = "video" if method == "sendVideo" else "photo"
        return self._upload(method, {"chat_id": chat_id,
                                     "caption": str(item.get("caption") or "")},
                            field, str(item.get("path")))

    def _upload(self, method: str, fields: Dict[str, object], field: str, path: str) -> Dict[str, object]:
        """A multipart upload with the standard library: Telegram wants bytes."""
        boundary = "----pathguard" + str(int(self._clock() * 1000))
        parts = []
        for name, value in fields.items():
            parts.append(f"--{boundary}\r\nContent-Disposition: form-data; name=\"{name}\"\r\n\r\n"
                         f"{value}\r\n".encode())
        name = os.path.basename(path)
        with open(path, "rb") as fh:
            blob = fh.read()
        parts.append((f"--{boundary}\r\nContent-Disposition: form-data; name=\"{field}\"; "
                      f"filename=\"{name}\"\r\nContent-Type: application/octet-stream\r\n\r\n").encode()
                     + blob + b"\r\n")
        parts.append(f"--{boundary}--\r\n".encode())
        body = b"".join(parts)
        request = urllib.request.Request(
            API.format(token=self._token, method=method), data=body,
            headers={"Content-Type": f"multipart/form-data; boundary={boundary}"})
        with urllib.request.urlopen(request, timeout=120) as response:
            return json.loads(response.read().decode() or "{}")

    # -- transport ------------------------------------------------------
    def _http_post(self, method: str, payload: Dict[str, object]) -> Dict[str, object]:
        url = API.format(token=self._token, method=method)
        data = json.dumps(payload).encode()
        request = urllib.request.Request(url, data=data,
                                         headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(request, timeout=35) as response:
            return json.loads(response.read().decode() or "{}")
