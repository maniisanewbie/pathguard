"""HTTP surface: the phone page, the operator console, state and the stream.

Standard library only. Two HTML files, one JSON endpoint, one MJPEG endpoint,
so the whole thing runs with no framework and no build step.
"""
from __future__ import annotations

import json
import os
import tempfile
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Dict, Optional

from ..chat import WALKER, LlmChat
from ..engine import Engine
from ..telegram import TelegramBot
from ..webhook import Webhook, location_sentence

TEMPLATES = Path(__file__).resolve().parent / "templates"
FILM = Path(__file__).resolve().parents[2] / "docs" / "media" / "demo.mp4"


def load_templates(directory: Path = TEMPLATES) -> Dict[str, bytes]:
    """Read the pages once at startup rather than on every request."""
    pages = {}
    for name in ("home", "phone", "console", "chat", "stage", "admin"):
        pages[name] = (directory / f"{name}.html").read_bytes()
    return pages


CHAT_PER_SESSION = 40          # questions one browser session may ask
CHAT_WINDOW_S = 1800.0         # ... in this window
CHAT_GLOBAL = 400              # and questions the page as a whole may ask


class ChatDesk:
    """The /chat page: the same answers as WhatsApp, with a cap on the model.

    The page talks to this, this talks to the same LlmChat and the same live
    snapshot the webhook does, so a question asked in a browser gets the answer
    WhatsApp would give. The model key never leaves the server: the browser sends
    text and receives text.
    """

    def __init__(self, chat, state, per_session: int = CHAT_PER_SESSION,
                 window_s: float = CHAT_WINDOW_S, global_cap: int = CHAT_GLOBAL) -> None:
        self.chat = chat
        self.state = state
        self.per_session = per_session
        self.window_s = window_s
        self.global_cap = global_cap
        self._seen: Dict[str, list] = {}
        self._all: list = []

    def _capped(self, session: str, now: float) -> bool:
        recent = [t for t in self._seen.get(session, []) if now - t < self.window_s]
        self._seen[session] = recent
        self._all = [t for t in self._all if now - t < self.window_s]
        return len(recent) >= self.per_session or len(self._all) >= self.global_cap

    def ask(self, session: str, text: str, now: Optional[float] = None) -> tuple:
        now = time.time() if now is None else now
        text = (text or "").strip()[:300]
        if not text:
            return 200, {"answer": "Ask me something and I will answer from the live state."}
        if self._capped(session, now):
            return 429, {"answer": "That is as many questions as this page will send for now. "
                                   "Try again in a little while."}
        self._seen.setdefault(session, []).append(now)
        self._all.append(now)
        snapshot = self.state() if callable(self.state) else {}
        reply = self.chat.answer(text, snapshot, WALKER)
        return 200, {"answer": reply, "source": "the live state"}


def admin_config(engine: Engine) -> dict:
    """The running configuration, as the admin page shows it. Read only.

    Only values the process actually holds go in here. A field that is not set
    is left out, and the page prints "unavailable" rather than a default that
    looks like a decision.
    """
    cfg = engine.cfg
    det = cfg.detector
    risk = cfg.risk
    blob = {
        "detector": {
            "input_size": det.input_size,
            "score_threshold": det.score_threshold,
            "nms_threshold": det.nms_threshold,
            "per_class_nms": bool(det.per_class_nms),
            "max_boxes": det.max_boxes,
        },
        "risk": {
            "expected_speed_kmh": risk.expected_speed_kmh,
            "danger_s": risk.danger_s,
            "warn_s": risk.warn_s,
            "watch_s": risk.watch_s,
            "proximity_warn_m": risk.proximity_warn_m,
            "proximity_danger_m": risk.proximity_danger_m,
            "speeding_watch_ratio": risk.speeding_watch_ratio,
            "speeding_warn_ratio": risk.speeding_warn_ratio,
            "min_speed_kmh": risk.min_speed_kmh,
        },
        "cameras": [{"id": c.id, "name": c.name} for c in cfg.cameras],
    }
    build = os.environ.get("PATHGUARD_BUILD", "").strip()
    if build:
        blob["build"] = build[:64]
    return blob


def serve(engine: Engine, host: str = "127.0.0.1", port: int = 8090) -> ThreadingHTTPServer:
    pages = load_templates()
    admin_page = pages["admin"].replace(
        b"__CONFIG__", json.dumps(admin_config(engine)).encode() or b"{}"
    )
    chat_layer = LlmChat(engine.cfg.chat)
    desk = ChatDesk(chat_layer, engine.state.snapshot)
    hook = Webhook(
        engine.cfg.whatsapp,
        channel=engine.notifier,
        chat=chat_layer,
        state=engine.state.snapshot,   # the same call /api/state makes
        on_location=engine.set_shared_position,
    )

    # Telegram, if a token is in the environment: same answers, same state.
    telegram = TelegramBot(
        answer=lambda text: chat_layer.answer(text, engine.state.snapshot(), WALKER),
        on_location=lambda lat, lon: location_sentence(
            engine.set_shared_position(lat, lon), engine.state.snapshot()),
        media=lambda kind: camera_footage(engine, kind),
    )
    if telegram.start():
        print("[telegram] polling for messages", flush=True)

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.0"

        def log_message(self, *args) -> None:  # quiet: the console is the log
            pass

        def _send(self, code: int, body: bytes, ctype: str) -> None:
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:  # noqa: N802
            path = self.path.split("?")[0]
            if path == "/":
                # The submitted link lands here: the footage, its analysis and the
                # chat on one page, already running.
                self._send(200, pages["stage"], "text/html; charset=utf-8")
            elif path == "/film":
                self._send(200, pages["home"], "text/html; charset=utf-8")
            elif path == "/phone":
                self._send(200, pages["phone"], "text/html; charset=utf-8")
            elif path == "/console":
                self._send(200, pages["console"], "text/html; charset=utf-8")
            elif path == "/chat":
                self._send(200, pages["chat"], "text/html; charset=utf-8")
            elif path == "/admin":
                self._send(200, admin_page, "text/html; charset=utf-8")
            elif path == "/api/state":
                body = json.dumps(engine.state.snapshot()).encode()
                self._send(200, body, "application/json")
            elif path == "/healthz":
                self._send(200, b"ok", "text/plain")
            elif path == "/webhook":
                code, body = hook.verify(self.path.split("?", 1)[1] if "?" in self.path else "")
                self._send(code, body.encode(), "text/plain; charset=utf-8")
            elif path == "/media/demo.mp4":
                self._media()
            elif path == "/stream":
                self._stream()
            else:
                self._send(404, b"not found", "text/plain")

        def _media(self) -> None:
            """The film from the repository, with byte ranges so it can be scrubbed."""
            data = FILM.read_bytes() if FILM.exists() else b""
            if not data:
                self._send(404, b"no film in the repository", "text/plain")
                return
            size = len(data)
            header = self.headers.get("Range") or ""
            if header.startswith("bytes="):
                try:
                    first, _, last = header[6:].partition("-")
                    start = int(first or 0)
                    end = int(last) if last else size - 1
                except ValueError:
                    start, end = 0, size - 1
                start = max(0, min(start, size - 1))
                end = max(start, min(end, size - 1))
                chunk = data[start:end + 1]
                self.send_response(206)
                self.send_header("Content-Type", "video/mp4")
                self.send_header("Accept-Ranges", "bytes")
                self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
                self.send_header("Content-Length", str(len(chunk)))
                self.end_headers()
                self.wfile.write(chunk)
                return
            self.send_response(200)
            self.send_header("Content-Type", "video/mp4")
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("Content-Length", str(size))
            self.end_headers()
            self.wfile.write(data)

        def do_POST(self) -> None:  # noqa: N802
            path = self.path.split("?")[0]
            if path == "/api/chat":
                length = int(self.headers.get("Content-Length") or 0)
                raw = self.rfile.read(length) if length else b""
                try:
                    body = json.loads(raw.decode() or "{}")
                except (ValueError, UnicodeDecodeError):
                    self._send(400, b'{"answer": "That was not a question I could read."}',
                               "application/json")
                    return
                session = str(body.get("session") or "anonymous")[:64]
                code, payload = desk.ask(session, str(body.get("text") or ""))
                self._send(code, json.dumps(payload).encode(), "application/json")
                return
            if path != "/webhook":
                self._send(404, b"not found", "text/plain")
                return
            length = int(self.headers.get("Content-Length") or 0)
            raw = self.rfile.read(length) if length else b""
            code, payload = hook.receive(raw, dict(self.headers))
            body = json.dumps(payload).encode()
            self._send(code, body, "application/json")

        def _stream(self) -> None:
            query = self.path.split("?")[1] if "?" in self.path else ""
            wanted = ""
            for part in query.split("&"):
                if part.startswith("cam="):
                    wanted = part[4:]
            camera_id = wanted if wanted in engine.workers else engine.state.active_camera_id
            self.send_response(200)
            self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
            self.end_headers()
            try:
                while True:
                    with engine.state.lock:
                        jpg: Optional[bytes] = engine.workers[camera_id].state.frame_jpeg
                    if jpg:
                        self.wfile.write(
                            b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
                            + str(len(jpg)).encode() + b"\r\n\r\n" + jpg + b"\r\n"
                        )
                    time.sleep(0.1)
            except (BrokenPipeError, ConnectionResetError):
                pass

    return ThreadingHTTPServer((host, port), Handler)


def run(engine: Engine, host: str = "127.0.0.1", port: int = 8090) -> None:
    """Serve until interrupted, with the engine running alongside."""
    engine.start()
    server = serve(engine, host, port)
    print(f"PathGuard running")
    print(f"  walker's phone   http://{host}:{port}/phone")
    print(f"  operator console http://{host}:{port}/console")
    for cam in engine.cfg.cameras:
        mode = engine.workers[cam.id].state.mode
        print(f"  camera {cam.id:<8} {cam.name}  [{mode}]")
    print(f"  whatsapp         {engine.notifier.summary()}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        engine.stop()
        server.server_close()


def camera_footage(engine: Engine, kind: str) -> Optional[Dict[str, object]]:
    """The footage this build actually has for the camera that is watching.

    The recording's own file, or the frame the worker is showing right now.
    Nothing is invented: a camera with no local clip returns None and the bot
    says so.
    """
    with engine.state.lock:
        camera_id = engine.state.active_camera_id
        cam = engine.state.camera_config(camera_id)
        jpg = engine.workers[camera_id].state.frame_jpeg if camera_id in engine.workers else None
    caption = (
        f"{cam.id} {cam.name} - "
        + (f"recording of a live traffic camera, {cam.place}, captured {cam.captured_at}. "
           if cam.is_recording else "the camera watching that stretch. ")
        + ("Speeds from this camera are estimates, not measurements. " if cam.speed_is_estimate else "")
        + "It sees the road, not you."
    )
    if kind == "photo" and jpg:
        path = Path(tempfile.gettempdir()) / f"pathguard-{camera_id}.jpg"
        path.write_bytes(jpg)
        return {"kind": "photo", "path": str(path), "caption": caption}
    if kind == "video" and cam.is_recording and cam.source.path and Path(cam.source.path).exists():
        return {"kind": "video", "path": cam.source.path, "caption": caption}
    return None
