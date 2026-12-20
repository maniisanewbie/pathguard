"""HTTP surface: the phone page, the operator console, state and the stream.

Standard library only. Two HTML files, one JSON endpoint, one MJPEG endpoint,
so the whole thing runs with no framework and no build step.
"""
from __future__ import annotations

import json
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Dict, Optional

from ..engine import Engine

TEMPLATES = Path(__file__).resolve().parent / "templates"


def load_templates(directory: Path = TEMPLATES) -> Dict[str, bytes]:
    """Read the pages once at startup rather than on every request."""
    pages = {}
    for name in ("phone", "console"):
        pages[name] = (directory / f"{name}.html").read_bytes()
    return pages


def serve(engine: Engine, host: str = "127.0.0.1", port: int = 8090) -> ThreadingHTTPServer:
    pages = load_templates()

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
            if path in ("/", "/phone"):
                self._send(200, pages["phone"], "text/html; charset=utf-8")
            elif path == "/console":
                self._send(200, pages["console"], "text/html; charset=utf-8")
            elif path == "/api/state":
                body = json.dumps(engine.state.snapshot()).encode()
                self._send(200, body, "application/json")
            elif path == "/healthz":
                self._send(200, b"ok", "text/plain")
            elif path == "/stream":
                self._stream()
            else:
                self._send(404, b"not found", "text/plain")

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
