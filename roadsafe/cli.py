"""Command line entry points: run, dashboard, selftest."""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import List, Optional

import cv2
import numpy as np

from .pipeline import Runner, load_config
from .render import Renderer


def _open_source(path: str) -> cv2.VideoCapture:
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise SystemExit(f"cannot open {path}")
    return cap


def run(args: argparse.Namespace) -> None:
    cfg = load_config(args.config)
    runner = Runner(cfg)
    renderer = Renderer(cfg, runner.road)
    src = cfg["cameras"][0]["source"]
    cap = _open_source(src)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    stride = max(1, int(round(fps / float(args.fps))))

    out_path = args.out
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    writer = None
    start_frame = int(args.start * fps)
    cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
    n_frames = int(args.seconds * float(args.fps) * stride)

    events: List[dict] = []
    _seen_events = set()
    _seen_handoffs = set()
    alerts: List[tuple] = []
    handoffs: List[dict] = []
    t0 = time.time()
    idx = 0
    for i in range(n_frames):
        ok = cap.grab()
        if not ok:
            break
        if i % stride:
            continue
        ok, frame = cap.retrieve()
        if not ok:
            break
        t = i / fps
        state = runner.step(t, frame)
        for cam_id in state.cameras:
            state.cameras[cam_id]["frame"] = frame
        canvas = renderer.draw(state)
        if writer is None:
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            writer = cv2.VideoWriter(out_path, fourcc, float(args.fps), (canvas.shape[1], canvas.shape[0]))
        writer.write(canvas)
        for ev in state.events:
            key = (round(ev.t, 2), ev.kind, ev.text)
            if key not in _seen_events:
                _seen_events.add(key)
                events.append({"t": round(ev.t, 2), "kind": ev.kind, "text": ev.text})
        if state.alert and state.alert.get("active"):
            a = state.alert
            if not alerts or alerts[-1]["threat"] != a["threat_id"]:
                alerts.append({"start": a["start"], "end": a["end"], "threat": a["threat_id"],
                               "speed": a.get("speed_kmh"), "eta": a.get("eta")})
        for h in state.handoffs:
            if h["threat_id"] not in _seen_handoffs:
                _seen_handoffs.add(h["threat_id"])
                handoffs.append(h)
        idx += 1
        if idx % 25 == 0:
            print(f"  {t:6.1f}s  processed {idx} frames  ({time.time()-t0:.0f}s elapsed)", flush=True)

    if writer:
        writer.release()
    cap.release()
    runner.close()

    if alerts and not args.no_audio:
        wav = os.path.splitext(out_path)[0] + "_alerts.wav"
        _write_alert_audio(wav, alerts, args.seconds)
        muxed = os.path.splitext(out_path)[0] + "_av.mp4"
        cmd = ["ffmpeg", "-y", "-v", "error", "-i", out_path, "-i", wav,
               "-c:v", "libx264", "-preset", "veryfast", "-crf", "23", "-pix_fmt", "yuv420p",
               "-c:a", "aac", "-shortest", muxed]
        try:
            subprocess.run(cmd, check=True)
            os.replace(muxed, out_path)
            os.remove(wav)
        except Exception as exc:  # pragma: no cover
            print("audio mux failed:", exc)

    summary = {
        "frames": idx,
        "events": events,
        "alerts": alerts,
        "handoffs": handoffs,
        "threats": runner.threat_log,
        "late_confirmations": runner.late,
        "config": args.config,
        "source": src,
        "seconds": args.seconds,
    }
    with open(os.path.splitext(out_path)[0] + "_events.json", "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2, default=str)
    print(f"wrote {out_path}: {idx} frames, {len(handoffs)} handoffs, {len(alerts)} alerts")


def _write_alert_audio(path: str, alerts: List[dict], seconds: float) -> None:
    sr = 44100
    total = int(seconds * sr)
    buf = np.zeros(total, dtype=np.float32)
    tt = np.arange(sr // 2) / sr
    for a in alerts:
        start = max(0.0, float(a["start"]) - 0.4)
        end = min(float(seconds), float(a["end"]) + 0.2)
        i0, i1 = int(start * sr), int(end * sr)
        if i1 <= i0:
            continue
        seg = np.zeros(i1 - i0, dtype=np.float32)
        pos = 0
        hi = True
        while pos < len(seg):
            freq = 1180 if hi else 880
            tone = 0.35 * np.sin(2 * np.pi * freq * tt[: min(len(tt), len(seg) - pos)])
            seg[pos : pos + len(tone)] += tone
            pos += len(tone)
            hi = not hi
        env = np.ones_like(seg)
        fade = int(0.02 * sr)
        env[:fade] = np.linspace(0, 1, fade)
        env[-fade:] = np.linspace(1, 0, fade)
        buf[i0:i1] += seg * env
    buf = np.clip(buf, -1, 1)
    pcm = (buf * 32767).astype(np.int16)
    import wave
    with wave.open(path, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())


# --------------------------------------------------------------------------
def dashboard(args: argparse.Namespace) -> None:
    cfg = load_config(args.config)
    runner = Runner(cfg)
    renderer = Renderer(cfg, runner.road)
    src = cfg["cameras"][0]["source"]
    cap = _open_source(src)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    stride = max(1, int(round(fps / float(args.fps))))
    state = {"jpeg": None, "stats": {}}

    def loop() -> None:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(args.start * fps))
        i = 0
        while True:
            ok = cap.grab()
            if not ok:
                cap.set(cv2.CAP_PROP_POS_FRAMES, int(args.start * fps))
                i = 0
                continue
            if i % stride:
                i += 1
                continue
            ok, frame = cap.retrieve()
            if not ok:
                continue
            t = i / fps
            st = runner.step(t, frame)
            for cam_id in st.cameras:
                st.cameras[cam_id]["frame"] = frame
            canvas = renderer.draw(st)
            ok, jpg = cv2.imencode(".jpg", canvas, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
            if ok:
                state["jpeg"] = jpg.tobytes()
                state["stats"] = {"t": round(t, 2), "alert": bool(st.alert and st.alert.get("active"))}
            i += 1

    threading.Thread(target=loop, daemon=True).start()

    page = """<!doctype html><html><head><meta charset="utf-8"><title>RoadSafe console</title>
<style>html,body{margin:0;background:#0d1117;color:#e6e6e6;font-family:ui-sans-serif,system-ui,sans-serif}
.wrap{max-width:1300px;margin:0 auto;padding:18px}img{width:100%;border:1px solid #222;border-radius:8px}
h1{font-size:15px;letter-spacing:.18em;color:#8b8b8b;font-weight:600}</style></head>
<body><div class="wrap"><h1>ROADSAFE &middot; LIVE CONSOLE</h1>
<img src="/stream" alt="live console"></div></body></html>"""

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *a):  # quiet
            pass

        def do_GET(self):
            if self.path in ("/", "/index.html"):
                body = page.encode()
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            elif self.path == "/stats":
                body = json.dumps(state["stats"]).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(body)
            elif self.path == "/stream":
                self.send_response(200)
                self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
                self.end_headers()
                try:
                    while True:
                        jpg = state["jpeg"]
                        if jpg:
                            self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpg + b"\r\n")
                        time.sleep(0.1)
                except (BrokenPipeError, ConnectionResetError):
                    pass
            else:
                self.send_response(404)
                self.end_headers()

    srv = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f"dashboard on http://{args.host}:{args.port}  (ctrl-c to stop)")
    srv.serve_forever()


def main(argv: Optional[List[str]] = None) -> None:
    ap = argparse.ArgumentParser(prog="roadsafe")
    sub = ap.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("run", help="process a clip and write an annotated video")
    r.add_argument("--config", default="configs/demo.json")
    r.add_argument("--out", default="out/demo.mp4")
    r.add_argument("--start", type=float, default=0.0, help="start time in the source, seconds")
    r.add_argument("--seconds", type=float, default=60.0)
    r.add_argument("--fps", type=float, default=10.0, help="processing frame rate")
    r.add_argument("--no-audio", action="store_true")
    r.set_defaults(func=run)

    d = sub.add_parser("dashboard", help="serve the live dark console locally")
    d.add_argument("--config", default="configs/demo.json")
    d.add_argument("--start", type=float, default=0.0)
    d.add_argument("--fps", type=float, default=8.0)
    d.add_argument("--host", default="127.0.0.1")
    d.add_argument("--port", type=int, default=8000)
    d.set_defaults(func=dashboard)

    args = ap.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
