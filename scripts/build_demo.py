"""Build the 2-minute demo video from the real console frames.

Every frame in the result is produced by this repository: the console frames
come from `roadsafe.cli run`, and the intro uses the same footage the pipeline
read. Nothing is mocked up.

Timeline (the organiser's structure):
    0:00-0:20  the problem, on real road footage
    0:20-1:00  the system working, console frames with the alert firing
    1:00-1:30  what each stage does, four held console frames
    1:30-2:00  measured impact, and the limits we are not hiding

Usage:
    python -m roadsafe.cli run --config configs/demo.json --out out/seg1.mp4 \
        --start 300 --seconds 40 --fps 8 --no-audio
    python scripts/build_demo.py --console out/seg1.mp4 --out out/demo.mp4
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import wave
from typing import List, Sequence, Tuple

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from roadsafe.pipeline import load_config  # noqa: E402

W, H, FPS = 1280, 720, 8
BG = (23, 17, 13)
TEXT = (240, 240, 240)
DIM = (160, 160, 160)
ACCENT = (196, 138, 59)
RED = (54, 54, 214)
GREEN = (110, 200, 110)


def caption(img: np.ndarray, text: str, y: int = H - 96, scale: float = 0.72,
            colour: Tuple[int, int, int] = TEXT) -> None:
    cv2.rectangle(img, (0, y - 46), (W, y + 34), (12, 10, 8), -1)
    cv2.putText(img, text, (44, y), cv2.FONT_HERSHEY_DUPLEX, scale, colour, 1, cv2.LINE_AA)


def kicker(img: np.ndarray, text: str) -> None:
    cv2.putText(img, text, (44, 52), cv2.FONT_HERSHEY_DUPLEX, 0.55, ACCENT, 1, cv2.LINE_AA)


def title_card(lines: Sequence[str], sub: Sequence[str] = (), colour=TEXT) -> np.ndarray:
    img = np.full((H, W, 3), BG, np.uint8)
    y = 250
    for line in lines:
        cv2.putText(img, line, (80, y), cv2.FONT_HERSHEY_DUPLEX, 1.0, colour, 2, cv2.LINE_AA)
        y += 56
    y += 20
    for line in sub:
        cv2.putText(img, line, (80, y), cv2.FONT_HERSHEY_SIMPLEX, 0.62, DIM, 1, cv2.LINE_AA)
        y += 34
    return img


def frame_iter(path: str, start: float, seconds: float, fps: int = FPS):
    """Yield frames one at a time: this box has 1 GB of RAM, so nothing is buffered."""
    cap = cv2.VideoCapture(path)
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(start * src_fps))
    step = max(1, int(round(src_fps / fps)))
    i = 0
    produced = 0
    limit = int(seconds * fps)
    while produced < limit:
        ok = cap.grab()
        if not ok:
            break
        if i % step:
            i += 1
            continue
        ok, fr = cap.retrieve()
        if not ok:
            break
        produced += 1
        i += 1
        yield cv2.resize(fr, (W, H))
    cap.release()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/demo.json")
    ap.add_argument("--console", default="out/seg1.mp4")
    ap.add_argument("--out", default="out/demo.mp4")
    ap.add_argument("--source-start", type=float, default=300.0)
    args = ap.parse_args()

    cfg = load_config(args.config)
    source = cfg["cameras"][0]["source"]

    # --- 1. the problem, on real footage (20 s) --------------------------
    intro_frames = frame_iter(source, args.source_start, 20)
    intro_text = [
        (0.0, "150th Ave NE. One fixed camera watches the approach."),
        (6.5, "Eighty-five metres past this frame, people cross the road."),
        (13.0, "The camera that sees the car is not the camera that sees the people."),
    ]
    # --- 2. the system working, real console frames (40 s) --------------
    console_iter = frame_iter(args.console, 0, 40)
    console_text = [
        (0.0, "Two cameras, one corridor, a blind gap. Pedestrian count is zero: nobody crossed this hour."),
        (2.4, "A vehicle runs 50 km/h in a 45 zone. The upstream camera flags it."),
        (5.6, "It predicts the crossing 88 m ahead: ETA 6.3 s. The warning fires now."),
        (8.6, "The handoff reaches the crossing camera: PREDICTED becomes CONFIRMED."),
        (12.0, "The vehicle arrives 4.8 s after the alert, not 0.6 s."),
        (17.0, "Second vehicle: 7.2 s predicted, 3.7 s measured at the crossing."),
        (23.0, "A threat first seen at the crossing is logged LATE and raises no warning."),
        (29.0, "The pedestrian count is real: this hour of footage had nobody on the crossing."),
        (34.0, "Everything on this screen is produced by the repository."),
    ]


    # --- 3. what each stage does (30 s, four held frames) ---------------
    holds = [
        (5.0, "1. Detect and track", "YOLOX-S on every frame, IoU tracker with constant-velocity prediction."),
        (8.8, "2. Measure speed", "Ground point projected onto a calibrated road axis; speed from the slope over 1.2 s."),
        (12.0, "3. Test the rules", "Wrong way: sustained motion against the lane. Speeding: above the configured limit."),
        (8.6, "4. Warn ahead, confirm behind", "Upstream camera predicts and alerts; the handoff confirms and keeps it attached."),
    ]
    hold_frames: List[np.ndarray] = []
    for seconds_at, head, body in holds:
        base = None
        for fr in frame_iter(args.console, seconds_at, 1.0 / FPS, fps=FPS):
            base = fr
            break
        if base is None:
            base = np.full((H, W, 3), BG, np.uint8)
        img = cv2.addWeighted(base, 0.35, np.full_like(base, 12), 0.65, 0)
        cv2.putText(img, head, (70, 300), cv2.FONT_HERSHEY_DUPLEX, 1.05, TEXT, 2, cv2.LINE_AA)
        cv2.putText(img, body, (70, 356), cv2.FONT_HERSHEY_SIMPLEX, 0.62, DIM, 1, cv2.LINE_AA)
        hold_frames.append(img)

    # --- 4. measured impact and the limits (30 s) -----------------------
    outro = title_card(
        ["Measured on this clip", "Lead time 3.7-4.8 s  |  17 threats  |  4 alerts"],
        [
            "Warning fires from the upstream camera, before the handoff completes.",
            "",
            "Not hidden: speed is +/-20% (estimated calibration); the handoff is a",
            "position match, not identity; this intersection had no pedestrians in the",
            "footage used, so the count reads zero; night, rain and occlusion untested.",
            "",
            "Next: lane-level path test, learned re-identification, two real cameras.",
            "",
            "Team: Manikandan L, Irshaad, Aditi Ram, Safroon Nisha.",
        ],
        colour=GREEN,
    )
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    writer = cv2.VideoWriter(args.out, cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W, H))
    written = 0

    for i, fr in enumerate(intro_frames):
        t = i / FPS
        img = fr.copy()
        overlay = img.copy()
        cv2.rectangle(overlay, (0, 0), (W, 90), (10, 8, 6), -1)
        img = cv2.addWeighted(overlay, 0.55, img, 0.45, 0)
        kicker(img, "THE PROBLEM")
        current = intro_text[0][1]
        for start, text in intro_text:
            if t >= start:
                current = text
        caption(img, current, colour=TEXT)
        writer.write(img)
        written += 1

    for i, fr in enumerate(console_iter):
        t = i / FPS
        img = fr.copy()
        kicker(img, "THE SYSTEM, RUNNING")
        current = console_text[0][1]
        for start, text in console_text:
            if t >= start:
                current = text
        caption(img, current)
        writer.write(img)
        written += 1

    for img in hold_frames:
        for _ in range(int(7.5 * FPS)):
            writer.write(img)
            written += 1

    for _ in range(int(30 * FPS)):
        writer.write(outro)
        written += 1

    while written < 120 * FPS:
        writer.write(outro)
        written += 1
    writer.release()
    frames = [None] * written

    # alarm audio: the alerts land 20 s into the timeline
    events_path = os.path.splitext(args.console)[0] + "_events.json"
    alerts = []
    if os.path.exists(events_path):
        with open(events_path, encoding="utf-8") as fh:
            data = json.load(fh)
        for a in data.get("alerts", []):
            alerts.append({"start": float(a["start"]) + 20.0,
                           "end": min(120.0, float(a["end"]) + 20.0)})
    if alerts:
        wav = os.path.splitext(args.out)[0] + "_alerts.wav"
        _alarm(wav, alerts, 120.0)
        tmp = os.path.splitext(args.out)[0] + "_av.mp4"
        try:
            subprocess.run(
                ["ffmpeg", "-y", "-v", "error", "-i", args.out, "-i", wav,
                 "-c:v", "libx264", "-preset", "veryfast", "-crf", "23",
                 "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest", tmp],
                check=True,
            )
            os.replace(tmp, args.out)
            os.remove(wav)
        except Exception as exc:  # pragma: no cover
            print("audio mux failed:", exc)
    print(f"wrote {args.out}: {len(frames)} frames, {len(alerts)} alert sounds")


def _alarm(path: str, alerts: List[dict], seconds: float) -> None:
    sr = 44100
    buf = np.zeros(int(seconds * sr), np.float32)
    half = sr // 2
    tt = np.arange(half) / sr
    for a in alerts:
        i0 = max(0, int(a["start"] * sr))
        i1 = min(len(buf), int(a["end"] * sr))
        if i1 <= i0:
            continue
        seg = np.zeros(i1 - i0, np.float32)
        pos, hi = 0, True
        while pos < len(seg):
            freq = 1180 if hi else 880
            tone = 0.32 * np.sin(2 * np.pi * freq * tt[: min(half, len(seg) - pos)])
            seg[pos : pos + len(tone)] += tone
            pos += len(tone)
            hi = not hi
        buf[i0:i1] += seg
    buf = np.clip(buf, -1, 1)
    with wave.open(path, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes((buf * 32767).astype(np.int16).tobytes())


if __name__ == "__main__":
    main()
