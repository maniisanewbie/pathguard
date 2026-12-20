"""Measure the detector on one clip, so a setting is chosen on evidence.

Counts, for a grid of settings, how many vehicles are found per frame, how many
distinct vehicles are tracked, and how many boxes the eye calls false, on a set
of sampled frames written out as images.

    python scripts/eval_detection.py --config configs/urban_junction_bandung.json \
        --frames 200 --out /tmp/eval
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from typing import Dict, List

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from pathguard.config import load_config
from pathguard.detection import Detector
from pathguard.tracking import Tracker


def sample_frames(path: str, start_s: float, count: int):
    cap = cv2.VideoCapture(path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    first = int(start_s * fps)
    span = max(1, total - first)
    step = max(1, span // count)
    out = []
    i = first
    while i < total and len(out) < count:
        cap.set(cv2.CAP_PROP_POS_FRAMES, i)
        ok, frame = cap.read()
        if not ok:
            break
        out.append((i / fps, frame))
        i += step
    cap.release()
    return out, fps


def run(det: Detector, frames, roi, t0s: float) -> Dict[str, object]:
    x, y, w, h = roi
    tracker = Tracker()
    counts: List[int] = []
    classes: Dict[str, int] = {}
    ids = set()
    t_start = time.time()
    for t, frame in frames:
        dets = det.detect(frame[y : y + h, x : x + w])
        for d in dets:
            d.x1 += x
            d.x2 += x
            d.y1 += y
            d.y2 += y
        counts.append(len(dets))
        for d in dets:
            classes[d.class_name] = classes.get(d.class_name, 0) + 1
        for tr in tracker.update(dets, t0s + t):
            ids.add(tr.track_id)
    dur = time.time() - t_start
    return {
        "frames": len(counts),
        "mean_boxes": round(float(np.mean(counts)), 2) if counts else 0.0,
        "median_boxes": int(np.median(counts)) if counts else 0,
        "empty_frames": int(sum(1 for c in counts if c == 0)),
        "max_boxes": int(max(counts)) if counts else 0,
        "classes": classes,
        "track_ids": len(ids),
        "ms_per_frame": round(1000.0 * dur / max(1, len(counts)), 1),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/urban_junction_bandung.json")
    ap.add_argument("--frames", type=int, default=200)
    ap.add_argument("--out", default="")
    ap.add_argument("--variants", default="")
    args = ap.parse_args()

    cfg = load_config(args.config)
    cam = cfg.cameras[0]
    path = cam.source.path
    frames, fps = sample_frames(path, cam.source.start_s, args.frames)
    print(f"{len(frames)} frames from {path} at {fps:.1f} fps, roi={cam.roi}")

    variants = [
        ("baseline 0.28/0.45 agnostic", dict(score_threshold=0.28, nms_threshold=0.45)),
        ("0.20/0.45 agnostic", dict(score_threshold=0.20, nms_threshold=0.45)),
        ("0.15/0.45 agnostic", dict(score_threshold=0.15, nms_threshold=0.45)),
        ("0.28/0.55 per-class", dict(score_threshold=0.28, nms_threshold=0.55, per_class_nms=True)),
        ("0.20/0.55 per-class", dict(score_threshold=0.20, nms_threshold=0.55, per_class_nms=True)),
        ("0.15/0.55 per-class", dict(score_threshold=0.15, nms_threshold=0.55, per_class_nms=True)),
        ("0.10/0.60 per-class", dict(score_threshold=0.10, nms_threshold=0.60, per_class_nms=True)),
    ]
    rows = []
    for name, kw in variants:
        det = Detector(cfg.detector.model, input_size=cfg.detector.input_size,
                       classes=[1, 2, 3, 5, 7], **kw)
        r = run(det, frames, cam.roi, 0.0)
        r["name"] = name
        rows.append(r)
        print(json.dumps(r), flush=True)

    if args.out:
        os.makedirs(args.out, exist_ok=True)
        with open(os.path.join(args.out, "detection_eval.json"), "w") as fh:
            json.dump({"frames": len(frames), "variants": rows}, fh, indent=2)


if __name__ == "__main__":
    main()
