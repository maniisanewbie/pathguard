"""What the page shows on a clip, for one detector setting: a before and after.

Runs the real CameraWorker loop over sampled frames of a recording and counts
what a person looking at the page would see.

    python scripts/eval_clip.py --config configs/urban_junction_bandung.json --legacy
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import Counter

import cv2

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from pathguard.config import load_config
from pathguard.detection import Detector
from pathguard.engine import CameraWorker
from pathguard.tracking import Tracker


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/urban_junction_bandung.json")
    ap.add_argument("--frames", type=int, default=150)
    ap.add_argument("--step", type=int, default=10, help="source frames between samples")
    ap.add_argument("--legacy", action="store_true", help="the settings before this change")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    cfg = load_config(args.config)
    cam = cfg.cameras[0]
    if args.legacy:
        det = Detector(cfg.detector.model, input_size=640, score_threshold=0.28,
                       nms_threshold=0.45, classes=[1, 2, 3, 5, 7], per_class_nms=False)
        worker = CameraWorker(cfg, cam, detector=det)
        worker.tracker = Tracker(iou_threshold=0.2, max_age=12, min_hits=3)
    else:
        worker = CameraWorker(cfg, cam)

    cap = cv2.VideoCapture(cam.source.path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    shown, known, boxes, types = [], [], [], Counter()
    ids = set()
    n = 0
    i = int(cam.source.start_s * fps)
    t0 = time.time()
    while i < total and n < args.frames:
        cap.set(cv2.CAP_PROP_POS_FRAMES, i)
        ok, frame = cap.read()
        if not ok:
            break
        worker.process(frame, i / fps)
        veh = list(worker.state.vehicles.values())
        if args.legacy:
            veh = [v for v in veh if v.speed_known]
        shown.append(len(veh))
        known.append(sum(1 for v in veh if v.speed_known))
        boxes.append(worker.state.frames and len(veh))
        for v in veh:
            ids.add(v.track_id)
            types[v.class_name] += 1
        n += 1
        i += args.step
    cap.release()
    dur = time.time() - t0
    out = {
        "setting": "before" if args.legacy else "after",
        "frames": n,
        "mean_in_view": round(sum(shown) / max(1, n), 2),
        "frames_with_none": sum(1 for c in shown if c == 0),
        "frames_with_one_or_two": sum(1 for c in shown if c in (1, 2)),
        "max_in_view": max(shown) if shown else 0,
        "distinct_ids": len(ids),
        "mean_with_speed": round(sum(known) / max(1, n), 2),
        "classes": dict(types),
        "ms_per_frame": round(1000 * dur / max(1, n), 1),
    }
    print(json.dumps(out))
    if args.out:
        with open(args.out, "w") as fh:
            json.dump(out, fh, indent=2)


if __name__ == "__main__":
    main()
