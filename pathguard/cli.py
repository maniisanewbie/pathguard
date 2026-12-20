"""Command line: run the loop, or check the camera feeds it could read."""
from __future__ import annotations

import argparse
import json
import sys
from typing import Any, Dict, List

from . import __version__
from .config import ConfigError, SourceSpec, load_config
from .validate import assert_runnable, check_config


def _cmd_run(args: argparse.Namespace) -> int:
    from .engine import Engine
    from .web.server import run

    cfg = load_config(args.config)
    if args.start is not None:
        cfg = _with_start(cfg, args.start)
    assert_runnable(cfg)
    engine = Engine(cfg)
    run(engine, host=args.host, port=args.port)
    return 0


def _with_start(cfg, start_s: float):
    """Override the file start offset on every camera, without editing the config."""
    import dataclasses

    cameras = tuple(
        dataclasses.replace(cam, source=dataclasses.replace(cam.source, start_s=start_s))
        for cam in cfg.cameras
    )
    return dataclasses.replace(cfg, cameras=cameras)


def probe_source(spec: SourceSpec, timeout_s: float = 12.0) -> Dict[str, Any]:
    """Try to read one frame and report what came back. Never raises."""
    from .sources import open_source

    result: Dict[str, Any] = {"kind": spec.kind, "ok": False}
    target = spec.url or spec.path
    result["target"] = target
    started = None
    try:
        import time

        source = open_source(spec, camera_id="probe")
        started = time.time()
        for frame in source.frames():
            elapsed = time.time() - started
            h, w = frame.image.shape[:2]
            result.update(
                ok=True,
                width=int(w),
                height=int(h),
                first_frame_s=round(elapsed, 2),
                bytes=int(frame.image.nbytes),
            )
            break
        source.close()
    except Exception as exc:  # a probe reports failures, it does not crash
        result["error"] = f"{type(exc).__name__}: {exc}"
    if started is not None:
        result["elapsed_s"] = round(__import__("time").time() - started, 2)
    if "elapsed_s" in result and result["elapsed_s"] > timeout_s:
        result["ok"] = False
        result["error"] = "timed out"
    return result


def _cmd_sources(args: argparse.Namespace) -> int:
    cfg = load_config(args.config)
    feeds: List[Dict[str, Any]] = [dict(f) for f in cfg.feeds]
    if args.target:
        feeds = [{"id": "target", "name": args.target, "kind": "stream", "url": args.target}]
    if not feeds:
        print("no feeds in the config; add a 'feeds' list or pass a URL", file=sys.stderr)
        return 2
    rows = []
    for feed in feeds:
        spec = SourceSpec(
            kind=feed.get("kind", "stream"),
            url=feed.get("url", ""),
            path=feed.get("path", ""),
            poll_s=float(feed.get("poll_s", 2.0)),
        )
        probe = probe_source(spec, timeout_s=args.timeout)
        rows.append({"feed": feed, "probe": probe})
        mark = "ok  " if probe.get("ok") else "FAIL"
        detail = (
            f"{probe.get('width')}x{probe.get('height')} in {probe.get('first_frame_s')}s"
            if probe.get("ok")
            else probe.get("error", "no frame")
        )
        print(f"[{mark}] {feed.get('id', '?'):8s} {feed.get('kind', 'stream'):6s} {detail}")
        print(f"        {feed.get('name', '')}  {probe.get('target', '')}")
        if feed.get("terms"):
            print(f"        terms: {feed['terms']}")
        if feed.get("live"):
            print(f"        feed type: {feed['live']}")
    if args.json:
        print(json.dumps(rows, indent=2))
    return 0 if all(r["probe"].get("ok") for r in rows) else 1


def _cmd_check(args: argparse.Namespace) -> int:
    from .calibrate import report

    cfg = load_config(args.config)
    print(report(cfg))
    return 0 if all(c.ok for c in check_config(cfg)) else 1


def _cmd_calibrate(args: argparse.Namespace) -> int:
    from .calibrate import build_config, dump_frame, report, stations_from_points, write_config

    if args.frame_out:
        path = dump_frame(args.clip, args.at, args.frame_out)
        print(f"frame written to {path} - trace the carriageway on it, then pass the points back with --points")
        return 0
    if not args.points:
        print("give --points points.json, or --frame-out to dump a frame to trace on", file=sys.stderr)
        return 2
    with open(args.points, "r", encoding="utf-8") as fh:
        traced = json.load(fh)
    points = traced["points"] if isinstance(traced, dict) else traced
    stations = stations_from_points(
        points,
        traced.get("stations") if isinstance(traced, dict) else None,
        traced.get("ruler_m", args.ruler_m) if isinstance(traced, dict) else args.ruler_m,
    )
    config = build_config(
        clip=args.clip, camera_id=args.id, name=args.name, points=points, stations=stations,
        covers_m=traced.get("covers_m") if isinstance(traced, dict) else None,
        lat=args.lat, lon=args.lon, start_s=args.start,
        crossing_m=args.crossing_m, expected_speed_kmh=args.expected_speed,
    )
    out = write_config(config, args.out)
    cfg = load_config(out)
    print(f"config written to {out}")
    print(report(cfg))
    return 0 if all(c.ok for c in check_config(cfg)) else 1


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="pathguard",
        description="Pedestrian-first road conflict detection: a walker's phone, a traffic camera, and the seconds between them.",
    )
    ap.add_argument("--version", action="version", version=f"pathguard {__version__}")
    sub = ap.add_subparsers(dest="command", required=True)

    run = sub.add_parser("run", help="run the loop and serve the phone page and console")
    run.add_argument("--config", default="configs/semi_rural_junction.json")
    run.add_argument("--start", type=float, default=None, help="seconds into the footage")
    run.add_argument("--host", default="127.0.0.1")
    run.add_argument("--port", type=int, default=8090)
    run.set_defaults(func=_cmd_run)

    chk = sub.add_parser("check", help="check a config's calibration without running it")
    chk.add_argument("--config", default="configs/semi_rural_junction.json")
    chk.set_defaults(func=_cmd_check)

    cal = sub.add_parser("calibrate", help="turn a clip and a traced road axis into a config")
    cal.add_argument("--clip", required=True)
    cal.add_argument("--points", default="")
    cal.add_argument("--frame-out", default="", help="write a gridded frame to trace on instead")
    cal.add_argument("--at", type=float, default=1.0, help="seconds into the clip for --frame-out")
    cal.add_argument("--id", default="CAM-1")
    cal.add_argument("--name", default="new junction")
    cal.add_argument("--out", default="configs/new_junction.json")
    cal.add_argument("--ruler-m", type=float, default=None, help="metres per traced segment")
    cal.add_argument("--crossing-m", type=float, default=None)
    cal.add_argument("--expected-speed", type=float, default=45.0)
    cal.add_argument("--lat", type=float, default=None)
    cal.add_argument("--lon", type=float, default=None)
    cal.add_argument("--start", type=float, default=0.0)
    cal.set_defaults(func=_cmd_calibrate)

    src = sub.add_parser("sources", help="check that configured camera feeds load")
    src.add_argument("--config", default="configs/semi_rural_junction.json")
    src.add_argument("--target", default="", help="check one URL instead of the config's feeds")
    src.add_argument("--timeout", type=float, default=12.0)
    src.add_argument("--json", action="store_true")
    src.set_defaults(func=_cmd_sources)
    return ap


def main(argv: List[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return args.func(args)
    except ConfigError as exc:
        print(f"config error: {exc}", file=sys.stderr)
        return 2
    except FileNotFoundError as exc:
        print(f"{exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
