"""Camera sources behind one interface.

Three kinds of feed, one contract:

    file    a local video file, sampled at a target frame rate and looped
    stream  a live video URL (MJPEG, HLS, RTSP), read frame by frame
    still   a URL that returns one image, re-fetched on an interval

Everything above this package - detection, tracking, risk, the pages - sees
frames and a timestamp, and never asks where they came from. That is what lets
a recorded clip stand in for a live camera without touching the rest of the
system.
"""
from __future__ import annotations

import abc
from dataclasses import dataclass
from typing import Dict, Iterator, Optional

import numpy as np

from ..config import SourceSpec


@dataclass(frozen=True)
class Frame:
    index: int
    t: float          # source time in seconds (footage time for a file, wall time for live)
    image: np.ndarray
    wall: float       # arrival time, for pacing


class CameraSource(abc.ABC):
    """A sequence of frames from one camera."""

    kind: str = "unknown"

    def __init__(self, spec: SourceSpec, camera_id: str = "CAM-1") -> None:
        self.spec = spec
        self.camera_id = camera_id

    @property
    @abc.abstractmethod
    def label(self) -> str:
        """Short human description of where the frames come from."""

    @property
    def is_live(self) -> bool:
        return self.kind in ("stream", "still")

    @abc.abstractmethod
    def frames(self) -> Iterator[Frame]:
        """Yield frames until the source ends or the consumer stops."""

    def close(self) -> None:
        """Release whatever the source holds. Safe to call twice."""

    def describe(self) -> Dict[str, str]:
        return {"kind": self.kind, "label": self.label}


def open_source(spec: SourceSpec, camera_id: str = "CAM-1") -> CameraSource:
    """Build the source that matches a config entry."""
    if spec.kind == "file":
        from .file import FileSource

        return FileSource(spec, camera_id)
    if spec.kind == "recording":
        from .file import RecordedSource

        return RecordedSource(spec, camera_id)
    if spec.kind == "stream":
        from .stream import StreamSource

        return StreamSource(spec, camera_id)
    from .still import StillSource

    return StillSource(spec, camera_id)
