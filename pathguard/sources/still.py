"""A refreshing still image as a camera.

Many public traffic cameras publish a JPEG that is re-rendered every minute
rather than a video stream. That is a real feed, and it is enough to see
whether a road is busy, but it cannot support a speed: two frames a minute
apart are two unrelated pictures. The source says so in its label so nobody
mistakes it for video.
"""
from __future__ import annotations

import time
import urllib.error
import urllib.request
from typing import Iterator, Optional

import cv2
import numpy as np

from ..config import SourceSpec
from . import CameraSource, Frame

USER_AGENT = "PathGuard/1.0 (pedestrian conflict detection; contact: team)"


def fetch_image(url: str, timeout_s: float = 10.0) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        return resp.read()


def decode_image(data: bytes) -> Optional[np.ndarray]:
    buf = np.frombuffer(data, dtype=np.uint8)
    image = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    return image if image is not None and image.size else None


class StillSource(CameraSource):
    """A JPEG endpoint polled on an interval."""

    kind = "still"

    def __init__(self, spec: SourceSpec, camera_id: str = "CAM-1") -> None:
        super().__init__(spec, camera_id)
        self._t0 = 0.0
        self.failures = 0

    @property
    def label(self) -> str:
        return f"refreshing still: {self.spec.url}"

    def frames(self) -> Iterator[Frame]:
        index = 0
        while True:
            try:
                image = decode_image(fetch_image(self.spec.url))
                self.failures = 0
            except (urllib.error.URLError, OSError, ValueError):
                image = None
                self.failures += 1
            now = time.time()
            if image is not None:
                if not self._t0:
                    self._t0 = now
                yield Frame(index=index, t=now - self._t0, image=image, wall=now)
                index += 1
            time.sleep(self.spec.poll_s)
