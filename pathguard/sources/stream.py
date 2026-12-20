"""A live video feed as a camera: MJPEG, HLS or RTSP, with reconnects."""
from __future__ import annotations

import time
from typing import Iterator, Optional

import cv2

from ..config import SourceSpec
from . import CameraSource, Frame


class StreamSource(CameraSource):
    """A network video stream read frame by frame.

    Traffic cameras come and go; a read failure reconnects after a pause
    instead of ending the run. Timestamps are wall-clock seconds since the
    first frame, because a live stream has no footage clock.
    """

    kind = "stream"

    def __init__(self, spec: SourceSpec, camera_id: str = "CAM-1") -> None:
        super().__init__(spec, camera_id)
        self._cap: Optional[cv2.VideoCapture] = None
        self._t0 = 0.0
        self._reconnects = 0
        self.last_error = ""

    def _open(self) -> bool:
        try:
            cap = cv2.VideoCapture(self.spec.url)
        except Exception as exc:                      # noqa: BLE001 - a bad URL must not kill the thread
            self.last_error = f"open failed: {exc}"
            return False
        if not cap.isOpened():
            self.last_error = "open failed: the stream would not open"
            return False
        self._cap = cap
        self.last_error = ""
        return True

    @property
    def label(self) -> str:
        return f"live stream: {self.spec.url}"

    def frames(self) -> Iterator[Frame]:
        index = 0
        while True:
            if self._cap is None and not self._open():
                # Back off, but never give up and never die quietly.
                wait = min(60.0, 2.0 * (2 ** min(self._reconnects, 5)))
                self._reconnects += 1
                print(f"[stream] {self.spec.url}: {self.last_error or 'no frame'}; retrying in {wait:.0f} s",
                      flush=True)
                time.sleep(wait)
                continue
            assert self._cap is not None
            try:
                ok, image = self._cap.read()
            except Exception as exc:                  # noqa: BLE001
                self.last_error = f"read failed: {exc}"
                ok, image = False, None
            if not ok:
                self.last_error = self.last_error or "read failed: no frame"
                self._cap.release()
                self._cap = None
                time.sleep(1.0)
                self._reconnects += 1
                continue
            now = time.time()
            if not self._t0:
                self._t0 = now
            yield Frame(index=index, t=now - self._t0, image=image, wall=now)
            index += 1

    def close(self) -> None:
        if self._cap is not None:
            self._cap.release()
            self._cap = None
