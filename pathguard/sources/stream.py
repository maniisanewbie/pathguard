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

    def _open(self) -> bool:
        cap = cv2.VideoCapture(self.spec.url)
        if not cap.isOpened():
            return False
        self._cap = cap
        return True

    @property
    def label(self) -> str:
        return f"live stream: {self.spec.url}"

    def frames(self) -> Iterator[Frame]:
        index = 0
        while True:
            if self._cap is None and not self._open():
                time.sleep(2.0)
                self._reconnects += 1
                continue
            assert self._cap is not None
            ok, image = self._cap.read()
            if not ok:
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
