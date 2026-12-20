"""Recorded footage as a camera: sampled, looped, and honest about it."""
from __future__ import annotations

import time
from typing import Iterator, Optional

import cv2

from ..config import SourceSpec
from . import CameraSource, Frame


class FileSource(CameraSource):
    """A local video file read at a target frame rate and looped at the end.

    Sampling at ~6 looks per second of footage keeps a laptop CPU well inside
    real time; the timestamps stay in footage seconds, so a speed computed from
    them is a true speed even when playback is slower than life.
    """

    kind = "file"

    def __init__(self, spec: SourceSpec, camera_id: str = "CAM-1") -> None:
        super().__init__(spec, camera_id)
        self._cap: Optional[cv2.VideoCapture] = None
        self._fps = 0.0
        self._stride = 1
        self._open()

    def _open(self) -> None:
        cap = cv2.VideoCapture(self.spec.path)
        if not cap.isOpened():
            raise RuntimeError(f"cannot open video file: {self.spec.path}")
        self._fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        self._stride = max(1, int(round(self._fps / self.spec.target_fps)))
        if self.spec.start_s:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(self.spec.start_s * self._fps))
        self._cap = cap

    @property
    def label(self) -> str:
        import os

        return f"recorded file: {os.path.basename(self.spec.path)}"

    def frames(self) -> Iterator[Frame]:
        assert self._cap is not None
        index = int(self.spec.start_s * self._fps)
        self._cap.set(cv2.CAP_PROP_POS_FRAMES, index)
        while True:
            if not self._cap.grab():
                self._cap.release()
                self._open()          # loop the clip
                assert self._cap is not None
                index = int(self.spec.start_s * self._fps)
                self._cap.set(cv2.CAP_PROP_POS_FRAMES, index)
                continue
            if index % self._stride:
                index += 1
                continue
            ok, image = self._cap.retrieve()
            if not ok:
                index += 1
                continue
            yield Frame(index=index, t=(index / self._fps) * self.spec.timebase_scale,
                        image=image, wall=time.time())
            index += 1

    def close(self) -> None:
        if self._cap is not None:
            self._cap.release()
            self._cap = None


class RecordedSource(FileSource):
    """A recording of a live public traffic camera.

    Same frames, same detector, same tracker as any video file - the difference
    is what it claims. The frames are a capture of a fixed traffic camera at a
    stated time, so the camera is named and the capture time is shown, and the
    word live is never used for it.
    """

    kind = "recording"
