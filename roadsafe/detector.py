"""Vehicle / pedestrian detection with a YOLOX ONNX model through OpenCV DNN.

No torch, no GPU: the model is 35 MB and runs on CPU. Everything here is
deliberately small so the whole pipeline fits on a laptop.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from typing import List, Sequence, Tuple

import cv2
import numpy as np

# COCO class ids we care about, mapped to short names.
COCO_VEHICLE_CLASSES = {1: "bicycle", 2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}
COCO_PERSON = 0
COCO_NAMES = {0: "person", 1: "bicycle", 2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}


@dataclass
class Detection:
    x1: float
    y1: float
    x2: float
    y2: float
    score: float
    class_id: int
    class_name: str

    @property
    def box(self) -> Tuple[float, float, float, float]:
        return (self.x1, self.y1, self.x2, self.y2)

    @property
    def centre(self) -> Tuple[float, float]:
        return ((self.x1 + self.x2) / 2.0, (self.y1 + self.y2) / 2.0)

    @property
    def ground_point(self) -> Tuple[float, float]:
        """Bottom-centre of the box: the point that touches the road."""
        return ((self.x1 + self.x2) / 2.0, self.y2)

    @property
    def area(self) -> float:
        return max(0.0, self.x2 - self.x1) * max(0.0, self.y2 - self.y1)


class Detector:
    """YOLOX (OpenCV Zoo export) with letterboxed square input.

    The exported graph stops before YOLOX's grid/stride decode, so this class
    does the decode itself. Input scaling is 1.0 (raw 0-255) because the
    normalisation is baked into the graph.
    """

    def __init__(
        self,
        model_path: str,
        input_size: int = 640,
        score_threshold: float = 0.35,
        nms_threshold: float = 0.45,
        classes: Sequence[int] | None = None,
        swap_rb: bool = True,
        scale: float = 1.0,
        backend: str = "onnxruntime",
    ) -> None:
        if not os.path.exists(model_path):
            raise FileNotFoundError(
                f"model not found: {model_path}\nrun: python scripts/fetch_model.py"
            )
        self.backend = backend
        self._session = None
        self.net = None
        if backend == "onnxruntime":
            import onnxruntime as ort
            opts = ort.SessionOptions()
            opts.intra_op_num_threads = 1
            opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            self._session = ort.InferenceSession(model_path, opts, providers=["CPUExecutionProvider"])
            self._input_name = self._session.get_inputs()[0].name
        else:
            self.net = cv2.dnn.readNetFromONNX(model_path)
            self.net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
        self.input_size = input_size
        self.score_threshold = score_threshold
        self.nms_threshold = nms_threshold
        self.classes = set(classes) if classes is not None else None
        self.swap_rb = swap_rb
        self.scale = scale

    # -- preprocessing -------------------------------------------------
    def _letterbox(self, img: np.ndarray) -> Tuple[np.ndarray, float, int, int]:
        h, w = img.shape[:2]
        s = min(self.input_size / w, self.input_size / h)
        nw, nh = int(round(w * s)), int(round(h * s))
        resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
        canvas = np.full((self.input_size, self.input_size, 3), 114, dtype=np.uint8)
        dx, dy = (self.input_size - nw) // 2, (self.input_size - nh) // 2
        canvas[dy : dy + nh, dx : dx + nw] = resized
        return canvas, s, dx, dy

    def detect(self, img: np.ndarray) -> List[Detection]:
        if img is None or img.size == 0:
            return []
        h, w = img.shape[:2]
        canvas, s, dx, dy = self._letterbox(img)
        blob = cv2.dnn.blobFromImage(
            canvas, self.scale, (self.input_size, self.input_size),
            swapRB=self.swap_rb, crop=False,
        )
        if self._session is not None:
            rgb = canvas[:, :, ::-1] if self.swap_rb else canvas
            inp = np.ascontiguousarray(rgb.transpose(2, 0, 1)[None], dtype=np.float32)
            out = np.squeeze(self._session.run(None, {self._input_name: inp})[0], 0)
        else:
            self.net.setInput(blob)
            out = np.squeeze(self.net.forward(), 0)  # (anchors, 5 + classes)
        decoded = self._decode_grid(out)
        if len(decoded) == 0:
            return []

        cx = (decoded[:, 0] - dx) / s
        cy = (decoded[:, 1] - dy) / s
        bw = decoded[:, 2] / s
        bh = decoded[:, 3] / s
        scores = decoded[:, 4]
        ids = decoded[:, 5].astype(int)

        x1 = np.clip(cx - bw / 2, 0, w - 1)
        y1 = np.clip(cy - bh / 2, 0, h - 1)
        x2 = np.clip(cx + bw / 2, 0, w - 1)
        y2 = np.clip(cy + bh / 2, 0, h - 1)

        rects = np.stack([x1, y1, x2 - x1, y2 - y1], axis=1)
        nms_idx = cv2.dnn.NMSBoxes(
            rects.tolist(), scores.tolist(), self.score_threshold, self.nms_threshold
        )
        dets: List[Detection] = []
        if len(nms_idx) == 0:
            return dets
        for i in np.array(nms_idx).flatten():
            cid = int(ids[i])
            dets.append(
                Detection(
                    float(x1[i]), float(y1[i]), float(x2[i]), float(y2[i]),
                    float(scores[i]), cid, COCO_NAMES.get(cid, str(cid)),
                )
            )
        return dets

    def _decode_grid(self, out: np.ndarray) -> np.ndarray:
        """YOLOX head output -> (N, 6): cx, cy, w, h, score, class id."""
        n = out.shape[0]
        g = int(round((n * 16.0 / 21.0) ** 0.5))  # g*g + (g/2)^2 + (g/4)^2 = n
        base = self.input_size // g
        parts = []
        start = 0
        for level in range(3):
            size = g >> level
            count = size * size
            part = out[start : start + count]
            start += count
            st = base * (2 ** level)
            gx = (np.arange(count) % size).astype(np.float32)
            gy = (np.arange(count) // size).astype(np.float32)
            cx = (part[:, 0] + gx) * st
            cy = (part[:, 1] + gy) * st
            bw = np.exp(part[:, 2]) * st
            bh = np.exp(part[:, 3]) * st
            cls_scores = part[:, 5:]
            cls_ids = cls_scores.argmax(1)
            score = part[:, 4] * cls_scores[np.arange(count), cls_ids]
            parts.append(
                np.stack([cx, cy, bw, bh, score, cls_ids.astype(np.float32)], axis=1)
            )
        allb = np.concatenate(parts, 0)
        keep = allb[:, 4] >= self.score_threshold
        if self.classes is not None:
            keep &= np.isin(allb[:, 5].astype(int), list(self.classes))
        return allb[keep]


def filter_to_region(dets: Sequence[Detection], region: Tuple[int, int, int, int]) -> List[Detection]:
    """Keep detections whose ground point falls inside (x, y, w, h)."""
    rx, ry, rw, rh = region
    out = []
    for d in dets:
        gx, gy = d.ground_point
        if rx <= gx < rx + rw and ry <= gy < ry + rh:
            out.append(d)
    return out
