"""Vehicle detection with a YOLOX ONNX model through onnxruntime.

No torch and no GPU: the model is 35 MB and runs on a laptop CPU. The exported
graph stops before YOLOX's grid decode, so this module does the decode itself.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

import cv2
import numpy as np

COCO_NAMES = {0: "person", 1: "bicycle", 2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}
VEHICLE_CLASS_IDS = (1, 2, 3, 5, 7)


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
    """YOLOX-S (OpenCV Zoo export) with a letterboxed square input."""

    def __init__(
        self,
        model_path: str,
        input_size: int = 640,
        score_threshold: float = 0.30,
        nms_threshold: float = 0.45,
        classes: Optional[Sequence[int]] = None,
        swap_rb: bool = True,
        scale: float = 1.0,
        per_class_nms: bool = True,
        max_boxes: int = 0,
    ) -> None:
        if not os.path.exists(model_path):
            raise FileNotFoundError(
                f"model not found: {model_path}\nrun: python scripts/fetch_model.py"
            )
        import onnxruntime as ort

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 1
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self._session = ort.InferenceSession(
            model_path, opts, providers=["CPUExecutionProvider"]
        )
        self._input_name = self._session.get_inputs()[0].name
        self.input_size = int(input_size)
        self.score_threshold = float(score_threshold)
        self.nms_threshold = float(nms_threshold)
        self.classes = set(classes) if classes is not None else None
        self.swap_rb = swap_rb
        self.scale = scale
        self.per_class_nms = per_class_nms
        self.max_boxes = int(max_boxes)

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

    # -- inference -----------------------------------------------------
    def detect(self, img: np.ndarray) -> List[Detection]:
        if img is None or img.size == 0:
            return []
        h, w = img.shape[:2]
        canvas, s, dx, dy = self._letterbox(img)
        rgb = canvas[:, :, ::-1] if self.swap_rb else canvas
        inp = np.ascontiguousarray(rgb.transpose(2, 0, 1)[None], dtype=np.float32) * self.scale
        out = np.squeeze(self._session.run(None, {self._input_name: inp})[0], 0)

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
        if self.per_class_nms:
            # Two classes can sit on the same pixels - a two-wheeler beside a car
            # - and a class-agnostic NMS throws one of them away.
            keep = cv2.dnn.NMSBoxesBatched(
                rects.tolist(), scores.tolist(), ids.tolist(),
                self.score_threshold, self.nms_threshold,
            )
        else:
            keep = cv2.dnn.NMSBoxes(
                rects.tolist(), scores.tolist(), self.score_threshold, self.nms_threshold
            )
        keep = np.array(keep).flatten()
        if self.max_boxes > 0 and len(keep) > self.max_boxes:
            keep = keep[np.argsort(-scores[keep])][: self.max_boxes]
        if len(keep) == 0:
            return []
        return [
            Detection(
                float(x1[i]), float(y1[i]), float(x2[i]), float(y2[i]),
                float(scores[i]), int(ids[i]), COCO_NAMES.get(int(ids[i]), str(ids[i])),
            )
            for i in keep
        ]

    def _decode_grid(self, out: np.ndarray) -> np.ndarray:
        """YOLOX head output -> (N, 6): cx, cy, w, h, score, class id."""
        n = out.shape[0]
        g = int(round((n * 16.0 / 21.0) ** 0.5))  # g^2 + (g/2)^2 + (g/4)^2 = n
        base = self.input_size // g
        parts = []
        start = 0
        for level in range(3):
            size = g >> level
            count = size * size
            part = out[start : start + count]
            start += count
            stride = base * (2 ** level)
            gx = (np.arange(count) % size).astype(np.float32)
            gy = (np.arange(count) // size).astype(np.float32)
            cx = (part[:, 0] + gx) * stride
            cy = (part[:, 1] + gy) * stride
            bw = np.exp(part[:, 2]) * stride
            bh = np.exp(part[:, 3]) * stride
            cls_scores = part[:, 5:]
            cls_ids = cls_scores.argmax(1)
            score = part[:, 4] * cls_scores[np.arange(count), cls_ids]
            parts.append(np.stack([cx, cy, bw, bh, score, cls_ids.astype(np.float32)], axis=1))
        boxes = np.concatenate(parts, 0)
        keep = boxes[:, 4] >= self.score_threshold
        if self.classes is not None:
            keep &= np.isin(boxes[:, 5].astype(int), list(self.classes))
        return boxes[keep]
