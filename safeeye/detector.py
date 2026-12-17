"""YOLO model wrapper: frame in, detections (with tracker ids) out."""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Dict, List

import numpy as np

from .rules import model_capabilities

log = logging.getLogger(__name__)


class Detector:
    def __init__(self, model_path: Path, conf: float = 0.25, iou: float = 0.45, imgsz: int = 640,
                 track: bool = True, tracker: str = "bytetrack.yaml"):
        from ultralytics import YOLO  # imported here so the rest of the package works without torch

        self.model = YOLO(str(model_path))
        self.names = {int(k): str(v) for k, v in self.model.names.items()}
        self.conf, self.iou, self.imgsz = conf, iou, imgsz
        self.track, self.tracker = track, tracker
        log.info("Model loaded: %s (%d classes, tracking=%s)", Path(model_path).name, len(self.names), track)
        caps = model_capabilities(self.names.values())
        if caps["unknown"]:
            log.warning("Model classes the rules do not use: %s", ", ".join(caps["unknown"]))
        if not caps["has_person"]:
            log.warning("Model has no 'person' class: only explicit No-X detections raise violations "
                        "(missing-PPE checks are off). Model v2 fixes this.")

    def detect(self, frame: np.ndarray) -> List[Dict]:
        kwargs = dict(conf=self.conf, iou=self.iou, imgsz=self.imgsz, verbose=False)
        if self.track:
            res = self.model.track(frame, persist=True, tracker=self.tracker, **kwargs)[0]
        else:
            res = self.model.predict(frame, **kwargs)[0]
        boxes = res.boxes
        if boxes is None or len(boxes) == 0:
            return []
        xyxy = boxes.xyxy.cpu().numpy()
        cls = boxes.cls.cpu().numpy().astype(int)
        conf = boxes.conf.cpu().numpy()
        ids = boxes.id.int().cpu().tolist() if boxes.id is not None else [None] * len(cls)
        return [
            {"label": self.names[int(c)].lower(), "conf": float(s), "box": [int(v) for v in b], "track_id": i}
            for b, c, s, i in zip(xyxy, cls, conf, ids)
        ]

    def reset_tracking(self) -> None:
        """Forget tracks (call between unrelated videos)."""
        predictor = getattr(self.model, "predictor", None)
        for t in getattr(predictor, "trackers", None) or []:
            t.reset()
