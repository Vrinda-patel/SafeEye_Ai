"""Drawing boxes on frames and blurring faces in saved images."""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Dict, List, Optional

import cv2
import numpy as np

from .rules import canonical_label

log = logging.getLogger(__name__)

RED, GREEN, BLUE, AMBER = (40, 40, 230), (60, 180, 75), (230, 140, 40), (0, 190, 255)
MAX_SIDE = 1280  # frames larger than this are downscaled (saves CPU and disk)


def limit_size(frame: np.ndarray, max_side: int = MAX_SIDE) -> np.ndarray:
    h, w = frame.shape[:2]
    if max(h, w) <= max_side:
        return frame
    scale = max_side / float(max(h, w))
    return cv2.resize(frame, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)


def _color(label: str):
    c = canonical_label(label) or ""
    if c.startswith("no_"):
        return RED
    if c == "person":
        return BLUE
    return GREEN if c else AMBER


def draw_detections(frame: np.ndarray, detections: List[Dict],
                    highlight: Optional[List[int]] = None, title: Optional[str] = None) -> np.ndarray:
    out = frame.copy()
    for d in detections:
        x1, y1, x2, y2 = d["box"]
        color = _color(d["label"])
        cv2.rectangle(out, (x1, y1), (x2, y2), color, 2)
        caption = f"{d['label']} {d.get('conf', 0):.2f}"
        (tw, th), _ = cv2.getTextSize(caption, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        cv2.rectangle(out, (x1, max(0, y1 - th - 6)), (x1 + tw + 4, y1), color, -1)
        cv2.putText(out, caption, (x1 + 2, y1 - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    if highlight:
        x1, y1, x2, y2 = highlight
        cv2.rectangle(out, (x1 - 4, y1 - 4), (x2 + 4, y2 + 4), RED, 4)
    if title:
        cv2.rectangle(out, (0, 0), (out.shape[1], 30), (0, 0, 0), -1)
        cv2.putText(out, title, (8, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
    return out


FACE_MODEL = Path(__file__).resolve().parent.parent / "model" / "face_detection_yunet_2023mar.onnx"
_face_detector = None
_face_warned = False


def _get_face_detector():
    """YuNet face detector (OpenCV model zoo, MIT licence). None if unavailable."""
    global _face_detector, _face_warned
    if _face_detector is None and not _face_warned:
        try:
            _face_detector = cv2.FaceDetectorYN.create(str(FACE_MODEL), "", (320, 320), 0.6, 0.3, 5000)
        except Exception as e:  # missing file or old OpenCV
            _face_warned = True
            log.warning("Face detector not available (%s); faces will NOT be blurred", e)
    return _face_detector


def blur_faces(img: np.ndarray, max_side: int = 640) -> int:
    """Blur faces in place. Returns how many were blurred.

    Detection runs on a downscaled copy (YuNet works best up to ~640 px), then
    the boxes are scaled back. It can miss very small or turned-away faces.
    """
    detector = _get_face_detector()
    if detector is None:
        return 0
    h, w = img.shape[:2]
    scale = min(1.0, max_side / float(max(h, w)))
    small = cv2.resize(img, (int(w * scale), int(h * scale))) if scale < 1.0 else img
    detector.setInputSize((small.shape[1], small.shape[0]))
    _, faces = detector.detect(small)
    if faces is None:
        return 0
    for f in faces:
        x, y, fw, fh = (f[:4] / scale).astype(int)
        pad = int(0.2 * max(fw, fh))
        x1, y1 = max(0, x - pad), max(0, y - pad)
        x2, y2 = min(w, x + fw + pad), min(h, y + fh + pad)
        if x2 <= x1 or y2 <= y1:
            continue
        # Pixelate (6x6 blocks): stronger anonymisation than a Gaussian blur.
        roi = cv2.resize(img[y1:y2, x1:x2], (6, 6), interpolation=cv2.INTER_AREA)
        img[y1:y2, x1:x2] = cv2.resize(roi, (x2 - x1, y2 - y1), interpolation=cv2.INTER_NEAREST)
    return len(faces)


def write_jpeg_atomic(path: Path, img: np.ndarray, quality: int = 85) -> None:
    """Write via a temp file + rename, so readers never see a half-written image."""
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise IOError(f"could not encode {path.name}")
    tmp = path.with_suffix(".tmp")
    tmp.write_bytes(buf.tobytes())
    tmp.replace(path)
