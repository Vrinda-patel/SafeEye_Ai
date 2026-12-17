"""Frame sources: webcam, RTSP/HTTP stream, or video file.

Live sources (webcam, stream) are read by a background thread that keeps only
the newest frame, so a slow model never builds up a delay.
Video files are read frame by frame and use the video's own timestamps, so
tests are repeatable and can run faster than real time.
"""
from __future__ import annotations

import logging
import platform
import threading
import time
from typing import Optional, Tuple, Union

import cv2
import numpy as np

log = logging.getLogger(__name__)

Frame = Tuple[bool, Optional[np.ndarray], float]


class SourceError(RuntimeError):
    pass


class FileSource:
    live = False

    def __init__(self, path: str, process_fps: float, loop: bool = False):
        self.path, self.process_fps, self.loop = path, process_fps, loop
        self.cap: Optional[cv2.VideoCapture] = None
        self.ended = False
        self._offset = 0.0
        self.frame_count = 0

    def open(self) -> None:
        self.cap = cv2.VideoCapture(self.path)
        if not self.cap.isOpened():
            raise SourceError(f"cannot open video file {self.path}")
        self.fps = self.cap.get(cv2.CAP_PROP_FPS) or 25.0
        self.total = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        self.stride = max(1, round(self.fps / self.process_fps)) if self.process_fps > 0 else 1
        self._idx = 0

    def read(self) -> Frame:
        assert self.cap is not None
        for _ in range(self.stride - 1):  # skip frames to reach process_fps
            if not self.cap.grab():
                break
            self._idx += 1
        ok, frame = self.cap.read()
        if not ok:
            if self.loop and self._idx > 0:
                self._offset += self._idx / self.fps
                self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                self._idx = 0
                ok, frame = self.cap.read()
            if not ok:
                self.ended = True
                return False, None, 0.0
        t = self._offset + self._idx / self.fps
        self._idx += 1
        self.frame_count += 1
        return True, frame, t

    @property
    def progress(self) -> float:
        return min(1.0, self._idx / self.total) if self.total else 0.0

    def close(self) -> None:
        if self.cap is not None:
            self.cap.release()
            self.cap = None


class LiveSource:
    live = True
    ended = False

    def __init__(self, source: Union[int, str], read_timeout: float = 10.0):
        self.source, self.read_timeout = source, read_timeout
        self.cap: Optional[cv2.VideoCapture] = None
        self._frame: Optional[np.ndarray] = None
        self._frame_t = 0.0
        self._seq = 0
        self._last_seq = 0
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self.frame_count = 0

    def open(self) -> None:
        if isinstance(self.source, int):
            # DirectShow opens webcams much faster than the default backend on Windows.
            api = cv2.CAP_DSHOW if platform.system() == "Windows" else cv2.CAP_ANY
            self.cap = cv2.VideoCapture(self.source, api)
        else:
            self.cap = cv2.VideoCapture(self.source, cv2.CAP_FFMPEG)
        if not self.cap.isOpened():
            raise SourceError(f"cannot open camera {self._label()}")
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        self._stop.clear()
        self._frame_t = time.monotonic()
        self._thread = threading.Thread(target=self._reader, name="frame-reader", daemon=True)
        self._thread.start()

    def _label(self) -> str:
        import re
        return re.sub(r"//[^/@]+@", "//***@", str(self.source))

    def _reader(self) -> None:
        while not self._stop.is_set():
            ok, frame = self.cap.read() if self.cap is not None else (False, None)
            if not ok:
                time.sleep(0.05)
                continue
            with self._lock:
                self._frame, self._frame_t = frame, time.monotonic()
                self._seq += 1

    def read(self) -> Frame:
        """Newest frame not returned before. Raises SourceError if the camera stops sending."""
        deadline = time.monotonic() + self.read_timeout
        while time.monotonic() < deadline:
            with self._lock:
                if self._seq != self._last_seq and self._frame is not None:
                    self._last_seq = self._seq
                    self.frame_count += 1
                    return True, self._frame, self._frame_t
            time.sleep(0.005)
        raise SourceError(f"no frames from {self._label()} for {self.read_timeout:.0f}s")

    def close(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=3)
        if self.cap is not None:
            self.cap.release()
            self.cap = None


def open_source(source: Union[int, str], is_file: bool, process_fps: float, loop: bool = False):
    if is_file:
        return FileSource(str(source), process_fps, loop)
    return LiveSource(source)
