"""Turn a camera off and on while SafeEye runs, from the dashboard or the API.

A paused camera is released by its worker (a webcam's light goes off) until it is turned
on again. The choice is a small file in data/control/, so it survives a restart and needs
no database change. The worker checks it about once a second.
"""
from __future__ import annotations

from pathlib import Path


class CameraControl:
    def __init__(self, data_dir: Path):
        self.dir = Path(data_dir) / "control"

    def _flag(self, camera_id: str) -> Path:
        return self.dir / f"{camera_id}.paused"

    def is_paused(self, camera_id: str) -> bool:
        return self._flag(camera_id).exists()

    def set_paused(self, camera_id: str, paused: bool) -> None:
        flag = self._flag(camera_id)
        if paused:
            self.dir.mkdir(parents=True, exist_ok=True)
            flag.touch()
        else:
            flag.unlink(missing_ok=True)
