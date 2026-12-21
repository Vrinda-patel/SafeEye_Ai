"""Turning a camera off and on while SafeEye runs (dashboard switch / API)."""
import threading
import time

import cv2
import numpy as np
import pytest
from conftest import StubDetector
from fastapi.testclient import TestClient

from safeeye.api import create_app
from safeeye.cameras import CameraConfig
from safeeye.control import CameraControl
from safeeye.db import Store
from safeeye.worker import Worker


@pytest.fixture
def looping_video(tmp_path, settings):
    path = tmp_path / "loop.mp4"
    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 10, (160, 120))
    for i in range(20):
        w.write(np.full((120, 160, 3), 40 + i, dtype=np.uint8))
    w.release()
    settings.cameras_file.parent.mkdir(parents=True, exist_ok=True)
    settings.cameras_file.write_text(
        f"cameras:\n  - id: vid\n    name: Video\n    loop: true\n    source: '{path.as_posix()}'\n")
    return path


def wait_for(cond, timeout=10.0):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if cond():
            return True
        time.sleep(0.05)
    return False


def test_control_flag_is_remembered(tmp_path):
    c = CameraControl(tmp_path)
    assert not c.is_paused("cam1")
    c.set_paused("cam1", True)
    assert CameraControl(tmp_path).is_paused("cam1")      # survives a restart
    c.set_paused("cam1", False)
    c.set_paused("cam1", False)                            # turning on twice is fine
    assert not c.is_paused("cam1")


def test_camera_turned_off_before_start_is_never_opened(settings, looping_video):
    CameraControl(settings.data_dir).set_paused("vid", True)
    store = Store(settings.database_url)
    worker = Worker("vid", settings, detector=StubDetector(lambda i: []), store=store, notifiers=[], max_seconds=1.5)
    assert worker.run() == 0
    assert worker.frames_total == 0


def test_camera_can_be_turned_off_and_on_while_running(settings, looping_video):
    store, control = Store(settings.database_url), CameraControl(settings.data_dir)
    worker = Worker("vid", settings, detector=StubDetector(lambda i: []), store=store, notifiers=[], max_seconds=30)
    thread = threading.Thread(target=worker.run)
    thread.start()
    try:
        assert wait_for(lambda: worker.frames_total > 5)
        control.set_paused("vid", True)
        assert wait_for(lambda: store.get_camera("vid")["status"] == "paused")
        assert not (settings.live_dir / "vid.jpg").exists()   # no stale picture on the dashboard
        frozen = worker.frames_total
        time.sleep(1.5)
        assert worker.frames_total == frozen                   # camera released: no frames read
        control.set_paused("vid", False)
        assert wait_for(lambda: worker.frames_total > frozen + 5)
        assert store.get_camera("vid")["status"] == "online"
    finally:
        worker.stop.set()
        thread.join(10)
    assert not thread.is_alive()


def test_power_api_and_health(settings):
    store = Store(settings.database_url)
    store.sync_camera("Test", CameraConfig(id="cam1", name="Gate", source=0))
    client = TestClient(create_app(settings, store))
    assert client.post("/api/cameras/nope/power", json={"on": False}).status_code == 404
    assert client.post("/api/cameras/cam1/power", json={"on": False}).json() == {"id": "cam1", "on": False}
    cam = client.get("/api/cameras").json()[0]
    assert cam["paused"] is True and cam["status"] == "paused" and cam["healthy"] is False
    client.post("/api/cameras/cam1/power", json={"on": True})
    assert client.get("/api/cameras").json()[0]["paused"] is False
