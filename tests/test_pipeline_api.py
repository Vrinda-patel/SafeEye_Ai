"""Pipeline + database + alerts + API, with a stub detector (no model needed)."""
from datetime import timedelta

import cv2
import numpy as np
import pytest
from conftest import FakeNotifier, StubDetector, det
from fastapi.testclient import TestClient

from safeeye.api import create_app
from safeeye.cameras import CameraConfig, CamerasFile
from safeeye.db import Store, utcnow
from safeeye.maintenance import cleanup_snapshots
from safeeye.notify import AlertDispatcher
from safeeye.pipeline import MemorySink, Pipeline
from safeeye.worker import Worker

FRAME = np.zeros((480, 640, 3), dtype=np.uint8)
HEAD = [100, 100, 150, 150]


def no_helmet(track_id=1):
    return lambda i: [det("No-Helmet", HEAD, 0.8, track_id)]


def make_store(settings):
    store = Store(settings.database_url)
    store.sync_camera("Test site", CameraConfig(id="cam1", name="Gate", source=0))
    return store


def feed(pipeline, n, fps=5.0):
    events = []
    t0 = utcnow()
    for i in range(n):
        t = i / fps
        events += pipeline.process(FRAME, t, t0 + timedelta(seconds=t)).events
    return events


def test_pipeline_one_event_with_snapshot_and_alert(settings):
    store = make_store(settings)
    notifier = FakeNotifier()
    dispatcher = AlertDispatcher(store, [notifier], cooldown_s=120)
    cam = CameraConfig(id="cam1", name="Gate", source=0)
    p = Pipeline(cam, settings, StubDetector(no_helmet()), store, dispatcher)

    events = feed(p, 50)  # 10 seconds of the same violation
    dispatcher.shutdown(wait=True)

    assert len(events) == 1
    stored = store.list_events()
    assert len(stored) == 1 and stored[0]["type"] == "No Helmet" and stored[0]["status"] == "new"
    assert (settings.data_dir / stored[0]["snapshot_path"]).is_file()
    assert len(notifier.sent) == 1
    assert store.list_alerts(stored[0]["id"])[0]["status"] == "sent"


def test_alert_failure_is_recorded_and_does_not_crash(settings):
    store = make_store(settings)
    dispatcher = AlertDispatcher(store, [FakeNotifier(fail=True)])
    p = Pipeline(CameraConfig(id="cam1", name="Gate", source=0), settings, StubDetector(no_helmet()), store, dispatcher)
    feed(p, 30)
    dispatcher.shutdown(wait=True)
    alerts = store.list_alerts(store.list_events()[0]["id"])
    assert alerts[0]["status"] == "failed" and "smtp down" in alerts[0]["error"]


def test_alert_cooldown_limits_alerts_not_events(settings):
    store = make_store(settings)
    notifier = FakeNotifier()
    dispatcher = AlertDispatcher(store, [notifier], cooldown_s=120)
    def two_people(i):
        return [det("No-Helmet", HEAD, 0.8, 1), det("No-Helmet", [400, 100, 450, 150], 0.8, 2)]

    p = Pipeline(CameraConfig(id="cam1", name="Gate", source=0), settings, StubDetector(two_people), store, dispatcher)
    feed(p, 30)
    dispatcher.shutdown(wait=True)
    assert len(store.list_events()) == 2   # both people recorded
    assert len(notifier.sent) == 1         # but only one alert within the cooldown


def test_ignored_zone_produces_no_events(settings):
    cam = CameraConfig.model_validate({"id": "cam1", "name": "Gate", "source": 0, "zones": [
        {"name": "office", "polygon": [[0, 0], [0.5, 0], [0.5, 1], [0, 1]], "ignore": True}]})
    sink = MemorySink()
    p = Pipeline(cam, settings, StubDetector(no_helmet()), sink, save_snapshots=False)
    feed(p, 30)
    assert sink.events == []


def test_api_events_review_snapshot_and_health(settings):
    store = make_store(settings)
    p = Pipeline(CameraConfig(id="cam1", name="Gate", source=0), settings, StubDetector(no_helmet()), store)
    feed(p, 30)
    client = TestClient(create_app(settings, store))

    events = client.get("/api/events").json()
    assert len(events) == 1
    eid = events[0]["id"]
    assert client.get(f"/api/events/{eid}/snapshot").headers["content-type"] == "image/jpeg"

    r = client.post(f"/api/events/{eid}/review", json={"status": "false_alarm"})
    assert r.status_code == 200 and r.json()["status"] == "false_alarm"
    assert client.post(f"/api/events/{eid}/review", json={"status": "bogus"}).status_code == 422
    assert client.get("/api/events?status=false_alarm").json()[0]["id"] == eid
    assert client.get("/api/stats").json()["by_status"]["false_alarm"] == 1
    assert client.get("/api/events/9999").status_code == 404

    assert client.get("/health").json()["status"] == "degraded"  # no heartbeat yet
    store.update_camera_status("cam1", "online", fps=5, frame_at=utcnow())
    assert client.get("/health").json()["status"] == "ok"


def test_api_refuses_paths_outside_data_dir(settings):
    store = make_store(settings)
    eid = store.add_event("cam1", {"type": "No Helmet", "item": "helmet", "reason": "detected", "box": HEAD},
                          utcnow(), utcnow(), "../../secret.txt")
    (settings.data_dir.parent / "secret.txt").write_text("x")
    client = TestClient(create_app(settings, store))
    assert client.get(f"/api/events/{eid}/snapshot").status_code == 404
    assert client.get("/api/cameras/..%2F..%2Fsecret/live.jpg").status_code == 404


@pytest.fixture
def demo_video(tmp_path):
    path = tmp_path / "demo.mp4"
    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 10, (320, 240))
    for i in range(80):  # 8 seconds
        frame = np.full((240, 320, 3), 40 + i, dtype=np.uint8)
        w.write(frame)
    w.release()
    return path


def test_worker_runs_a_video_file_end_to_end(settings, demo_video):
    settings.cameras_file.parent.mkdir(parents=True, exist_ok=True)
    settings.cameras_file.write_text(
        f"site: {{name: Test}}\ncameras:\n  - id: vid\n    name: Video\n    source: '{demo_video.as_posix()}'\n")
    store = Store(settings.database_url)
    worker = Worker("vid", settings, detector=StubDetector(no_helmet()), store=store, notifiers=[])
    assert worker.run() == 0
    cam = store.get_camera("vid")
    assert cam["status"] == "finished"
    assert worker.frames_total == 40       # 8s at 5 fps processing
    assert len(store.list_events()) == 1
    assert (settings.live_dir / "vid.jpg").is_file()


def test_worker_retries_unavailable_camera_then_stops(settings):
    settings.cameras_file.parent.mkdir(parents=True, exist_ok=True)
    settings.cameras_file.write_text(
        "cameras:\n  - id: gone\n    name: Missing stream\n    source: 'rtsp://127.0.0.1:9/none'\n")
    store = Store(settings.database_url)
    worker = Worker("gone", settings, detector=StubDetector(lambda i: []), store=store, notifiers=[],
                    max_seconds=3)
    assert worker.run() == 0
    assert store.get_camera("gone")["status"] == "stopped"


def test_config_validation():
    with pytest.raises(ValueError):
        CamerasFile.model_validate({"cameras": [{"id": "a", "name": "A", "source": 0},
                                                {"id": "a", "name": "B", "source": 1}]})
    with pytest.raises(ValueError):
        CameraConfig.model_validate({"id": "a", "name": "A", "source": 0, "checked_ppe": ["hat"]})
    with pytest.raises(ValueError):
        CameraConfig.model_validate({"id": "a", "name": "A", "source": 0,
                                     "zones": [{"name": "z", "polygon": [[0, 0], [2, 0], [0, 1]]}]})
    cam = CameraConfig(id="a", name="A", source="rtsp://admin:secret@10.0.0.5/live")
    assert "secret" not in cam.display_source


def test_example_config_is_valid():
    from safeeye.cameras import EXAMPLE_FILE, load_cameras
    cfg = load_cameras(EXAMPLE_FILE)
    assert {c.id for c in cfg.cameras} >= {"webcam", "demo-video", "phone"}


def test_cleanup_removes_only_old_day_folders(settings):
    from datetime import date
    settings.ensure_dirs()
    for name in ("2026-01-01", "2026-12-10", "not-a-day"):
        (settings.snapshots_dir / name).mkdir()
    assert cleanup_snapshots(settings, today=date(2026, 12, 18)) == 1
    assert sorted(p.name for p in settings.snapshots_dir.iterdir()) == ["2026-12-10", "not-a-day"]
