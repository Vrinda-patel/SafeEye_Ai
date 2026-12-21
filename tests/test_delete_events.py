"""Deleting events: the row, its alert records and its snapshot go; nothing outside data/ is touched."""
from datetime import timedelta

from fastapi.testclient import TestClient

from safeeye.api import create_app
from safeeye.cameras import CameraConfig
from safeeye.db import Store, utcnow
from safeeye.maintenance import delete_events

V = {"zone": None, "type": "No-Helmet", "item": "helmet", "reason": "detected", "box": [0, 0, 10, 10], "conf": 0.8}


def make(settings, snapshot=None):
    store = Store(settings.database_url)
    store.sync_camera("Test", CameraConfig(id="cam1", name="Gate", source=0))
    now = utcnow()
    event_id = store.add_event("cam1", V, now - timedelta(seconds=3), now, snapshot)
    store.add_alert(event_id, "telegram", "sent")
    return store, event_id


def test_delete_removes_event_alerts_and_snapshot(settings):
    rel = "snapshots/2026-12-22/x.jpg"
    (settings.data_dir / rel).parent.mkdir(parents=True, exist_ok=True)
    (settings.data_dir / rel).write_bytes(b"jpg")
    store, event_id = make(settings, rel)
    other = store.add_event("cam1", V, utcnow(), utcnow(), None)

    assert delete_events(settings, store, [event_id, 9999]) == [event_id]   # unknown ids are ignored
    assert store.get_event(event_id) is None and store.list_alerts(event_id) == []
    assert not (settings.data_dir / rel).exists()
    assert store.get_event(other) is not None                               # others are kept
    assert delete_events(settings, store, []) == []


def test_delete_never_touches_files_outside_the_data_folder(settings, tmp_path):
    outside = tmp_path / "important.txt"
    outside.write_text("keep me")
    store, event_id = make(settings, "../important.txt")
    assert delete_events(settings, store, [event_id]) == [event_id]
    assert outside.exists()


def test_delete_api(settings):
    store, event_id = make(settings)
    client = TestClient(create_app(settings, store))
    assert client.delete(f"/api/events/{event_id}").status_code == 204
    assert client.get(f"/api/events/{event_id}").status_code == 404
    assert client.delete(f"/api/events/{event_id}").status_code == 404
