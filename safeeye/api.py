"""HTTP API (FastAPI). The future mobile/web UI (Phase 3) will use this.

    python -m safeeye api      ->  http://127.0.0.1:8000/docs

Listens on localhost only by default: there is no login yet (Phase 3).
"""
from __future__ import annotations

from datetime import date, datetime, timedelta
from pathlib import Path
from typing import List, Literal, Optional

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse
from pydantic import BaseModel

from . import __version__
from .cameras import load_cameras
from .config import Settings, get_settings
from .control import CameraControl
from .db import Store, utcnow
from .maintenance import delete_events
from .report import build_daily_report, last_full_day


class ReviewIn(BaseModel):
    status: Literal["new", "acknowledged", "false_alarm"]


class PowerIn(BaseModel):
    on: bool


def _safe_file(base: Path, rel: Optional[str]) -> Path:
    """Resolve a stored relative path and refuse anything outside `base`."""
    if not rel:
        raise HTTPException(404, "no file")
    path = (base / rel).resolve()
    if not path.is_relative_to(base.resolve()) or not path.is_file():
        raise HTTPException(404, "file not found")
    return path


def camera_health(cam: dict, stale_s: float, now: datetime, paused: bool = False) -> dict:
    age = (now - cam["last_frame_at"]).total_seconds() if cam["last_frame_at"] else None
    healthy = not paused and cam["status"] == "online" and age is not None and age <= stale_s
    return {"id": cam["id"], "name": cam["name"], "status": "paused" if paused else cam["status"],
            "healthy": healthy, "paused": paused,
            "last_frame_age_s": round(age, 1) if age is not None else None, "fps": cam["fps"],
            "error": cam["last_error"]}


def create_app(settings: Optional[Settings] = None, store: Optional[Store] = None) -> FastAPI:
    settings = settings or get_settings()
    settings.ensure_dirs()
    store = store or Store(settings.database_url)
    control = CameraControl(settings.data_dir)
    app = FastAPI(title="SafeEye API", version=__version__)

    def health_of(c: dict, now: datetime) -> dict:
        return camera_health(c, settings.camera_stale_seconds, now, control.is_paused(c["id"]))

    @app.get("/health")
    def health():
        now = utcnow()
        cams = [health_of(c, now) for c in store.list_cameras() if c["enabled"]]
        active = [c for c in cams if not c["paused"]]  # a camera turned off on purpose is not a fault
        ok = bool(active) and all(c["healthy"] for c in active)
        return {"status": "ok" if ok else "degraded", "version": __version__, "time": now, "cameras": cams}

    @app.get("/api/cameras")
    def cameras():
        now = utcnow()
        return [{**c, **health_of(c, now)} for c in store.list_cameras()]

    @app.post("/api/cameras/{camera_id}/power")
    def power(camera_id: str, body: PowerIn):
        """Turn a camera off (the worker releases it) or on again. Remembered across restarts."""
        if store.get_camera(camera_id) is None:
            raise HTTPException(404, "camera not found")
        control.set_paused(camera_id, not body.on)
        return {"id": camera_id, "on": body.on}

    @app.get("/api/cameras/{camera_id}/live.jpg")
    def live_frame(camera_id: str):
        if store.get_camera(camera_id) is None:
            raise HTTPException(404, "camera not found")
        return FileResponse(_safe_file(settings.live_dir, f"{camera_id}.jpg"), media_type="image/jpeg",
                            headers={"Cache-Control": "no-store"})

    @app.get("/api/events")
    def events(camera_id: Optional[str] = None, type: Optional[str] = None,
               status: Optional[Literal["new", "acknowledged", "false_alarm"]] = None,
               hours: Optional[float] = Query(None, gt=0), limit: int = Query(100, ge=1, le=1000),
               offset: int = Query(0, ge=0)) -> List[dict]:
        since = utcnow() - timedelta(hours=hours) if hours else None
        return store.list_events(camera_id, type, status, since, limit, offset)

    @app.get("/api/events/{event_id}")
    def event(event_id: int):
        e = store.get_event(event_id)
        if e is None:
            raise HTTPException(404, "event not found")
        return {**e, "alerts": store.list_alerts(event_id)}

    @app.post("/api/events/{event_id}/review")
    def review(event_id: int, body: ReviewIn):
        if not store.review_event(event_id, body.status):
            raise HTTPException(404, "event not found")
        return store.get_event(event_id)

    @app.delete("/api/events/{event_id}", status_code=204)
    def delete_event(event_id: int):
        """Delete an event, its alert records and its snapshot."""
        if not delete_events(settings, store, [event_id]):
            raise HTTPException(404, "event not found")

    @app.get("/api/events/{event_id}/snapshot")
    def snapshot(event_id: int):
        e = store.get_event(event_id)
        if e is None:
            raise HTTPException(404, "event not found")
        return FileResponse(_safe_file(settings.data_dir, e["snapshot_path"]), media_type="image/jpeg")

    @app.get("/api/stats")
    def stats(hours: float = Query(24, gt=0)):
        return store.stats(utcnow() - timedelta(hours=hours))

    @app.get("/api/reports/daily")
    def daily_report(day: Optional[date] = Query(None, description="site day, YYYY-MM-DD; default: the last full one")):
        site = load_cameras(settings.cameras_file).site
        return build_daily_report(store, site, day or last_full_day(site, datetime.now()))

    return app
