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
from .db import Store, utcnow
from .report import build_daily_report, last_full_day


class ReviewIn(BaseModel):
    status: Literal["new", "acknowledged", "false_alarm"]


def _safe_file(base: Path, rel: Optional[str]) -> Path:
    """Resolve a stored relative path and refuse anything outside `base`."""
    if not rel:
        raise HTTPException(404, "no file")
    path = (base / rel).resolve()
    if not path.is_relative_to(base.resolve()) or not path.is_file():
        raise HTTPException(404, "file not found")
    return path


def camera_health(cam: dict, stale_s: float, now: datetime) -> dict:
    age = (now - cam["last_frame_at"]).total_seconds() if cam["last_frame_at"] else None
    healthy = cam["status"] == "online" and age is not None and age <= stale_s
    return {"id": cam["id"], "name": cam["name"], "status": cam["status"], "healthy": healthy,
            "last_frame_age_s": round(age, 1) if age is not None else None, "fps": cam["fps"],
            "error": cam["last_error"]}


def create_app(settings: Optional[Settings] = None, store: Optional[Store] = None) -> FastAPI:
    settings = settings or get_settings()
    settings.ensure_dirs()
    store = store or Store(settings.database_url)
    app = FastAPI(title="SafeEye API", version=__version__)

    @app.get("/health")
    def health():
        now = utcnow()
        cams = [camera_health(c, settings.camera_stale_seconds, now) for c in store.list_cameras() if c["enabled"]]
        ok = all(c["healthy"] for c in cams) if cams else False
        return {"status": "ok" if ok else "degraded", "version": __version__, "time": now, "cameras": cams}

    @app.get("/api/cameras")
    def cameras():
        now = utcnow()
        return [{**c, **camera_health(c, settings.camera_stale_seconds, now)} for c in store.list_cameras()]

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
