"""Database: SQLAlchemy models and the Store used by the worker, API and UI.

SQLite (WAL mode) on one PC; the same code works with Postgres later by
changing SAFEEYE_DATABASE_URL. Times are stored in UTC.
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Dict, List, Optional

from sqlalchemy import (JSON, Boolean, DateTime, Float, ForeignKey, Integer, String, Text,
                        create_engine, delete, event, func, select)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, sessionmaker

EVENT_STATUSES = ("new", "acknowledged", "false_alarm")


def utcnow() -> datetime:
    return datetime.now(timezone.utc).replace(tzinfo=None)


def to_local(dt: Optional[datetime]) -> Optional[datetime]:
    """UTC (naive, as stored) -> local time of this PC, for display."""
    return dt.replace(tzinfo=timezone.utc).astimezone().replace(tzinfo=None) if dt else None


def local_to_utc(dt: datetime) -> datetime:
    """Local time of this PC (naive) -> UTC (naive, as stored)."""
    return dt.astimezone(timezone.utc).replace(tzinfo=None)


class Base(DeclarativeBase):
    pass


class Site(Base):
    __tablename__ = "sites"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    name: Mapped[str] = mapped_column(String(200), unique=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow)


class Camera(Base):
    __tablename__ = "cameras"
    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    site_id: Mapped[int] = mapped_column(ForeignKey("sites.id"))
    name: Mapped[str] = mapped_column(String(200))
    source: Mapped[str] = mapped_column(String(500))  # passwords removed
    enabled: Mapped[bool] = mapped_column(Boolean, default=True)
    status: Mapped[str] = mapped_column(String(20), default="unknown")
    fps: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    last_frame_at: Mapped[Optional[datetime]] = mapped_column(DateTime, nullable=True)
    last_error: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    updated_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow)


class ZoneRow(Base):
    __tablename__ = "zones"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    camera_id: Mapped[str] = mapped_column(ForeignKey("cameras.id"), index=True)
    name: Mapped[str] = mapped_column(String(200))
    polygon: Mapped[list] = mapped_column(JSON)
    required_ppe: Mapped[Optional[list]] = mapped_column(JSON, nullable=True)
    checked_ppe: Mapped[Optional[list]] = mapped_column(JSON, nullable=True)
    ignore: Mapped[bool] = mapped_column(Boolean, default=False)


class EventRow(Base):
    __tablename__ = "events"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    camera_id: Mapped[str] = mapped_column(ForeignKey("cameras.id"), index=True)
    zone: Mapped[Optional[str]] = mapped_column(String(200), nullable=True)
    type: Mapped[str] = mapped_column(String(50), index=True)
    item: Mapped[str] = mapped_column(String(30))
    reason: Mapped[str] = mapped_column(String(20))
    track_id: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    confidence: Mapped[float] = mapped_column(Float, default=0.0)
    box: Mapped[list] = mapped_column(JSON)
    started_at: Mapped[datetime] = mapped_column(DateTime)
    detected_at: Mapped[datetime] = mapped_column(DateTime, index=True)
    snapshot_path: Mapped[Optional[str]] = mapped_column(String(500), nullable=True)
    status: Mapped[str] = mapped_column(String(20), default="new", index=True)
    reviewed_at: Mapped[Optional[datetime]] = mapped_column(DateTime, nullable=True)


class AlertRow(Base):
    __tablename__ = "alerts"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    event_id: Mapped[int] = mapped_column(ForeignKey("events.id"), index=True)
    channel: Mapped[str] = mapped_column(String(30))
    status: Mapped[str] = mapped_column(String(20))  # sent / failed
    error: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow)


def _event_dict(e: EventRow) -> Dict:
    return {
        "id": e.id, "camera_id": e.camera_id, "zone": e.zone, "type": e.type, "item": e.item,
        "reason": e.reason, "track_id": e.track_id, "confidence": round(e.confidence, 3), "box": e.box,
        "started_at": e.started_at, "detected_at": e.detected_at, "snapshot_path": e.snapshot_path,
        "status": e.status, "reviewed_at": e.reviewed_at,
    }


def _camera_dict(c: Camera) -> Dict:
    return {
        "id": c.id, "name": c.name, "source": c.source, "enabled": c.enabled, "status": c.status,
        "fps": c.fps, "last_frame_at": c.last_frame_at, "last_error": c.last_error,
    }


class Store:
    def __init__(self, url: str):
        is_sqlite = url.startswith("sqlite")
        if is_sqlite and ":///" in url and not url.endswith(":memory:"):
            from pathlib import Path
            Path(url.split(":///", 1)[1]).parent.mkdir(parents=True, exist_ok=True)
        self.engine = create_engine(
            url, connect_args={"check_same_thread": False, "timeout": 30} if is_sqlite else {},
        )
        if is_sqlite:
            @event.listens_for(self.engine, "connect")
            def _pragmas(dbapi_conn, _):  # noqa: ANN001
                cur = dbapi_conn.cursor()
                cur.execute("PRAGMA journal_mode=WAL")   # worker writes while UI/API read
                cur.execute("PRAGMA foreign_keys=ON")
                cur.execute("PRAGMA busy_timeout=30000")
                cur.close()
        Base.metadata.create_all(self.engine)
        self.Session = sessionmaker(self.engine, expire_on_commit=False)

    # ---- configuration sync (cameras.yaml is the source of truth for now) ----
    def sync_camera(self, site_name: str, cam) -> None:  # cam: CameraConfig
        with self.Session.begin() as s:
            site = s.scalar(select(Site).where(Site.name == site_name))
            if site is None:
                site = Site(name=site_name)
                s.add(site)
                s.flush()
            row = s.get(Camera, cam.id)
            if row is None:
                row = Camera(id=cam.id, site_id=site.id, name=cam.name, source=cam.display_source)
                s.add(row)
            row.site_id, row.name, row.source, row.enabled = site.id, cam.name, cam.display_source, cam.enabled
            row.updated_at = utcnow()
            for z in s.scalars(select(ZoneRow).where(ZoneRow.camera_id == cam.id)):
                s.delete(z)
            for z in cam.zones:
                s.add(ZoneRow(camera_id=cam.id, name=z.name, polygon=z.polygon,
                              required_ppe=z.required_ppe, checked_ppe=z.checked_ppe, ignore=z.ignore))

    def sync_config(self, cameras_file) -> None:  # CamerasFile
        ids = set()
        for cam in cameras_file.cameras:
            self.sync_camera(cameras_file.site.name, cam)
            ids.add(cam.id)
        with self.Session.begin() as s:  # cameras removed from the file: keep history, mark disabled
            for row in s.scalars(select(Camera).where(Camera.id.not_in(ids) if ids else Camera.id.is_not(None))):
                row.enabled, row.status = False, "removed"

    def update_camera_status(self, camera_id: str, status: str, fps: Optional[float] = None,
                             error: Optional[str] = None, frame_at: Optional[datetime] = None) -> None:
        with self.Session.begin() as s:
            row = s.get(Camera, camera_id)
            if row is None:
                return
            row.status = status
            row.updated_at = utcnow()
            if fps is not None:
                row.fps = round(fps, 2)
            if frame_at is not None:
                row.last_frame_at = frame_at
            row.last_error = error

    def list_cameras(self) -> List[Dict]:
        with self.Session() as s:
            return [_camera_dict(c) for c in s.scalars(select(Camera).order_by(Camera.id))]

    def get_camera(self, camera_id: str) -> Optional[Dict]:
        with self.Session() as s:
            c = s.get(Camera, camera_id)
            return _camera_dict(c) if c else None

    # ---- events ----
    def add_event(self, camera_id: str, v: Dict, started_at: datetime, detected_at: datetime,
                  snapshot_path: Optional[str]) -> int:
        with self.Session.begin() as s:
            row = EventRow(
                camera_id=camera_id, zone=v.get("zone"), type=v["type"], item=v["item"], reason=v["reason"],
                track_id=v.get("track_id"), confidence=float(v.get("conf", 0.0)), box=list(v["box"]),
                started_at=started_at, detected_at=detected_at, snapshot_path=snapshot_path,
            )
            s.add(row)
            s.flush()
            return row.id

    def list_events(self, camera_id: Optional[str] = None, type: Optional[str] = None,
                    status: Optional[str] = None, since: Optional[datetime] = None,
                    limit: int = 100, offset: int = 0) -> List[Dict]:
        q = select(EventRow).order_by(EventRow.detected_at.desc(), EventRow.id.desc())
        if camera_id:
            q = q.where(EventRow.camera_id == camera_id)
        if type:
            q = q.where(EventRow.type == type)
        if status:
            q = q.where(EventRow.status == status)
        if since:
            q = q.where(EventRow.detected_at >= since)
        with self.Session() as s:
            return [_event_dict(e) for e in s.scalars(q.limit(min(limit, 1000)).offset(offset))]

    def events_between(self, since: datetime, until: datetime) -> List[Dict]:
        """Every event with since <= detected_at < until (UTC), oldest first, no limit (for reports)."""
        q = (select(EventRow).where(EventRow.detected_at >= since, EventRow.detected_at < until)
             .order_by(EventRow.detected_at, EventRow.id))
        with self.Session() as s:
            return [_event_dict(e) for e in s.scalars(q)]

    def get_event(self, event_id: int) -> Optional[Dict]:
        with self.Session() as s:
            e = s.get(EventRow, event_id)
            return _event_dict(e) if e else None

    def review_event(self, event_id: int, status: str) -> bool:
        if status not in EVENT_STATUSES:
            raise ValueError(f"status must be one of {EVENT_STATUSES}")
        with self.Session.begin() as s:
            e = s.get(EventRow, event_id)
            if e is None:
                return False
            e.status = status
            e.reviewed_at = utcnow() if status != "new" else None
            return True

    def delete_events(self, event_ids: List[int]) -> List[Dict]:
        """Delete events and their alert records. Returns the deleted events (for removing snapshot files)."""
        ids = [int(i) for i in event_ids]
        if not ids:
            return []
        with self.Session.begin() as s:
            rows = list(s.scalars(select(EventRow).where(EventRow.id.in_(ids))))
            found = [r.id for r in rows]
            deleted = [_event_dict(r) for r in rows]
            if found:
                s.execute(delete(AlertRow).where(AlertRow.event_id.in_(found)))
                s.execute(delete(EventRow).where(EventRow.id.in_(found)))
            return deleted

    def stats(self, since: Optional[datetime] = None) -> Dict:
        since = since or utcnow() - timedelta(hours=24)
        with self.Session() as s:
            base = select(EventRow.type, EventRow.status, func.count()).where(EventRow.detected_at >= since)
            rows = s.execute(base.group_by(EventRow.type, EventRow.status)).all()
        by_type: Dict[str, int] = {}
        by_status: Dict[str, int] = {k: 0 for k in EVENT_STATUSES}
        for t, st, n in rows:
            by_type[t] = by_type.get(t, 0) + n
            by_status[st] = by_status.get(st, 0) + n
        return {"since": since, "total": sum(by_type.values()), "by_type": by_type, "by_status": by_status}

    # ---- alerts ----
    def add_alert(self, event_id: int, channel: str, status: str, error: Optional[str] = None) -> None:
        with self.Session.begin() as s:
            s.add(AlertRow(event_id=event_id, channel=channel, status=status, error=error))

    def list_alerts(self, event_id: int) -> List[Dict]:
        with self.Session() as s:
            q = select(AlertRow).where(AlertRow.event_id == event_id).order_by(AlertRow.id)
            return [{"channel": a.channel, "status": a.status, "error": a.error, "created_at": a.created_at}
                    for a in s.scalars(q)]

    def alerted_event_ids(self, since: datetime, until: datetime) -> set:
        """Ids of events detected in [since, until) that reached someone (at least one alert `sent`)."""
        q = (select(AlertRow.event_id).join(EventRow, EventRow.id == AlertRow.event_id)
             .where(AlertRow.status == "sent", EventRow.detected_at >= since, EventRow.detected_at < until)
             .distinct())
        with self.Session() as s:
            return set(s.scalars(q))
