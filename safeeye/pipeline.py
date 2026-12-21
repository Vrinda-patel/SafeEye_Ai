"""Per-camera processing: detect -> rules -> zones -> event tracker -> snapshot, DB, alert, voice."""
from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, List, Optional, Protocol

import numpy as np

from .cameras import CameraConfig, SiteConfig
from .config import Settings
from .db import to_local
from .drawing import blur_faces, draw_detections, write_jpeg_atomic
from .events import EventTracker
from .notify import AlertDispatcher
from .policy import apply_policy, union_items
from .rules import evaluate_frame_rules
from .shifts import shift_at
from .voice import VoiceAnnouncer

log = logging.getLogger(__name__)


class DetectorLike(Protocol):
    def detect(self, frame: np.ndarray) -> List[Dict]: ...


class EventSink(Protocol):
    def add_event(self, camera_id: str, v: Dict, started_at: datetime, detected_at: datetime,
                  snapshot_path: Optional[str]) -> int: ...


class MemorySink:
    """Keeps events in memory (video test page, unit tests)."""

    def __init__(self):
        self.events: List[Dict] = []

    def add_event(self, camera_id, v, started_at, detected_at, snapshot_path) -> int:
        self.events.append({**v, "camera_id": camera_id, "started_at": started_at,
                            "detected_at": detected_at, "snapshot_path": snapshot_path})
        return len(self.events)


@dataclass
class FrameResult:
    detections: List[Dict]
    violations: List[Dict]
    events: List[Dict] = field(default_factory=list)


class Pipeline:
    def __init__(self, camera: CameraConfig, settings: Settings, detector: DetectorLike, sink: EventSink,
                 dispatcher: Optional[AlertDispatcher] = None, save_snapshots: bool = True,
                 announcer: Optional[VoiceAnnouncer] = None, site: Optional[SiteConfig] = None):
        self.camera, self.settings = camera, settings
        self.site = site or SiteConfig()
        self.detector, self.sink, self.dispatcher = detector, sink, dispatcher
        self.announcer = announcer
        self.save_snapshots = save_snapshots
        self.policy = camera.policy(settings)
        self.zones = camera.build_zones(settings)
        self.required_all, self.checked_all = union_items(self.policy, self.zones)
        fps = camera.process_fps or settings.process_fps
        self.tracker = EventTracker(
            min_duration=settings.min_violation_seconds, max_gap=settings.max_gap_seconds,
            memory=settings.event_memory_seconds,
            min_hits=max(2, int(settings.min_violation_seconds * fps * 0.5)),
        )

    def process(self, frame: np.ndarray, t: float, wall_time: datetime) -> FrameResult:
        """`t` = seconds on a steady clock (video time for files); `wall_time` = UTC now."""
        detections = self.detector.detect(frame)
        h, w = frame.shape[:2]
        violations = evaluate_frame_rules(detections, self.required_all, self.checked_all, frame_size=(w, h),
                                          min_person_height=self.settings.missing_min_person_height)
        violations = apply_policy(violations, self.policy, self.zones, w, h)
        result = FrameResult(detections, violations)
        for v in self.tracker.update(violations, t):
            started = wall_time - timedelta(seconds=v["duration"])
            snap_rel = self._snapshot(frame, detections, v, wall_time) if self.save_snapshots else None
            event_id = self.sink.add_event(self.camera.id, v, started, wall_time, snap_rel)
            muted = self.muted_reason(wall_time)
            log.info("EVENT %s camera=%s type=%s zone=%s track=%s conf=%.2f%s",
                     event_id, self.camera.id, v["type"], v.get("zone"), v.get("track_id"), v.get("conf", 0),
                     f" (no alert: {muted})" if muted else "")
            if self.dispatcher and not muted:
                snap_abs = self.settings.data_dir / snap_rel if snap_rel else None
                self.dispatcher.dispatch(event_id, self.camera.id, self.camera.name, v, snap_abs, t)
            if self.announcer and not muted:
                enabled, language = self.camera.voice_for(v.get("zone"), self.settings)
                if enabled:
                    self.announcer.announce(self.camera.id, v.get("zone"), v["item"], language, t)
            result.events.append({**v, "id": event_id, "snapshot_path": snap_rel, "muted": muted})
        return result

    def muted_reason(self, wall_time: datetime) -> Optional[str]:
        """Why an event at `wall_time` (UTC) gets no phone/voice alert, or None if it does.

        The event itself is always stored; this only decides who is told right away.
        """
        if self.camera.alert_mode_for(self.site) == "quiet":
            return "quiet mode"
        if self.site.alerts_only_in_shifts and shift_at(self.site.shifts, to_local(wall_time)) is None:
            return "off-shift"
        return None

    def _snapshot(self, frame: np.ndarray, detections: List[Dict], v: Dict, wall_time: datetime) -> Optional[str]:
        """One snapshot per event, faces blurred. Returns a path relative to data_dir."""
        try:
            img = draw_detections(frame, detections, highlight=v["box"],
                                  title=f"{v['type']} | {self.camera.name}")
            if self.settings.blur_faces:
                blur_faces(img)
            local = to_local(wall_time)  # folder and file names in the site's local time
            slug = re.sub(r"[^a-z0-9]+", "-", v["type"].lower()).strip("-")
            day = local.strftime("%Y-%m-%d")
            name = f"{local.strftime('%H%M%S_%f')}_{self.camera.id}_{slug}.jpg"
            rel = Path("snapshots") / day / name
            write_jpeg_atomic(self.settings.data_dir / rel, img)
            return rel.as_posix()
        except Exception:
            log.exception("Could not save snapshot")
            return None
