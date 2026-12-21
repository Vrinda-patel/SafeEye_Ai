"""Detection worker: runs one camera 24x7, with no UI.

    python -m safeeye worker --camera webcam

Reconnects automatically (2s, 4s, ... up to 60s) when a camera drops, writes a
heartbeat to the database, and saves a live preview image for the dashboard.
A camera turned off from the dashboard (safeeye.control) is released until it is
turned on again.
"""
from __future__ import annotations

import logging
import os
import signal
import threading
import time
from typing import List, Optional

from .cameras import CameraConfig, SiteConfig, load_cameras
from .config import Settings, get_settings
from .control import CameraControl
from .db import Store, utcnow
from .drawing import blur_faces, draw_detections, limit_size, write_jpeg_atomic
from .logging_setup import setup_logging
from .notify import AlertDispatcher, Notifier, build_notifiers
from .pipeline import Pipeline
from .sources import SourceError, open_source
from .voice import VoiceAnnouncer

log = logging.getLogger("safeeye.worker")

HEARTBEAT_S = 2.0
PAUSE_POLL_S = 1.0
MAX_CONSECUTIVE_ERRORS = 20


class Worker:
    def __init__(self, camera_id: str, settings: Settings, stop: Optional[threading.Event] = None,
                 max_seconds: Optional[float] = None, detector=None, store: Optional[Store] = None,
                 notifiers: Optional[List[Notifier]] = None, announcer: Optional[VoiceAnnouncer] = None):
        self.camera_id, self.settings = camera_id, settings
        self._announcer = announcer
        self.stop = stop or threading.Event()
        self.max_seconds = max_seconds
        self._detector, self._notifiers = detector, notifiers
        self.store = store or Store(settings.database_url)
        self.control = CameraControl(settings.data_dir)
        self.frames_total = 0
        self.events_total = 0

    def _voice_wanted(self, cam: CameraConfig, site: SiteConfig) -> bool:
        """Is voice on for this camera or any of its zones (and the camera not in quiet mode)?"""
        return cam.alert_mode_for(site) == "live" and any(cam.voice_for(z, self.settings)[0] for z in [None, *(z.name for z in cam.zones)])

    def _time_up(self) -> bool:
        return self.max_seconds is not None and time.monotonic() - self._started > self.max_seconds

    def run(self) -> int:
        self._started = time.monotonic()
        cfg = load_cameras(self.settings.cameras_file)
        cam = cfg.get(self.camera_id)
        self.store.sync_camera(cfg.site.name, cam)
        if not cam.enabled:
            log.warning("Camera %s is disabled in %s", cam.id, self.settings.cameras_file.name)
            self.store.update_camera_status(cam.id, "disabled")
            return 0

        if self._detector is None:
            from .detector import Detector
            self._detector = Detector(self.settings.model_path, self.settings.conf, self.settings.iou,
                                      self.settings.imgsz, track=True)
        notifiers = self._notifiers if self._notifiers is not None else build_notifiers(self.settings)
        dispatcher = AlertDispatcher(self.store, notifiers, self.settings.alert_cooldown_seconds)
        announcer = self._announcer
        if announcer is None and self._voice_wanted(cam, cfg.site):
            announcer = VoiceAnnouncer(self.settings.voice_dir, self.settings.voice_cooldown_seconds)
        pipeline = Pipeline(cam, self.settings, self._detector, self.store, dispatcher, announcer=announcer,
                            site=cfg.site)
        target_fps = cam.process_fps or self.settings.process_fps
        log.info("Worker started: camera=%s source=%s fps=%.1f alerts=%s%s", cam.id, cam.display_source, target_fps,
                 cam.alert_mode_for(cfg.site), " (shift hours only)" if cfg.site.alerts_only_in_shifts else "")

        backoff = 2.0
        final_status = "stopped"
        try:
            while not self.stop.is_set() and not self._time_up():
                if self.control.is_paused(cam.id):
                    self._wait_while_paused(cam)
                    backoff = 2.0
                    continue
                source = open_source(cam.resolved_source, cam.is_file, target_fps, cam.loop)
                try:
                    source.open()
                    self.store.update_camera_status(cam.id, "online", error=None)
                    backoff = 2.0
                    self._loop(cam, source, pipeline, target_fps)
                    if source.ended:
                        log.info("Video finished: camera=%s", cam.id)
                        final_status = "finished"
                        break
                except SourceError as e:
                    log.warning("Camera %s unavailable: %s (retry in %.0fs)", cam.id, e, backoff)
                    self.store.update_camera_status(cam.id, "offline", error=str(e))
                finally:
                    source.close()
                if self.stop.is_set() or self._time_up():
                    break
                if self.control.is_paused(cam.id):
                    continue
                self.stop.wait(backoff)
                backoff = min(60.0, backoff * 2)
        finally:
            dispatcher.shutdown(wait=True)
            if announcer:
                announcer.shutdown(wait=False)
            self.store.update_camera_status(cam.id, final_status)
            log.info("Worker stopped: camera=%s frames=%d events=%d", cam.id, self.frames_total, self.events_total)
        return 0

    def _wait_while_paused(self, cam: CameraConfig) -> None:
        """Camera turned off: release it (done by the caller), show "paused", wait until it is on again."""
        log.info("Camera %s turned off", cam.id)
        self.store.update_camera_status(cam.id, "paused")
        (self.settings.live_dir / f"{cam.id}.jpg").unlink(missing_ok=True)
        while self.control.is_paused(cam.id) and not self.stop.is_set() and not self._time_up():
            self.stop.wait(PAUSE_POLL_S)
        if not self.control.is_paused(cam.id):
            log.info("Camera %s turned on", cam.id)

    def _loop(self, cam: CameraConfig, source, pipeline: Pipeline, target_fps: float) -> None:
        frames, window_start = 0, time.monotonic()
        last_heartbeat = last_live = last_control = 0.0
        errors = 0
        while not self.stop.is_set() and not self._time_up():
            loop_start = time.monotonic()
            if loop_start - last_control >= PAUSE_POLL_S:
                last_control = loop_start
                if self.control.is_paused(cam.id):
                    return  # the caller closes the source
            ok, frame, t = source.read()  # live sources raise SourceError when the feed stops
            if not ok:
                return
            frame = limit_size(frame)
            try:
                result = pipeline.process(frame, t, utcnow())
                errors = 0
            except Exception:
                errors += 1
                log.exception("Frame processing failed (%d in a row)", errors)
                if errors >= MAX_CONSECUTIVE_ERRORS:
                    raise
                continue
            frames += 1
            self.frames_total += 1
            self.events_total += len(result.events)

            now = time.monotonic()
            if now - last_live >= self.settings.live_frame_interval:
                last_live = now
                self._write_live(cam, frame, result)
            if now - last_heartbeat >= HEARTBEAT_S:
                fps = frames / max(1e-6, now - window_start)
                self.store.update_camera_status(cam.id, "online", fps=fps, frame_at=utcnow())
                frames, window_start, last_heartbeat = 0, now, now
            if source.live:  # don't use more CPU than needed
                delay = 1.0 / target_fps - (time.monotonic() - loop_start)
                if delay > 0:
                    self.stop.wait(delay)

    def _write_live(self, cam: CameraConfig, frame, result) -> None:
        try:
            title = f"{cam.name} | {len(result.violations)} violation(s) in view"
            img = draw_detections(frame, result.detections, title=title)
            if self.settings.blur_faces:
                blur_faces(img)
            write_jpeg_atomic(self.settings.live_dir / f"{cam.id}.jpg", img, quality=75)
        except Exception:
            log.exception("Could not write live preview")


def run_worker_cli(camera_id: str, max_seconds: Optional[float] = None) -> int:
    settings = get_settings()
    settings.ensure_dirs()
    setup_logging(f"worker-{camera_id}", settings.logs_dir, settings.log_level)
    threads = os.environ.get("SAFEEYE_TORCH_THREADS")
    if threads:
        import torch
        torch.set_num_threads(max(1, int(threads)))

    stop = threading.Event()

    def _on_signal(signum, _frame):
        log.info("Stop signal %s received", signum)
        stop.set()

    signal.signal(signal.SIGINT, _on_signal)
    signal.signal(signal.SIGTERM, _on_signal)
    if hasattr(signal, "SIGBREAK"):  # Windows: CTRL_BREAK_EVENT from the supervisor
        signal.signal(signal.SIGBREAK, _on_signal)
    return Worker(camera_id, settings, stop=stop, max_seconds=max_seconds).run()
