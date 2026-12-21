"""Starts every enabled camera worker plus the API (and optionally the dashboard),
and restarts any part that crashes.

    python -m safeeye run --ui
"""
from __future__ import annotations

import logging
import os
import platform
import signal
import subprocess
import sys
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional

from .cameras import load_cameras
from .config import APP_DIR, Settings
from .db import Store
from .maintenance import cleanup_snapshots
from .notify import build_notifiers
from .report import ReportScheduler

log = logging.getLogger("safeeye.supervisor")
IS_WINDOWS = platform.system() == "Windows"
CLEANUP_EVERY_S = 3600
REPORT_CHECK_EVERY_S = 60


@dataclass
class Child:
    name: str
    cmd: List[str]
    restart: bool = True          # False: a finished video file is not restarted
    env: Dict[str, str] = field(default_factory=dict)
    proc: Optional[subprocess.Popen] = None
    restarts: int = 0
    next_start: float = 0.0
    started_at: float = 0.0

    def start(self) -> None:
        flags = subprocess.CREATE_NEW_PROCESS_GROUP if IS_WINDOWS else 0
        self.proc = subprocess.Popen(self.cmd, cwd=APP_DIR, env={**os.environ, **self.env}, creationflags=flags)
        self.started_at = time.monotonic()
        log.info("Started %s (pid %s)", self.name, self.proc.pid)

    def stop(self, timeout: float = 15.0) -> None:
        if not self.proc or self.proc.poll() is not None:
            return
        try:
            self.proc.send_signal(signal.CTRL_BREAK_EVENT if IS_WINDOWS else signal.SIGTERM)
            self.proc.wait(timeout=timeout)
        except Exception:
            self.proc.kill()
        log.info("Stopped %s", self.name)


def build_children(settings: Settings, with_api: bool, with_ui: bool, only: Optional[List[str]]) -> List[Child]:
    cfg = load_cameras(settings.cameras_file)
    cams = [c for c in cfg.cameras if c.enabled and (not only or c.id in only)]
    py = sys.executable
    threads = str(max(1, (os.cpu_count() or 2) // max(1, len(cams))))
    children = [Child(f"worker:{c.id}", [py, "-m", "safeeye", "worker", "--camera", c.id],
                      restart=not (c.is_file and not c.loop),
                      env={"SAFEEYE_TORCH_THREADS": threads, "OMP_NUM_THREADS": threads})
                for c in cams]
    if with_api:
        children.append(Child("api", [py, "-m", "uvicorn", "safeeye.api:create_app", "--factory",
                                      "--host", settings.api_host, "--port", str(settings.api_port),
                                      "--log-level", "warning"]))
    if with_ui:
        children.append(Child("dashboard", [py, "-m", "streamlit", "run", "app.py",
                                            "--server.port", str(settings.ui_port),
                                            "--server.address", settings.api_host,
                                            "--server.headless", "true",
                                            "--browser.gatherUsageStats", "false"]))
    return children


def run_all(settings: Settings, with_api: bool = True, with_ui: bool = False,
            only: Optional[List[str]] = None, max_seconds: Optional[float] = None) -> int:
    store = Store(settings.database_url)
    cfg = load_cameras(settings.cameras_file)
    store.sync_config(cfg)
    reports = ReportScheduler(store, cfg.site, build_notifiers(settings), settings.data_dir / "report_state.json")
    children = build_children(settings, with_api, with_ui, only)
    if not any(c.name.startswith("worker:") for c in children):
        log.warning("No enabled cameras in %s", settings.cameras_file)

    stopping = False

    def _on_signal(signum, _frame):
        nonlocal stopping
        stopping = True

    signal.signal(signal.SIGINT, _on_signal)
    signal.signal(signal.SIGTERM, _on_signal)
    if IS_WINDOWS and hasattr(signal, "SIGBREAK"):
        signal.signal(signal.SIGBREAK, _on_signal)

    for c in children:
        c.start()
    if with_ui:
        log.info("Dashboard: http://%s:%s", settings.api_host, settings.ui_port)
    if with_api:
        log.info("API: http://%s:%s/docs", settings.api_host, settings.api_port)

    last_cleanup = last_report_check = 0.0
    started = time.monotonic()
    try:
        while not stopping:
            now = time.monotonic()
            if max_seconds is not None and now - started > max_seconds:
                log.info("Time limit of %.0fs reached", max_seconds)
                break
            for c in children:
                if c.proc is None:
                    if now >= c.next_start:
                        c.start()
                    continue
                code = c.proc.poll()
                if code is None:
                    if now - c.started_at > 300:
                        c.restarts = 0  # healthy for 5 minutes: reset backoff
                    continue
                if code == 0 and not c.restart:
                    log.info("%s finished", c.name)
                    c.proc, c.next_start = None, float("inf")
                    continue
                delay = min(60.0, 2.0 ** min(c.restarts, 6))
                c.restarts += 1
                log.error("%s exited with code %s; restarting in %.0fs (restart #%d)", c.name, code, delay, c.restarts)
                c.proc, c.next_start = None, now + delay
            if now - last_cleanup > CLEANUP_EVERY_S:
                last_cleanup = now
                try:
                    cleanup_snapshots(settings)
                except Exception:
                    log.exception("Snapshot cleanup failed")
            if now - last_report_check >= REPORT_CHECK_EVERY_S:
                last_report_check = now
                try:
                    reports.tick()
                except Exception:
                    log.exception("Daily report failed")
            time.sleep(1.0)
    finally:
        log.info("Shutting down...")
        for c in children:
            c.stop()
    return 0
