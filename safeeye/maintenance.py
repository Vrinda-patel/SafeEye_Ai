"""Housekeeping: delete old snapshots so the disk never fills up."""
from __future__ import annotations

import logging
import shutil
from datetime import date, datetime, timedelta

from .config import Settings

log = logging.getLogger(__name__)


def cleanup_snapshots(settings: Settings, today: date | None = None) -> int:
    """Delete snapshot day-folders older than snapshot_retention_days. Returns folders removed."""
    if settings.snapshot_retention_days <= 0 or not settings.snapshots_dir.exists():
        return 0
    cutoff = (today or date.today()) - timedelta(days=settings.snapshot_retention_days)
    removed = 0
    for d in settings.snapshots_dir.iterdir():
        try:
            day = datetime.strptime(d.name, "%Y-%m-%d").date()
        except ValueError:
            continue  # not a day folder: leave it alone
        if d.is_dir() and day < cutoff:
            shutil.rmtree(d, ignore_errors=True)
            removed += 1
    if removed:
        log.info("Deleted %d snapshot folder(s) older than %s", removed, cutoff)
    return removed
