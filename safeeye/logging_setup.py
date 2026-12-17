"""Logging: console + rotating file per process (data/logs/<name>.log)."""
from __future__ import annotations

import logging
import logging.handlers
from pathlib import Path

FORMAT = "%(asctime)s %(levelname)-7s [%(name)s] %(message)s"


def setup_logging(name: str, logs_dir: Path, level: str = "INFO") -> None:
    root = logging.getLogger()
    if getattr(root, "_safeeye_configured", False):
        return
    logs_dir.mkdir(parents=True, exist_ok=True)
    root.setLevel(level.upper())
    fmt = logging.Formatter(FORMAT)

    console = logging.StreamHandler()
    console.setFormatter(fmt)
    root.addHandler(console)

    file = logging.handlers.RotatingFileHandler(
        logs_dir / f"{name}.log", maxBytes=5 * 1024 * 1024, backupCount=5, encoding="utf-8"
    )
    file.setFormatter(fmt)
    root.addHandler(file)

    # Third-party libraries are noisy at INFO.
    for noisy in ("ultralytics", "urllib3", "httpx", "PIL"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    root._safeeye_configured = True  # type: ignore[attr-defined]
