"""Alert channels. Email for now; WhatsApp and voice are added in Phase 4.

Alerts are sent in a background thread so a slow mail server never stops
detection, and rate-limited so one camera cannot flood the inbox.
"""
from __future__ import annotations

import logging
import smtplib
import threading
from concurrent.futures import ThreadPoolExecutor
from email.message import EmailMessage
from pathlib import Path
from typing import Dict, List, Optional, Protocol

from .config import Settings
from .db import Store, to_local, utcnow

log = logging.getLogger(__name__)


class Notifier(Protocol):
    name: str

    def send(self, subject: str, body: str, attachment: Optional[Path]) -> None:
        """Raise on failure."""


class EmailNotifier:
    name = "email"

    def __init__(self, settings: Settings):
        self.s = settings

    def send(self, subject: str, body: str, attachment: Optional[Path]) -> None:
        msg = EmailMessage()
        msg["From"] = self.s.alert_from or self.s.smtp_user
        msg["To"] = self.s.alert_to
        msg["Subject"] = subject
        msg.set_content(body)
        if attachment and attachment.exists():
            msg.add_attachment(attachment.read_bytes(), maintype="image", subtype="jpeg",
                               filename=attachment.name)
        with smtplib.SMTP(self.s.smtp_host, self.s.smtp_port, timeout=20) as server:
            server.starttls()
            server.login(self.s.smtp_user, self.s.smtp_pass)
            server.send_message(msg, to_addrs=[a.strip() for a in self.s.alert_to.split(",") if a.strip()])


def build_notifiers(settings: Settings) -> List[Notifier]:
    notifiers: List[Notifier] = []
    if settings.email_configured:
        notifiers.append(EmailNotifier(settings))
    else:
        log.info("Email alerts off (set SMTP_* and ALERT_TO in .env, and SAFEEYE_EMAIL_ENABLED=true)")
    return notifiers


class AlertDispatcher:
    def __init__(self, store: Optional[Store], notifiers: List[Notifier], cooldown_s: float = 120.0):
        self.store = store
        self.notifiers = notifiers
        self.cooldown_s = cooldown_s
        self._last: Dict[tuple, float] = {}
        self._lock = threading.Lock()
        self._pool = ThreadPoolExecutor(max_workers=2, thread_name_prefix="alert")

    def dispatch(self, event_id: int, camera_id: str, camera_name: str, v: Dict,
                 snapshot: Optional[Path], now_s: float) -> bool:
        """Queue alerts for an event. Returns False if rate-limited or no channel."""
        if not self.notifiers:
            return False
        key = (camera_id, v["type"])
        with self._lock:
            last = self._last.get(key)
            if last is not None and now_s - last < self.cooldown_s:
                log.info("Alert for event %s rate-limited (%s on %s)", event_id, v["type"], camera_id)
                return False
            self._last[key] = now_s
        when = to_local(utcnow()).strftime("%Y-%m-%d %H:%M:%S")
        subject = f"SafeEye: {v['type']} at {camera_name}"
        zone = f"\nZone: {v['zone']}" if v.get("zone") else ""
        body = (f"PPE violation detected\n\nType: {v['type']}\nCamera: {camera_name}{zone}\n"
                f"Time: {when}\nEvent ID: {event_id}\n\nOpen the SafeEye dashboard to review it.")
        for n in self.notifiers:
            self._pool.submit(self._send, n, event_id, subject, body, snapshot)
        return True

    def _send(self, n: Notifier, event_id: int, subject: str, body: str, snapshot: Optional[Path]) -> None:
        try:
            n.send(subject, body, snapshot)
            status, error = "sent", None
            log.info("Alert sent via %s for event %s", n.name, event_id)
        except Exception as e:  # never let an alert failure stop detection
            status, error = "failed", f"{type(e).__name__}: {e}"
            log.error("Alert via %s failed for event %s: %s", n.name, event_id, error)
        if self.store:
            try:
                self.store.add_alert(event_id, n.name, status, error)
            except Exception:
                log.exception("Could not record alert for event %s", event_id)

    def shutdown(self, wait: bool = True) -> None:
        self._pool.shutdown(wait=wait)
