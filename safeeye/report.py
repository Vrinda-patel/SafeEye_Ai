"""Daily safety report: what happened on the last site day, by zone, shift, type and hour.

    python -m safeeye report            print the last full site day
    python -m safeeye report --send     ... and send it through the report channels

The supervisor sends it once a day at `site.report.time` (local). The last day sent is kept in
data/report_state.json, so a restart never sends twice and a missed day is sent once.
No database change: the shift of an event is worked out from `detected_at`.
"""
from __future__ import annotations

import json
import logging
import os
from collections import Counter
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

from .cameras import SiteConfig
from .db import Store, local_to_utc, to_local
from .notify import Notifier
from .shifts import ALL_DAY, OFF_SHIFT, shift_at, site_day_bounds, site_day_of, to_minutes

log = logging.getLogger(__name__)

TEXT_LIMIT = 1024          # one Telegram caption
TOP_HOTSPOTS = 3
LIST_TOP = 5               # entries per "By zone/type" line in the text
RETRY_AFTER = timedelta(minutes=15)


def zone_label(e: Dict) -> str:
    return e["zone"] or f"{e['camera_id']} (whole view)"


def last_full_day(site: SiteConfig, now_local: datetime) -> date:
    return site_day_of(site.shifts, now_local) - timedelta(days=1)


def build_daily_report(store: Store, site: SiteConfig, day: date) -> Dict:
    """Counts for one site day. Times in the result are local."""
    start, end = site_day_bounds(site.shifts, day)
    since, until = local_to_utc(start), local_to_utc(end)
    events = store.events_between(since, until)
    alerted = store.alerted_event_ids(since, until)

    shift_names = [s.name for s in site.shifts] or [ALL_DAY]
    by_shift = Counter({n: 0 for n in shift_names})
    alerts_by_shift = Counter({n: 0 for n in shift_names})
    by_zone, by_type, hotspots = Counter(), Counter(), Counter()
    by_hour = [0] * 24
    status = Counter(e["status"] for e in events)
    for e in events:
        local = to_local(e["detected_at"])
        shift = shift_at(site.shifts, local) or OFF_SHIFT
        zone = zone_label(e)
        by_shift[shift] += 1
        by_zone[zone] += 1
        by_type[e["type"]] += 1
        by_hour[local.hour] += 1
        hotspots[(zone, e["type"], local.hour)] += 1
        if e["id"] in alerted:
            alerts_by_shift[shift] += 1

    reviewed = status["acknowledged"] + status["false_alarm"]
    return {
        "site": site.name,
        "day": day.isoformat(),
        "from": start.isoformat(timespec="minutes"),
        "to": end.isoformat(timespec="minutes"),
        "totals": {"events": len(events), "confirmed": status["acknowledged"],
                   "false_alarm": status["false_alarm"], "unreviewed": status["new"]},
        "false_alarm_share": round(status["false_alarm"] / reviewed, 3) if reviewed else None,
        "by_shift": dict(by_shift),
        "by_zone": dict(by_zone.most_common()),
        "by_type": dict(by_type.most_common()),
        "by_hour": by_hour,
        "hotspots": [{"zone": z, "type": t, "hours": f"{h:02d}:00-{(h + 1) % 24:02d}:00", "events": n}
                     for (z, t, h), n in sorted(hotspots.items(), key=lambda kv: (-kv[1], kv[0]))[:TOP_HOTSPOTS]],
        "alerts_sent": sum(alerts_by_shift.values()),
        "alerts_by_shift": dict(alerts_by_shift),
    }


def _counts(d: Dict[str, int], top: int = LIST_TOP) -> str:
    items = list(d.items())
    text = " · ".join(f"{k} {v}" for k, v in items[:top])
    return text + (f" · +{len(items) - top} more" if len(items) > top else "")


def format_report_text(r: Dict) -> Tuple[str, str]:
    """(subject, body) for Telegram/email; together under TEXT_LIMIT characters."""
    day = date.fromisoformat(r["day"])
    start, end = datetime.fromisoformat(r["from"]), datetime.fromisoformat(r["to"])
    subject = f"SafeEye daily report: {r['site']}, {day.strftime('%a %d %b')}"
    t = r["totals"]
    share = f"{r['false_alarm_share']:.0%}" if r["false_alarm_share"] is not None else "-"
    lines = [f"{start.strftime('%d %b %H:%M')} to {end.strftime('%d %b %H:%M')}"]
    if t["events"] == 0:
        lines.append("No violations recorded.")
    else:
        lines += [
            f"Violations: {t['events']} (confirmed {t['confirmed']}, false alarm {t['false_alarm']}, "
            f"not reviewed {t['unreviewed']})",
            f"False-alarm share: {share}",
            f"By shift: {_counts(r['by_shift'])}",
            f"By zone: {_counts(r['by_zone'])}",
            f"By type: {_counts(r['by_type'])}",
            "Hotspots:",
            *[f"{i}. {h['zone']}, {h['type']}, {h['hours']} ({h['events']})"
              for i, h in enumerate(r["hotspots"], 1)],
        ]
    lines.append(f"Phone alerts sent: {r['alerts_sent']} ({_counts(r['alerts_by_shift'])})")
    body = "\n".join(lines)
    room = TEXT_LIMIT - len(subject) - 2           # Telegram joins them with a blank line
    if len(body) > room:
        body = body[:room - 1] + "…"
    return subject, body


class ReportScheduler:
    """Decides when the daily report is due and sends it once. Call `tick()` about once a minute."""

    def __init__(self, store: Store, site: SiteConfig, notifiers: List[Notifier], state_path: Path,
                 now: Callable[[], datetime] = datetime.now):
        self.store, self.site, self.state_path, self.now = store, site, state_path, now
        self.notifiers = [n for n in notifiers if n.name in site.report.channels]
        self._next_try: Optional[datetime] = None

    def send_time(self, day: date) -> datetime:
        """The first report time at or after the end of `day`."""
        end = site_day_bounds(self.site.shifts, day)[1]
        m = to_minutes(self.site.report.time)
        at = datetime.combine(end.date(), datetime.min.time()) + timedelta(minutes=m)
        return at if at >= end else at + timedelta(days=1)

    def due_day(self, now_local: datetime) -> Optional[date]:
        """The day to send now, or None. Only the latest finished day is ever sent."""
        if not self.site.report.enabled:
            return None
        day = last_full_day(self.site, now_local)
        if now_local < self.send_time(day):
            day -= timedelta(days=1)
        last = self._last_sent()
        if last is None:        # first start: begin with the next report, don't send an old empty one
            self._save(day)
            log.info("Daily report: first start, the first report is for %s", day + timedelta(days=1))
            return None
        return day if day > last else None

    def tick(self) -> Optional[date]:
        """Send the report if one is due. Returns the day sent, or None."""
        now_local = self.now()
        if self._next_try and now_local < self._next_try:
            return None
        day = self.due_day(now_local)
        if day is None:
            return None
        if not self.notifiers:
            log.warning("Daily report for %s not sent: no configured channel in %s", day, self.site.report.channels)
            self._save(day)
            return None
        subject, body = format_report_text(build_daily_report(self.store, self.site, day))
        sent = 0
        for n in self.notifiers:
            try:
                n.send(subject, body, None)
                sent += 1
            except Exception as e:
                log.warning("Daily report via %s failed: %s", n.name, e)
        if not sent:
            self._next_try = now_local + RETRY_AFTER
            log.warning("Daily report for %s not sent; retrying at %s", day, self._next_try.strftime("%H:%M"))
            return None
        self._next_try = None
        self._save(day)
        log.info("Daily report for %s sent via %d channel(s)", day, sent)
        return day

    def _last_sent(self) -> Optional[date]:
        try:
            return date.fromisoformat(json.loads(self.state_path.read_text(encoding="utf-8"))["last_sent_day"])
        except FileNotFoundError:
            return None
        except (ValueError, KeyError, TypeError):
            log.warning("%s is unreadable; starting the daily report again", self.state_path)
            return None

    def _save(self, day: date) -> None:
        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.state_path.with_suffix(".tmp")
        tmp.write_text(json.dumps({"last_sent_day": day.isoformat()}), encoding="utf-8")
        os.replace(tmp, self.state_path)
