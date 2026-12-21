"""Site days, the daily report, its schedule and its API (spec tests 6-9). No network."""
from datetime import date, datetime, timedelta

from fastapi.testclient import TestClient

from safeeye.api import create_app
from safeeye.cameras import CameraConfig, SiteConfig
from safeeye.db import Store, local_to_utc
from safeeye.report import TEXT_LIMIT, ReportScheduler, build_daily_report, format_report_text
from safeeye.shifts import shift_at, site_day_bounds, site_day_of

SHIFTS = [{"name": "Day", "start": "08:00", "end": "20:00"}, {"name": "Night", "start": "20:00", "end": "08:00"}]
SITE = SiteConfig(name="Test site", shifts=SHIFTS)
DAY = date(2026, 12, 21)


def at(day, hh, mm=0):
    return datetime(2026, 12, day, hh, mm)


def make_store(settings):
    store = Store(settings.database_url)
    store.sync_camera("Test site", CameraConfig(id="cam1", name="Gate", source=0))
    return store


def add(store, local, type="No-Helmet", zone="Gate", status=None, alerts=()):
    utc = local_to_utc(local)
    v = {"zone": zone, "type": type, "item": "helmet" if "Helmet" in type else "vest", "reason": "negative",
         "box": [0, 0, 10, 10], "conf": 0.8}
    event_id = store.add_event("cam1", v, utc - timedelta(seconds=3), utc, None)
    if status:
        store.review_event(event_id, status)
    for channel, st in alerts:
        store.add_alert(event_id, channel, st)
    return event_id


def fill(store):
    add(store, at(21, 7, 30))                                                    # previous site day
    add(store, at(21, 9, 10), status="acknowledged", alerts=[("email", "sent"), ("telegram", "sent")])
    add(store, at(21, 9, 40), status="false_alarm", alerts=[("telegram", "sent")])
    add(store, at(21, 9, 50), type="No-Vest", alerts=[("telegram", "failed")])
    add(store, at(21, 14, 5), zone="Welding bay", status="acknowledged")
    add(store, at(21, 23, 30), alerts=[("telegram", "sent")])
    add(store, at(22, 2, 0), type="No-Vest", zone=None)
    add(store, at(22, 8, 0))                                                     # next site day


# ---- 6. shift maths
def test_site_day_keeps_the_night_shift_together():
    shifts = SITE.shifts
    assert (site_day_of(shifts, at(21, 7, 59)), shift_at(shifts, at(21, 7, 59))) == (date(2026, 12, 20), "Night")
    assert (site_day_of(shifts, at(21, 8)), shift_at(shifts, at(21, 8))) == (DAY, "Day")
    for t in (at(21, 23, 30), at(22, 2)):
        assert (site_day_of(shifts, t), shift_at(shifts, t)) == (DAY, "Night")
    assert site_day_bounds(shifts, DAY) == (at(21, 8), at(22, 8))
    assert site_day_bounds([], DAY) == (at(21, 0), at(22, 0))                     # no shifts: midnight


# ---- 7. report
def test_daily_report_counts(settings):
    store = make_store(settings)
    fill(store)
    r = build_daily_report(store, SITE, DAY)
    assert r["totals"] == {"events": 6, "confirmed": 2, "false_alarm": 1, "unreviewed": 3}
    assert r["false_alarm_share"] == 0.333
    assert r["by_shift"] == {"Day": 4, "Night": 2}
    assert r["by_zone"] == {"Gate": 4, "Welding bay": 1, "cam1 (whole view)": 1}
    assert r["by_type"] == {"No-Helmet": 4, "No-Vest": 2}
    assert [(h, n) for h, n in enumerate(r["by_hour"]) if n] == [(2, 1), (9, 3), (14, 1), (23, 1)]
    assert r["hotspots"] == [
        {"zone": "Gate", "type": "No-Helmet", "hours": "09:00-10:00", "events": 2},
        {"zone": "Gate", "type": "No-Helmet", "hours": "23:00-00:00", "events": 1},
        {"zone": "Gate", "type": "No-Vest", "hours": "09:00-10:00", "events": 1},
    ]
    # an event alerted on two channels counts once; a failed alert does not count
    assert r["alerts_sent"] == 3 and r["alerts_by_shift"] == {"Day": 2, "Night": 1}

    subject, body = format_report_text(r)
    assert "Test site" in subject and "Mon 21 Dec" in subject
    assert "Violations: 6 (confirmed 2, false alarm 1, not reviewed 3)" in body
    assert "False-alarm share: 33%" in body and "1. Gate, No-Helmet, 09:00-10:00 (2)" in body


def test_report_without_reviews_or_events(settings):
    store = make_store(settings)
    add(store, at(21, 10))
    r = build_daily_report(store, SITE, DAY)
    assert r["false_alarm_share"] is None and "False-alarm share: -" in format_report_text(r)[1]
    empty = build_daily_report(store, SITE, date(2026, 12, 25))
    assert empty["totals"]["events"] == 0 and empty["by_shift"] == {"Day": 0, "Night": 0}
    assert "No violations recorded." in format_report_text(empty)[1]


def test_events_between_shifts_count_as_off_shift(settings):
    store = make_store(settings)
    add(store, at(21, 21))
    r = build_daily_report(store, SiteConfig(shifts=SHIFTS[:1]), DAY)
    assert r["by_shift"] == {"Day": 0, "Off-shift": 1}


def test_report_text_fits_one_telegram_message(settings):
    store = make_store(settings)
    for i in range(40):
        add(store, at(21, 9) + timedelta(minutes=i), zone=f"A rather long zone name number {i:02d}")
    subject, body = format_report_text(build_daily_report(store, SITE, DAY))
    assert len(subject) + 2 + len(body) <= TEXT_LIMIT
    assert "+35 more" in body


# ---- 8. scheduling
class Channel:
    name = "telegram"

    def __init__(self, fail=False):
        self.sent, self.tries, self.fail = [], 0, fail

    def send(self, subject, body, attachment):
        self.tries += 1
        if self.fail:
            raise RuntimeError("network down")
        self.sent.append(subject)


class Clock:
    def __init__(self, now):
        self.t = now

    def __call__(self):
        return self.t


def scheduler(settings, store, now, channel, site=SITE, last_sent=None):
    path = settings.data_dir / "report_state.json"
    if last_sent:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(f'{{"last_sent_day": "{last_sent}"}}', encoding="utf-8")
    return ReportScheduler(store, site, [channel], path, now=now), path


def test_report_is_sent_once_after_its_time_and_not_again_after_restart(settings):
    store, ch, clock = make_store(settings), Channel(), Clock(at(22, 8, 10))
    s, path = scheduler(settings, store, clock, ch, last_sent="2026-12-20")
    assert s.tick() is None and ch.tries == 0               # 08:10: before the 08:15 report time
    clock.t = at(22, 8, 16)
    assert s.tick() == DAY and len(ch.sent) == 1
    clock.t = at(22, 8, 17)
    assert s.tick() is None
    restarted = ReportScheduler(store, SITE, [ch], path, now=Clock(at(22, 10)))
    assert restarted.tick() is None and len(ch.sent) == 1
    assert "Mon 21 Dec" in ch.sent[0]


def test_missed_days_send_only_the_latest_once(settings):
    store, ch = make_store(settings), Channel()
    s, _ = scheduler(settings, store, Clock(at(22, 9)), ch, last_sent="2026-12-17")   # PC was off
    assert s.tick() == DAY and s.tick() is None and len(ch.sent) == 1


def test_first_start_does_not_send_an_old_report(settings):
    store, ch, clock = make_store(settings), Channel(), Clock(at(22, 9))
    s, path = scheduler(settings, store, clock, ch)
    assert s.tick() is None and ch.tries == 0 and path.exists()
    clock.t = at(23, 8, 20)                                  # next morning: the 22 Dec report goes out
    assert s.tick() == date(2026, 12, 22) and len(ch.sent) == 1


def test_failed_send_is_retried_later_and_not_marked_sent(settings):
    store, ch, clock = make_store(settings), Channel(fail=True), Clock(at(22, 9))
    s, _ = scheduler(settings, store, clock, ch, last_sent="2026-12-20")
    assert s.tick() is None and ch.tries == 1
    clock.t = at(22, 9, 5)
    assert s.tick() is None and ch.tries == 1               # waits 15 minutes before trying again
    ch.fail, clock.t = False, at(22, 9, 16)
    assert s.tick() == DAY and len(ch.sent) == 1


def test_report_channels_disabled_and_early_report_time(settings):
    store, ch = make_store(settings), Channel()
    email_only = SiteConfig(shifts=SHIFTS, report={"channels": ["email"]})
    s, _ = scheduler(settings, store, Clock(at(22, 9)), ch, site=email_only, last_sent="2026-12-20")
    assert s.tick() is None and ch.tries == 0               # telegram is not a report channel here
    off = SiteConfig(shifts=SHIFTS, report={"enabled": False})
    s, _ = scheduler(settings, store, Clock(at(22, 9)), ch, site=off, last_sent="2026-12-20")
    assert s.tick() is None and ch.tries == 0
    early = SiteConfig(shifts=SHIFTS, report={"time": "07:00"})   # before the site day ends at 08:00
    s, _ = scheduler(settings, store, Clock(at(22, 9)), ch, site=early)
    assert s.send_time(DAY) == at(23, 7)


# ---- 9. API
def test_daily_report_api(settings):
    store = make_store(settings)
    fill(store)
    client = TestClient(create_app(settings, store))
    r = client.get("/api/reports/daily", params={"day": "2026-12-21"})   # example cameras file: Day/Night
    assert r.status_code == 200
    body = r.json()
    assert {"day", "totals", "by_zone", "by_shift", "by_type", "by_hour", "hotspots",
            "false_alarm_share", "alerts_by_shift"} <= body.keys()
    assert body["totals"]["events"] == 6
    assert client.get("/api/reports/daily").status_code == 200
    assert client.get("/api/reports/daily", params={"day": "21-12-2026"}).status_code == 422
