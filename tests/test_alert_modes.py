"""Quiet mode and shift-hours alerts: events are always stored, alerts are gated (spec tests 4-5)."""
from datetime import datetime, timedelta, timezone

import numpy as np
import pytest
from conftest import StubDetector, det
from pydantic import ValidationError

from safeeye.cameras import EXAMPLE_FILE, CameraConfig, SiteConfig, load_cameras
from safeeye.pipeline import MemorySink, Pipeline
from safeeye.shifts import ALL_DAY, Shift, shift_at

FRAME = np.zeros((480, 640, 3), np.uint8)
DAY_ONLY = [{"name": "Day", "start": "08:00", "end": "20:00"}]
DAY_NIGHT = DAY_ONLY + [{"name": "Night", "start": "20:00", "end": "08:00"}]


class Recorder:
    """Stands in for both the alert dispatcher and the voice announcer."""

    def __init__(self):
        self.calls = []

    def dispatch(self, event_id, *args):
        self.calls.append(("phone", event_id))

    def announce(self, camera_id, zone, item, language, now_s):
        self.calls.append(("voice", item))
        return True


def utc_for_local(hour, minute=0):
    """The UTC wall time (naive, as the worker passes it) for a local time today."""
    local = datetime(2026, 12, 21, hour, minute)
    return local.astimezone(timezone.utc).replace(tzinfo=None)


def run(settings, site=None, camera_mode=None, local_hour=10):
    """6 s of one worker without a helmet; returns (stored events, alert calls)."""
    rec, sink = Recorder(), MemorySink()
    cam = CameraConfig(id="cam1", name="Gate", source=0, alert_mode=camera_mode, voice={"enabled": True})
    detector = StubDetector(lambda i: [det("No-Helmet", [100, 100, 150, 150], 0.8, 1)])
    p = Pipeline(cam, settings, detector, sink, dispatcher=rec, save_snapshots=False, announcer=rec,
                 site=SiteConfig(**(site or {})))
    t0 = utc_for_local(local_hour)
    for i in range(30):
        p.process(FRAME, i / 5, t0 + timedelta(seconds=i / 5))
    return sink.events, rec.calls


def test_live_mode_alerts_by_phone_and_voice(settings):
    events, calls = run(settings)
    assert len(events) == 1
    assert calls == [("phone", 1), ("voice", "helmet")]


def test_quiet_site_stores_the_event_but_alerts_nobody(settings):
    events, calls = run(settings, site={"alert_mode": "quiet"})
    assert len(events) == 1 and calls == []


def test_camera_override_works_both_ways(settings):
    _, calls = run(settings, site={"alert_mode": "quiet"}, camera_mode="live")
    assert calls == [("phone", 1), ("voice", "helmet")]
    events, calls = run(settings, site={"alert_mode": "live"}, camera_mode="quiet")
    assert len(events) == 1 and calls == []


def test_off_shift_event_is_stored_without_alert(settings):
    site = {"alerts_only_in_shifts": True, "shifts": DAY_ONLY}
    events, calls = run(settings, site=site, local_hour=21)       # 21:00, after the day shift
    assert len(events) == 1 and calls == []
    _, calls = run(settings, site=site, local_hour=10)            # 10:00, in the day shift
    assert calls == [("phone", 1), ("voice", "helmet")]


def test_shift_hours_rule_is_off_by_default_and_without_shifts(settings):
    _, calls = run(settings, site={"shifts": DAY_ONLY}, local_hour=21)
    assert len(calls) == 2                                         # rule not enabled
    _, calls = run(settings, site={"alerts_only_in_shifts": True}, local_hour=3)
    assert len(calls) == 2                                         # no shifts = always on shift


def test_shift_at_handles_midnight_and_gaps():
    shifts = [Shift(**s) for s in DAY_NIGHT]
    at = lambda h, m=0: shift_at(shifts, datetime(2026, 12, 21, h, m))  # noqa: E731
    assert at(8) == "Day" and at(19, 59) == "Day"
    assert at(20) == "Night" and at(23, 30) == "Night" and at(2) == "Night" and at(7, 59) == "Night"
    assert shift_at([Shift(**DAY_ONLY[0])], datetime(2026, 12, 21, 21)) is None   # gap: off-shift
    assert shift_at([], datetime(2026, 12, 21, 3)) == ALL_DAY


@pytest.mark.parametrize("bad", [
    [{"name": "A", "start": "08:00", "end": "20:00"}, {"name": "B", "start": "19:00", "end": "23:00"}],
    [{"name": "A", "start": "22:00", "end": "06:00"}, {"name": "B", "start": "05:00", "end": "09:00"}],
    [{"name": "A", "start": "08:00", "end": "12:00"}, {"name": "A", "start": "13:00", "end": "17:00"}],
    [{"name": "A", "start": "08:00", "end": "08:00"}],
    [{"name": "A", "start": "8am", "end": "20:00"}],
])
def test_bad_shifts_are_rejected_when_config_loads(bad):
    with pytest.raises(ValidationError):
        SiteConfig(shifts=bad)


def test_example_config_and_old_files_still_load():
    site = load_cameras(EXAMPLE_FILE).site
    assert site.alert_mode == "live" and [s.name for s in site.shifts] == ["Day", "Night"]
    old = SiteConfig(name="Old site")                             # a file written before Phase 3
    assert old.alert_mode == "live" and not old.alerts_only_in_shifts and old.shifts == []
    with pytest.raises(ValidationError):
        SiteConfig(alert_mode="loud")
