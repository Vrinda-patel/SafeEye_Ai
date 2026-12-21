"""Work shifts from cameras.yaml (site.shifts), in the PC's local time.

A shift can cross midnight (Night 20:00-08:00). Shifts must not overlap; a time
that is in no shift is "off-shift". With no shifts configured, the whole day is
one shift called "All day".

A *site day* starts when the first shift starts, so a night shift is never split:
with Day 08:00-20:00 and Night 20:00-08:00, site day D runs from D 08:00 to D+1 08:00.
Without shifts it runs from midnight to midnight.
"""
from __future__ import annotations

from datetime import date, datetime, time, timedelta
from typing import List, Optional, Tuple

from pydantic import BaseModel, Field, model_validator

ALL_DAY = "All day"
OFF_SHIFT = "Off-shift"
DAY_MINUTES = 24 * 60
HHMM = r"^([01]\d|2[0-3]):[0-5]\d$"


def to_minutes(hhmm: str) -> int:
    h, m = hhmm.split(":")
    return int(h) * 60 + int(m)


class Shift(BaseModel):
    name: str = Field(min_length=1)
    start: str = Field(pattern=HHMM)   # "08:00", local time
    end: str = Field(pattern=HHMM)     # end is not included; end < start means it crosses midnight

    @model_validator(mode="after")
    def _not_empty(self) -> "Shift":
        if self.start == self.end:
            raise ValueError(f"shift '{self.name}' starts and ends at {self.start}; it must have a length")
        return self

    def minutes(self) -> range:
        """Minutes of the day covered by this shift (may wrap past midnight)."""
        s, e = to_minutes(self.start), to_minutes(self.end)
        return range(s, e) if s < e else range(s, e + DAY_MINUTES)

    def contains(self, local: datetime) -> bool:
        m = local.hour * 60 + local.minute
        covered = self.minutes()
        return m in covered or m + DAY_MINUTES in covered  # the second case: after midnight


def check_no_overlap(shifts: List[Shift]) -> List[Shift]:
    names = [s.name for s in shifts]
    dupes = sorted({n for n in names if names.count(n) > 1})
    if dupes:
        raise ValueError(f"duplicate shift name(s): {dupes}")
    owner: dict = {}
    for s in shifts:
        for m in s.minutes():
            minute = m % DAY_MINUTES
            if minute in owner:
                raise ValueError(f"shifts '{owner[minute]}' and '{s.name}' overlap "
                                 f"at {minute // 60:02d}:{minute % 60:02d}")
            owner[minute] = s.name
    return shifts


def shift_at(shifts: List[Shift], local: datetime) -> Optional[str]:
    """Name of the shift a local time falls in; ALL_DAY with no shifts; None when off-shift."""
    if not shifts:
        return ALL_DAY
    return next((s.name for s in shifts if s.contains(local)), None)


def day_start(shifts: List[Shift]) -> time:
    """Local time a site day starts: the start of the first shift, or midnight."""
    if not shifts:
        return time(0, 0)
    m = to_minutes(shifts[0].start)
    return time(m // 60, m % 60)


def site_day_of(shifts: List[Shift], local: datetime) -> date:
    """The site day a local time belongs to (07:59 belongs to the previous day with an 08:00 start)."""
    return local.date() if local.time() >= day_start(shifts) else local.date() - timedelta(days=1)


def site_day_bounds(shifts: List[Shift], day: date) -> Tuple[datetime, datetime]:
    """[start, end) of a site day, in local time."""
    start = datetime.combine(day, day_start(shifts))
    return start, start + timedelta(days=1)
