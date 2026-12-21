"""Work shifts from cameras.yaml (site.shifts), in the PC's local time.

A shift can cross midnight (Night 20:00-08:00). Shifts must not overlap; a time
that is in no shift is "off-shift". With no shifts configured, the whole day is
one shift called "All day".
"""
from __future__ import annotations

from datetime import datetime
from typing import List, Optional

from pydantic import BaseModel, Field, model_validator

ALL_DAY = "All day"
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
