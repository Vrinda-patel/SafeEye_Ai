"""Turns per-frame violations into events: one event per tracked violation.

A violation becomes an event only after it has been seen for `min_duration`
seconds (short drop-outs up to `max_gap` are tolerated). The same tracked
violation is not reported again until it has been gone for `memory` seconds.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Hashable, List, Optional


@dataclass
class _Track:
    first_seen: float
    last_seen: float
    hits: int = 0
    emitted_at: Optional[float] = None
    best: Dict = field(default_factory=dict)


class EventTracker:
    def __init__(self, min_duration: float = 3.0, max_gap: float = 1.5,
                 memory: float = 600.0, min_hits: int = 3, grid: int = 64):
        self.min_duration = min_duration
        self.max_gap = max_gap
        self.memory = memory
        self.min_hits = min_hits
        self.grid = grid
        self._tracks: Dict[Hashable, _Track] = {}

    def key_for(self, v: Dict) -> Hashable:
        tid = v.get("track_id")
        if tid is not None:
            return (v["type"], "t", int(tid))
        # No tracker id: fall back to a coarse position cell.
        b = v["box"]
        return (v["type"], "g", int((b[0] + b[2]) / 2 // self.grid), int((b[1] + b[3]) / 2 // self.grid))

    def update(self, violations: List[Dict], t: float) -> List[Dict]:
        """Feed one frame's violations at time `t` (seconds). Returns newly confirmed events."""
        confirmed: List[Dict] = []
        seen = set()
        for v in violations:
            key = self.key_for(v)
            if key in seen:
                continue
            seen.add(key)
            tr = self._tracks.get(key)
            if tr is None or (tr.emitted_at is None and t - tr.last_seen > self.max_gap):
                tr = _Track(first_seen=t, last_seen=t)
                self._tracks[key] = tr
            tr.last_seen = t
            tr.hits += 1
            if v.get("conf", 0) >= tr.best.get("conf", -1):
                tr.best = v
            if tr.emitted_at is None and t - tr.first_seen >= self.min_duration and tr.hits >= self.min_hits:
                tr.emitted_at = t
                confirmed.append({**tr.best, "box": v["box"], "first_seen": tr.first_seen,
                                  "duration": t - tr.first_seen})
        self._expire(t)
        return confirmed

    def _expire(self, t: float) -> None:
        for key, tr in list(self._tracks.items()):
            idle = t - tr.last_seen
            if (tr.emitted_at is None and idle > self.max_gap) or (tr.emitted_at is not None and idle > self.memory):
                del self._tracks[key]

    @property
    def active(self) -> int:
        return len(self._tracks)
