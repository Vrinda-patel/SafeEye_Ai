"""Zones: different PPE rules for different parts of a camera view.

Zone polygons use normalized coordinates (0..1), so they work at any resolution.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple


@dataclass(frozen=True)
class Policy:
    required: frozenset  # absence on a person is a violation
    checked: frozenset   # an explicit "No-X" detection is a violation

    def allows(self, violation: Dict) -> bool:
        if violation.get("reason") == "detected":
            return violation["item"] in self.checked or violation["item"] in self.required
        return violation["item"] in self.required


@dataclass
class Zone:
    name: str
    polygon: List[Tuple[float, float]]
    policy: Optional[Policy] = None  # None = use the camera policy
    ignore: bool = False             # no violations at all inside (e.g. office, road outside site)
    extra: dict = field(default_factory=dict)


def point_in_polygon(x: float, y: float, polygon: Sequence[Tuple[float, float]]) -> bool:
    """Ray casting. Points exactly on an edge may fall either way."""
    inside = False
    n = len(polygon)
    j = n - 1
    for i in range(n):
        xi, yi = polygon[i]
        xj, yj = polygon[j]
        if (yi > y) != (yj > y) and x < (xj - xi) * (y - yi) / ((yj - yi) or 1e-12) + xi:
            inside = not inside
        j = i
    return inside


def find_zone(box: List[int], zones: Sequence[Zone], width: int, height: int) -> Optional[Zone]:
    """First zone containing the box centre (zones listed first win)."""
    if not zones or width <= 0 or height <= 0:
        return None
    cx = (box[0] + box[2]) / 2 / width
    cy = (box[1] + box[3]) / 2 / height
    for z in zones:
        if point_in_polygon(cx, cy, z.polygon):
            return z
    return None


def union_items(default: Policy, zones: Sequence[Zone]) -> Tuple[frozenset, frozenset]:
    """All items any part of the view cares about (evaluate once, filter per zone)."""
    req, chk = set(default.required), set(default.checked)
    for z in zones:
        if z.policy:
            req |= z.policy.required
            chk |= z.policy.checked
    return frozenset(req), frozenset(chk)


def apply_policy(violations: List[Dict], default: Policy, zones: Sequence[Zone],
                 width: int, height: int) -> List[Dict]:
    out = []
    for v in violations:
        zone = find_zone(v["box"], zones, width, height)
        if zone and zone.ignore:
            continue
        policy = (zone.policy if zone and zone.policy else default)
        if policy.allows(v):
            out.append({**v, "zone": zone.name if zone else None})
    return out
