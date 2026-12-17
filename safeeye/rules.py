"""PPE rule engine: turns one frame's detections into violations.

Pure Python (no torch / OpenCV) so it is fast to test.

A detection is a dict: {"label": str, "conf": float, "box": [x1, y1, x2, y2], "track_id": int | None}
A violation is a dict:
    type      "No Helmet", ...
    item      "helmet", ...
    reason    "detected" (model saw e.g. No-Helmet) or "missing" (person without the item)
    person_id index of the person in this frame, or None when no person box matched
    track_id  tracker id of the person (or of the No-X box when there is no person)
    box       box of the person (or of the No-X detection)
    conf      confidence of the evidence
"""
from __future__ import annotations

from typing import Dict, Iterable, List, Optional, Tuple

# Exact mapping from model class names (lower-cased) to canonical names.
# Exact lookup on purpose: substring matching made "no-helmet" count as a
# helmet being worn, which hid real violations.
CLASS_MAP: Dict[str, str] = {
    "person": "person",
    "helmet": "helmet", "hardhat": "helmet", "hard-hat": "helmet",
    "no-helmet": "no_helmet", "no-hardhat": "no_helmet", "no_helmet": "no_helmet",
    "vest": "vest", "safety vest": "vest", "safety-vest": "vest",
    "no-vest": "no_vest", "no-safety vest": "no_vest", "no_vest": "no_vest",
    "shoes": "shoes", "shoe": "shoes", "boots": "shoes", "boot": "shoes", "safety_shoe": "shoes",
    "no-shoes": "no_shoes", "no_shoes": "no_shoes",
    "glove": "gloves", "gloves": "gloves",
    "no-gloves": "no_gloves", "no_gloves": "no_gloves",
    "glass": "goggles", "glasses": "goggles", "goggles": "goggles", "googles": "goggles",
    "mask": "mask", "face_mask": "mask", "n95": "mask",
    "no-mask": "no_mask", "no_mask": "no_mask",
}

# item -> (positive class, negative class or None, violation label)
PPE_ITEMS: Dict[str, Tuple[str, Optional[str], str]] = {
    "helmet": ("helmet", "no_helmet", "No Helmet"),
    "vest": ("vest", "no_vest", "No Vest"),
    "shoes": ("shoes", "no_shoes", "No Shoes"),
    "gloves": ("gloves", "no_gloves", "No Gloves"),
    "goggles": ("goggles", None, "No Goggles"),
    "mask": ("mask", "no_mask", "No Mask"),
}

ALL_ITEMS = frozenset(PPE_ITEMS)

# Class order of the v2 model. training/prepare_dataset.py writes labels in this order,
# so never reorder it: add new classes at the end.
V2_CLASSES: Tuple[str, ...] = (
    "person", "helmet", "no_helmet", "vest", "no_vest",
    "shoes", "no_shoes", "gloves", "no_gloves", "goggles",
)
# Absence counts as a violation only for these (needs a person box).
DEFAULT_REQUIRED = frozenset({"helmet", "vest"})
# An explicit "No-X" detection counts as a violation for these.
# Gloves/goggles are task-specific: enable them per camera or zone.
DEFAULT_CHECKED = frozenset({"helmet", "vest", "shoes"})
# Items worn on the head / feet: "missing" is not judged when that end of the person is cut off.
HEAD_ITEMS = frozenset({"helmet", "goggles", "mask"})
FEET_ITEMS = frozenset({"shoes"})


def canonical_label(label: str) -> Optional[str]:
    return CLASS_MAP.get(label.strip().lower())


def iou_box(a: List[int], b: List[int]) -> float:
    """IoU of two [x1, y1, x2, y2] boxes."""
    w = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    h = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = w * h
    if inter == 0:
        return 0.0
    area_a = max(0, a[2] - a[0]) * max(0, a[3] - a[1])
    area_b = max(0, b[2] - b[0]) * max(0, b[3] - b[1])
    return inter / float(area_a + area_b - inter + 1e-9)


def containment(inner: List[int], outer: List[int]) -> float:
    """Fraction of `inner` box area that lies inside `outer` box."""
    w = max(0, min(inner[2], outer[2]) - max(inner[0], outer[0]))
    h = max(0, min(inner[3], outer[3]) - max(inner[1], outer[1]))
    area = max(1, (inner[2] - inner[0]) * (inner[3] - inner[1]))
    return (w * h) / area


def _expand(box: List[int], frac: float = 0.15) -> List[int]:
    """Grow a person box a little (helmets often stick out above the box)."""
    w, h = box[2] - box[0], box[3] - box[1]
    return [int(box[0] - w * frac), int(box[1] - h * frac), int(box[2] + w * frac), int(box[3] + h * frac)]


def _dedupe(boxes: List[Dict], thresh: float = 0.6) -> List[Dict]:
    """The model has duplicate classes (PERSON/Person); drop overlapping repeats."""
    kept: List[Dict] = []
    for d in sorted(boxes, key=lambda d: d.get("conf", 0), reverse=True):
        if all(iou_box(d["box"], k["box"]) < thresh for k in kept):
            kept.append(d)
    return kept


def can_judge_missing(item: str, person_box: List[int], frame_size: Optional[Tuple[int, int]],
                      min_person_height: float = 0.0, edge_margin: float = 0.02) -> bool:
    """Is the person seen well enough to say an item is *missing* (not just undetected)?

    A small, far-away person or a head/feet cut off by the frame edge would otherwise
    raise "missing helmet/shoes" alerts for PPE the camera simply cannot see.
    """
    if not frame_size:
        return True
    w, h = frame_size
    x1, y1, x2, y2 = person_box
    if h > 0 and (y2 - y1) < min_person_height * h:
        return False
    if item in HEAD_ITEMS and y1 <= edge_margin * h:
        return False
    if item in FEET_ITEMS and y2 >= (1 - edge_margin) * h:
        return False
    return True


def evaluate_frame_rules(
    detections: List[Dict],
    required: Optional[Iterable[str]] = None,
    checked: Optional[Iterable[str]] = None,
    min_containment: float = 0.5,
    frame_size: Optional[Tuple[int, int]] = None,
    min_person_height: float = 0.0,
) -> List[Dict]:
    """Return PPE violations for one frame.

    For each person, an item is a violation when:
      - the item is in `checked` and the model sees its negative class (e.g. "No-Helmet")
        on the person with higher confidence than the positive class, or
      - the item is in `required`, nothing (positive or negative) is seen on the person,
        and the person is seen well enough to judge (see `can_judge_missing`; needs
        `frame_size` = (width, height) to apply).
    A box is "on" a person when most of it lies inside the (slightly expanded) person box.
    Negative detections that match no person are reported too (the v1 model
    rarely detects people).
    """
    required = DEFAULT_REQUIRED if required is None else frozenset(required)
    checked = DEFAULT_CHECKED if checked is None else frozenset(checked)
    checked = checked | required  # if absence is a violation, an explicit "No-X" is too

    by_cls: Dict[str, List[Dict]] = {}
    for d in detections:
        c = canonical_label(d["label"])
        if c:
            by_cls.setdefault(c, []).append(d)

    persons = _dedupe(by_cls.get("person", []))
    regions = [_expand(p["box"]) for p in persons]
    violations: List[Dict] = []

    for pid, (p, region) in enumerate(zip(persons, regions)):
        def best_on_person(cls: Optional[str]) -> Optional[Dict]:
            hits = [d for d in by_cls.get(cls, []) if cls and containment(d["box"], region) >= min_containment]
            return max(hits, key=lambda d: d.get("conf", 0)) if hits else None

        for item, (pos, neg, vtype) in PPE_ITEMS.items():
            if item not in required and item not in checked:
                continue
            pos_d, neg_d = best_on_person(pos), best_on_person(neg)
            base = {"type": vtype, "item": item, "person_id": pid,
                    "track_id": p.get("track_id"), "box": p["box"]}
            if neg_d is not None and item in checked and neg_d.get("conf", 0) >= (pos_d or {}).get("conf", 0):
                violations.append({**base, "reason": "detected", "conf": neg_d.get("conf", 0.0)})
            elif (pos_d is None and neg_d is None and item in required
                  and can_judge_missing(item, p["box"], frame_size, min_person_height)):
                violations.append({**base, "reason": "missing", "conf": p.get("conf", 0.0)})

    # Negative detections with no matching person box.
    for item, (pos, neg, vtype) in PPE_ITEMS.items():
        if not neg or item not in checked:
            continue
        for d in _dedupe(by_cls.get(neg, [])):
            if not any(containment(d["box"], r) >= min_containment for r in regions):
                violations.append({"type": vtype, "item": item, "reason": "detected", "person_id": None,
                                   "track_id": d.get("track_id"), "box": d["box"], "conf": d.get("conf", 0.0)})
    return violations


def model_capabilities(names: Iterable[str]) -> Dict:
    """What a model's class names let the rule engine do.

    Returns {"mapping": {model name: canonical or None}, "unknown": [...], "has_person": bool,
             "items": {item: {"positive": bool, "negative": bool}}}.
    Without a person class, "missing PPE" checks cannot run: only explicit "No-X" detections count.
    """
    mapping = {str(n): canonical_label(str(n)) for n in names}
    found = {c for c in mapping.values() if c}
    items = {item: {"positive": pos in found, "negative": bool(neg) and neg in found}
             for item, (pos, neg, _) in PPE_ITEMS.items()}
    return {"mapping": mapping, "unknown": sorted(n for n, c in mapping.items() if c is None),
            "has_person": "person" in found, "items": items}
