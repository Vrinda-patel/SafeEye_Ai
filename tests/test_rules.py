"""Tests for the PPE rule engine (run: python -m pytest -q)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from utils import evaluate_frame_rules, canonical_label  # noqa: E402

PERSON = [100, 100, 200, 400]
HEAD = [130, 90, 170, 140]      # partly above the person box, like a real helmet
TORSO = [110, 160, 190, 260]
FEET = [110, 370, 190, 400]


def det(label, box, conf=0.9):
    return {"label": label.lower(), "box": box, "conf": conf}


def types(violations):
    return sorted(v["type"] for v in violations)


def test_no_helmet_class_is_a_violation_not_a_helmet():
    # The original bug: "no-helmet" contains "helmet" and was counted as wearing one.
    v = evaluate_frame_rules([det("Person", PERSON), det("No-Helmet", HEAD), det("Vest", TORSO)])
    assert types(v) == ["No Helmet"]


def test_no_vest_and_no_shoes_classes_are_violations():
    v = evaluate_frame_rules([det("Person", PERSON), det("Helmet", HEAD),
                              det("No-Vest", TORSO), det("No-Shoes", FEET)])
    assert types(v) == ["No Shoes", "No Vest"]


def test_fully_equipped_worker_has_no_violations():
    v = evaluate_frame_rules([det("PERSON", PERSON), det("HELMET", HEAD), det("VEST", TORSO),
                              det("Boots", FEET)])
    assert v == []


def test_missing_required_item_is_flagged_but_mask_is_not_by_default():
    v = evaluate_frame_rules([det("Person", PERSON), det("Vest", TORSO)])
    assert types(v) == ["No Helmet"]  # no "No Mask" spam


def test_ppe_on_another_person_does_not_count():
    other = [400, 100, 500, 400]
    v = evaluate_frame_rules([det("Person", PERSON), det("Person", other),
                              det("Helmet", HEAD), det("Vest", TORSO)])
    assert [(x["type"], x["person_id"]) for x in v] == [("No Helmet", 1), ("No Vest", 1)]


def test_duplicate_person_classes_count_once():
    v = evaluate_frame_rules([det("Person", PERSON, 0.9), det("PERSON", [102, 101, 201, 398], 0.8)])
    assert types(v) == ["No Helmet", "No Vest"]


def test_negative_detection_without_person_still_reported():
    v = evaluate_frame_rules([det("No-Helmet", HEAD)])
    assert types(v) == ["No Helmet"] and v[0]["person_id"] is None


def test_required_items_are_configurable():
    v = evaluate_frame_rules([det("Person", PERSON), det("Helmet", HEAD), det("Vest", TORSO)],
                             required={"helmet", "vest", "mask"})
    assert types(v) == ["No Mask"]


def test_all_model_classes_are_mapped():
    names = ['BOOTS', 'Boots', 'GLASS', 'GLOVE', 'Glass', 'Glove', 'Gloves', 'Googles', 'HELMET',
             'Helmet', 'MASK', 'No-Gloves', 'No-Helmet', 'No-Shoes', 'No-Vest', 'PERSON', 'Person',
             'Shoes', 'VEST', 'Vest']
    assert all(canonical_label(n) for n in names)
    assert canonical_label("No-Helmet") == "no_helmet"
