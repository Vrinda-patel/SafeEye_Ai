"""Tests for the PPE rule engine."""
from conftest import det

from safeeye.rules import (V2_CLASSES, can_judge_missing, canonical_label, evaluate_frame_rules,
                           model_capabilities)

PERSON = [100, 100, 200, 400]
HEAD = [130, 90, 170, 140]      # partly above the person box, like a real helmet
TORSO = [110, 160, 190, 260]
FEET = [110, 370, 190, 400]
HANDS = [100, 250, 130, 280]


def types(violations):
    return sorted(v["type"] for v in violations)


def test_no_helmet_class_is_a_violation_not_a_helmet():
    # The original bug: "no-helmet" contains "helmet" and was counted as wearing one.
    v = evaluate_frame_rules([det("Person", PERSON), det("No-Helmet", HEAD), det("Vest", TORSO)])
    assert types(v) == ["No Helmet"]
    assert v[0]["reason"] == "detected" and v[0]["item"] == "helmet"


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
    assert types(v) == ["No Helmet"] and v[0]["reason"] == "missing"


def test_ppe_on_another_person_does_not_count():
    other = [400, 100, 500, 400]
    v = evaluate_frame_rules([det("Person", PERSON), det("Person", other),
                              det("Helmet", HEAD), det("Vest", TORSO)])
    assert [(x["type"], x["person_id"]) for x in v] == [("No Helmet", 1), ("No Vest", 1)]


def test_duplicate_person_classes_count_once():
    v = evaluate_frame_rules([det("Person", PERSON, 0.9), det("PERSON", [102, 101, 201, 398], 0.8)])
    assert types(v) == ["No Helmet", "No Vest"]


def test_negative_detection_without_person_still_reported():
    v = evaluate_frame_rules([det("No-Helmet", HEAD, track_id=7)])
    assert types(v) == ["No Helmet"] and v[0]["person_id"] is None and v[0]["track_id"] == 7


def test_required_items_are_configurable():
    v = evaluate_frame_rules([det("Person", PERSON), det("Helmet", HEAD), det("Vest", TORSO)],
                             required={"helmet", "vest", "mask"})
    assert types(v) == ["No Mask"]


def test_gloves_only_flagged_when_checked():
    dets = [det("No-Gloves", HANDS)]
    assert evaluate_frame_rules(dets) == []
    assert types(evaluate_frame_rules(dets, checked={"gloves"})) == ["No Gloves"]


def test_required_item_also_counts_when_explicitly_missing():
    # required implies checked: an explicit No-X is a violation even if not in `checked`
    v = evaluate_frame_rules([det("No-Gloves", HANDS)], required={"gloves"}, checked=set())
    assert types(v) == ["No Gloves"]


def test_stronger_positive_beats_weaker_negative():
    v = evaluate_frame_rules([det("Person", PERSON), det("Helmet", HEAD, 0.9), det("No-Helmet", HEAD, 0.4),
                              det("Vest", TORSO)])
    assert v == []


def test_violation_uses_person_track_id():
    v = evaluate_frame_rules([det("Person", PERSON, track_id=3), det("No-Helmet", HEAD, track_id=9),
                              det("Vest", TORSO)])
    assert v[0]["track_id"] == 3


def test_all_model_classes_are_mapped():
    names = ['BOOTS', 'Boots', 'GLASS', 'GLOVE', 'Glass', 'Glove', 'Gloves', 'Googles', 'HELMET',
             'Helmet', 'MASK', 'No-Gloves', 'No-Helmet', 'No-Shoes', 'No-Vest', 'PERSON', 'Person',
             'Shoes', 'VEST', 'Vest']
    assert all(canonical_label(n) for n in names)
    assert canonical_label("No-Helmet") == "no_helmet"


# ---------------------------------------------------------------- rules with a person class

def _person(box, conf=0.9):
    return {"label": "person", "conf": conf, "box": box, "track_id": 1}


def test_missing_needs_a_person_big_enough_to_judge():
    far = [_person([500, 300, 520, 360])]  # 60 px tall in a 720 px frame
    near = [_person([500, 100, 700, 600])]
    kw = dict(required={"helmet"}, checked=set(), frame_size=(1280, 720), min_person_height=0.15)
    assert evaluate_frame_rules(far, **kw) == []
    assert [v["reason"] for v in evaluate_frame_rules(near, **kw)] == ["missing"]
    # without frame_size the old behaviour is kept
    assert len(evaluate_frame_rules(far, required={"helmet"}, checked=set())) == 1


def test_missing_skips_cut_off_head_and_feet():
    assert not can_judge_missing("helmet", [100, 0, 300, 700], (1280, 720))     # head cut at the top
    assert can_judge_missing("shoes", [100, 0, 300, 600], (1280, 720))
    assert not can_judge_missing("shoes", [100, 100, 300, 720], (1280, 720))    # feet cut at the bottom
    assert can_judge_missing("vest", [100, 0, 300, 720], (1280, 720))
    # an explicit No-Helmet is still a violation even when the head touches the edge
    dets = [_person([100, 0, 300, 700]), {"label": "No-Helmet", "conf": 0.7, "box": [150, 0, 250, 80], "track_id": None}]
    v = evaluate_frame_rules(dets, required={"helmet"}, checked=set(), frame_size=(1280, 720), min_person_height=0.15)
    assert [x["reason"] for x in v] == ["detected"]


def test_model_capabilities():
    v1 = model_capabilities(["BOOTS", "Helmet", "MASK", "No-Helmet", "Person", "Weird"])
    assert v1["has_person"] and v1["unknown"] == ["Weird"]
    assert v1["items"]["helmet"] == {"positive": True, "negative": True}
    assert v1["items"]["vest"] == {"positive": False, "negative": False}
    v2 = model_capabilities(V2_CLASSES)
    assert v2["unknown"] == [] and all(v2["items"][i]["negative"] for i in ("helmet", "vest", "shoes", "gloves"))
