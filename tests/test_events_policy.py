"""Event tracker (debounce / one event per track) and zone policy tests."""
from safeeye.events import EventTracker
from safeeye.policy import Policy, Zone, apply_policy, find_zone, point_in_polygon


def v(track_id=1, type_="No Helmet", box=(100, 100, 150, 150), conf=0.8):
    return {"type": type_, "item": "helmet", "reason": "detected", "track_id": track_id,
            "box": list(box), "conf": conf}


def run(tracker, frames, fps=5.0, start=0.0):
    """frames: list of violation lists, one per frame. Returns (time, event) pairs."""
    out = []
    for i, vs in enumerate(frames):
        t = start + i / fps
        out += [(t, e) for e in tracker.update(vs, t)]
    return out


def test_short_violation_is_ignored():
    tr = EventTracker(min_duration=3.0, min_hits=3)
    assert run(tr, [[v()]] * 10) == []  # 2 seconds only


def test_long_violation_gives_exactly_one_event():
    tr = EventTracker(min_duration=3.0, min_hits=3)
    events = run(tr, [[v()]] * 100)  # 20 seconds
    assert len(events) == 1
    assert events[0][0] >= 3.0 and events[0][1]["duration"] >= 3.0


def test_short_dropouts_are_tolerated():
    tr = EventTracker(min_duration=3.0, max_gap=1.5, min_hits=3)
    frames = ([[v()]] * 5 + [[]] * 3) * 3  # visible 1s, hidden 0.6s, repeated
    assert len(run(tr, frames)) == 1


def test_long_gap_restarts_the_timer():
    tr = EventTracker(min_duration=3.0, max_gap=1.0, min_hits=3)
    frames = [[v()]] * 10 + [[]] * 10 + [[v()]] * 10  # 2s, gone 2s, 2s
    assert run(tr, frames) == []


def test_same_track_not_reported_again_within_memory():
    tr = EventTracker(min_duration=1.0, max_gap=1.0, memory=60.0, min_hits=2)
    frames = [[v()]] * 10 + [[]] * 20 + [[v()]] * 10  # back after 4s: same person, no new event
    assert len(run(tr, frames)) == 1


def test_same_track_reported_again_after_memory():
    tr = EventTracker(min_duration=1.0, max_gap=1.0, memory=2.0, min_hits=2)
    frames = [[v()]] * 10 + [[]] * 20 + [[v()]] * 10
    assert len(run(tr, frames)) == 2


def test_two_people_give_two_events():
    tr = EventTracker(min_duration=1.0, min_hits=2)
    events = run(tr, [[v(1), v(2, box=(300, 100, 350, 150))]] * 10)
    assert sorted(e["track_id"] for _, e in events) == [1, 2]


def test_untracked_violations_fall_back_to_position():
    tr = EventTracker(min_duration=1.0, min_hits=2)
    events = run(tr, [[v(None)]] * 10)
    assert len(events) == 1


# ---- zones ----
SQUARE = [(0.0, 0.0), (0.5, 0.0), (0.5, 1.0), (0.0, 1.0)]  # left half


def test_point_in_polygon():
    assert point_in_polygon(0.25, 0.5, SQUARE)
    assert not point_in_polygon(0.75, 0.5, SQUARE)


def test_find_zone_uses_box_centre():
    z = Zone("left", SQUARE)
    assert find_zone([10, 10, 60, 60], [z], 200, 100) is z
    assert find_zone([150, 10, 190, 60], [z], 200, 100) is None


def test_zone_policy_and_ignore():
    default = Policy(required=frozenset({"helmet"}), checked=frozenset({"helmet"}))
    welding = Zone("welding", SQUARE, policy=Policy(frozenset({"helmet"}), frozenset({"helmet", "gloves"})))
    office = Zone("office", [(0.5, 0.0), (1.0, 0.0), (1.0, 1.0), (0.5, 1.0)], ignore=True)
    gloves_left = {**v(), "type": "No Gloves", "item": "gloves", "box": [10, 10, 30, 30]}
    gloves_right = {**gloves_left, "box": [150, 10, 170, 30]}
    helmet_right = {**v(), "box": [150, 10, 170, 30]}
    out = apply_policy([gloves_left, gloves_right, helmet_right], default, [welding, office], 200, 100)
    assert [(o["type"], o["zone"]) for o in out] == [("No Gloves", "welding")]


def test_outside_zones_uses_camera_policy():
    default = Policy(required=frozenset({"helmet"}), checked=frozenset({"helmet"}))
    out = apply_policy([v()], default, [], 640, 480)
    assert out[0]["zone"] is None
