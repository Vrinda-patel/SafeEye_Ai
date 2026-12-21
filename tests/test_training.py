"""Model v2 tooling: dataset builder, evaluator, and the rule changes that come with a person class."""
import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest
import yaml
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "training"))

import evaluate as ev  # noqa: E402
import prepare_dataset as prep  # noqa: E402
from safeeye.rules import V2_CLASSES  # noqa: E402


# ---------------------------------------------------------------- helpers

def _img(path: Path, seed: int, size=(64, 48)) -> None:
    rng = np.random.default_rng(seed)
    Image.fromarray(rng.integers(0, 255, (size[1], size[0], 3), dtype=np.uint8)).save(path)


def _roboflow_dataset(root: Path) -> None:
    """Tiny Roboflow-style export with the problems the real one has."""
    root.mkdir(parents=True)
    names = ["BOOTS", "Helmet", "MASK", "No-Helmet", "PERSON"]
    (root / "data.yaml").write_text(yaml.safe_dump({
        "names": names, "nc": len(names),
        "roboflow": {"license": "CC BY 4.0", "url": "https://example.org/ds"}}))
    files = [
        # split, file name, image seed, label lines
        ("train", "a_jpg.rf.111.jpg", 1, ["1 0.5 0.5 0.2 0.2", "2 0.3 0.3 0.1 0.1"]),   # MASK dropped
        ("train", "b_jpg.rf.222.jpg", 2, ["0 0.5 0.8 0.2 0.1"]),                         # BOOTS -> shoes
        ("train", "b_jpg.rf.333.jpg", 3, ["3 0.5 0.2 0.2 0.2"]),                         # same photo name, other copy: fine in one split
        ("train", "leak_jpg.rf.444.jpg", 4, ["1 0.5 0.5 0.2 0.2"]),                      # flipped copy of a test photo
        ("test", "leak_jpg.rf.555.jpg", 5, ["1 0.5 0.5 0.2 0.2"]),
        ("valid", "dup_jpg.rf.666.jpg", 6, ["4 0.5 0.5 0.4 0.8"]),                       # PERSON label kept
        ("train", "c_jpg.rf.777.jpg", 6, ["4 0.5 0.5 0.4 0.8"]),                         # same bytes as a val image
        ("train", "poly_jpg.rf.888.jpg", 8, ["1 0.1 0.1 0.3 0.1 0.3 0.3 0.1 0.3"]),     # polygon label
    ]
    for split, name, seed, lines in files:
        (root / split / "images").mkdir(parents=True, exist_ok=True)
        (root / split / "labels").mkdir(parents=True, exist_ok=True)
        _img(root / split / "images" / name, seed)
        (root / split / "labels" / (Path(name).stem + ".txt")).write_text("\n".join(lines) + "\n")


def _labels(out: Path, split: str):
    rows = {}
    for f in (out / "labels" / split).glob("*.txt"):
        rows[f.stem] = [line.split() for line in f.read_text().splitlines() if line.strip()]
    return rows


# ---------------------------------------------------------------- prepare_dataset

def test_prepare_maps_classes_and_removes_leaks(tmp_path):
    src, out = tmp_path / "rf", tmp_path / "out"
    _roboflow_dataset(src)
    report = prep.prepare([(src, None, "rf")], out, person_fn=None, review=False)

    assert report["input_images"] == 8
    assert report["removed_images"] == {"leak_train_copy_of_test": 1, "leak_train_copy_of_val": 1}
    assert report["dropped_labels_by_class"] == {"MASK": 1}
    assert {s: report["splits"][s]["images"] for s in ("train", "val", "test")} == {"train": 4, "val": 1, "test": 1}

    data = yaml.safe_load((out / "data.yaml").read_text())
    assert "path" not in data  # relative to the yaml file, so the folder can be moved to Colab
    assert [data["names"][i] for i in range(len(V2_CLASSES))] == list(V2_CLASSES)

    train = _labels(out, "train")
    classes = sorted(V2_CLASSES[int(r[0])] for rows in train.values() for r in rows)
    assert classes == ["helmet", "helmet", "no_helmet", "shoes"]
    poly = [rows for rows in train.values() if len(rows) == 1 and abs(float(rows[0][3]) - 0.2) < 1e-6
            and abs(float(rows[0][1]) - 0.2) < 1e-6]
    assert poly, "polygon label should become its bounding box (centre 0.2, size 0.2)"
    assert [V2_CLASSES[int(r[0])] for rows in _labels(out, "val").values() for r in rows] == ["person"]
    # images are placed under short names and listed in the manifest
    assert len(list((out / "images" / "train").iterdir())) == 4
    assert (out / "manifest.csv").read_text().count("\n") == 1 + 6
    assert "CC BY 4.0" in (out / "README.md").read_text()


def test_prepare_adds_person_boxes_once(tmp_path):
    src, out = tmp_path / "rf", tmp_path / "out"
    _roboflow_dataset(src)

    def fake_people(paths):
        # a confident person around the image centre (where the helmet labels are), a weak one,
        # and a confident one on the left edge with nothing labelled inside (like a close-up of a foot)
        return {p: [(0.9, 0.3, 0.1, 0.7, 0.9), (0.2, 0.3, 0.1, 0.7, 0.9), (0.9, 0.0, 0.5, 0.15, 0.95)]
                for p in paths}

    report = prep.prepare([(src, None, "rf")], out, person_fn=fake_people, person_conf=0.4, review=True)
    # kept images with a helmet or no_helmet near the centre: a, b(333), leak(test), poly? (no: top-left) -> 3;
    # the val image already has a PERSON box in the same place, so it is not added again
    assert report["persons"]["added"] == 3
    assert report["persons"]["skipped"] == {"no_head_or_vest_inside": 8, "already_labelled": 1}
    val_rows = list(_labels(out, "val").values())[0]
    assert sum(1 for r in val_rows if V2_CLASSES[int(r[0])] == "person") == 1
    assert report["review_sheets"] and (out / "review" / report["review_sheets"][0]).exists()

    loose = prep.prepare([(src, None, "rf")], tmp_path / "loose", person_fn=fake_people, review=False,
                         require_anchor=False)
    assert loose["persons"]["added"] == 6 * 2 - 1


def test_flat_source_and_split_parsing(tmp_path):
    flat = tmp_path / "india"
    (flat / "images").mkdir(parents=True)
    (flat / "labels").mkdir()
    (flat / "classes.txt").write_text("helmet\nno_helmet\nperson\n")
    _img(flat / "images" / "site1_0001.jpg", 10)
    (flat / "labels" / "site1_0001.txt").write_text("1 0.5 0.5 0.1 0.1\n2 0.5 0.5 0.3 0.9\n")
    assert prep.parse_src(f"{flat}=valid") == (flat, "val")
    report = prep.prepare([(flat, "test", "india")], tmp_path / "out", person_fn=None, review=False)
    assert report["splits"]["test"]["boxes"]["no_helmet"] == 1
    assert report["splits"]["test"]["boxes"]["person"] == 1
    with pytest.raises(SystemExit):
        prep.parse_src(f"{flat}=holdout")


# ---------------------------------------------------------------- evaluate

def test_average_precision_basics():
    assert ev.average_precision([(0.9, True), (0.8, True)], 2) == pytest.approx(1.0)
    assert ev.average_precision([], 3) == 0.0
    assert math.isnan(ev.average_precision([], 0))
    # one false positive ranked first: precision 0.5 at full recall -> AP ~ 0.5... at least below 1
    ap = ev.average_precision([(0.95, False), (0.9, True)], 1)
    assert 0.45 < ap < 0.55
    # half the objects found at precision 1
    assert ev.average_precision([(0.9, True)], 2) == pytest.approx(51 / 101)


def test_matching_and_class_merge():
    gts = [("helmet", [0, 0, 10, 10]), ("helmet", [20, 0, 30, 10])]
    dets = [("helmet", 0.9, [0, 0, 10, 10]), ("helmet", 0.8, [0, 0, 10, 10]), ("vest", 0.7, [20, 0, 30, 10])]
    m = ev.match_image(gts, dets)
    assert m == [("helmet", 0.9, True), ("helmet", 0.8, False), ("vest", 0.7, False)]
    # v1 predicts 'Helmet' and 'HELMET' on the same head: after mapping they are merged into one
    merged = ev.nms_per_class([("helmet", 0.9, [0, 0, 10, 10]), ("helmet", 0.6, [1, 0, 10, 10]),
                               ("vest", 0.5, [0, 0, 10, 10])])
    assert [(c, s) for c, s, _ in merged] == [("helmet", 0.9), ("vest", 0.5)]


def test_violation_metrics_counts_false_alarms():
    size = (100, 100)
    rows = [
        ([("no_helmet", [10, 10, 30, 30])], [("no_helmet", 0.8, [10, 10, 30, 30])], size),  # caught
        ([("no_helmet", [10, 10, 30, 30])], [("helmet", 0.8, [10, 10, 30, 30])], size),     # missed
        ([("helmet", [10, 10, 30, 30])], [("no_helmet", 0.6, [50, 50, 70, 70])], size),     # false alarm
        ([], [("no_helmet", 0.1, [10, 10, 30, 30])], size),                                 # below threshold
    ]
    m = ev.violation_metrics(rows, conf=0.25)["helmet"]
    assert (m["tp"], m["fn"], m["fp"], m["clean_images"]) == (1, 1, 1, 2)
    assert m["recall"] == 0.5 and m["false_alarm_rate"] == 0.5


def test_load_split_reads_prepared_layout(tmp_path):
    src, out = tmp_path / "rf", tmp_path / "out"
    _roboflow_dataset(src)
    prep.prepare([(src, None, "rf")], out, person_fn=None, review=False)
    images, labels, names = ev.load_split(out, "train")
    assert len(images) == 4 and names == list(V2_CLASSES)
    assert sorted(c for rows in labels.values() for c, _ in rows) == ["helmet", "helmet", "no_helmet", "shoes"]


def test_person_cache_reuse_needs_no_model(tmp_path):
    imgs = []
    for i in range(2):
        imgs.append(tmp_path / f"{i}.jpg")
        _img(imgs[-1], 20 + i)
    old = tmp_path / "person_cache_yolo26m.json"
    old.write_text(json.dumps({"model": "yolo26m.pt", "min_conf": 0.2, "results": {
        prep.md5_file(p): [[0.9, 0.1, 0.1, 0.5, 0.9]] for p in imgs}}))
    # every image is in the reused cache, so no model is loaded (this would fail: the model file does not exist)
    run = prep.yolo_person_fn(str(tmp_path / "missing-yolo26s.pt"), tmp_path / "person_cache_yolo26s.json",
                              reuse=[old])
    out = run(imgs)
    assert out[imgs[0]] == [(0.9, 0.1, 0.1, 0.5, 0.9)]
    assert run.provenance == {"yolo26m.pt": 2}
