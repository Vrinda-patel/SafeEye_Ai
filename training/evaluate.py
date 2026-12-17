"""Score any PPE model on a SafeEye-format dataset split, the same way for every model.

Works with models whose class names differ (v1 has 'Helmet' and 'HELMET', v2 has 'helmet'):
predictions are mapped to the v2 classes with safeeye.rules.CLASS_MAP first, and repeated
boxes of the same class are merged, so old and new models are compared fairly.

Reports:
  - per class: AP50, precision and recall at the app's confidence threshold
  - per violation type (what users actually see): does the rule engine flag "No Helmet" etc.
    on images that really have one, and how often does it flag clean images (false alarms)
  - a confidence sweep to help choose SAFEEYE_CONF
  - speed on this computer

AP50 is COCO-style (101-point, as pycocotools). Ultralytics' own validator reports values about
0.01-0.04 higher, because it interpolates precision all the way to recall 1; compare models with this script.

Usage (from the repo folder):
    python training/evaluate.py --model model/best.pt --data ../datasets/ppe-v2 --split test --name v1
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from safeeye.rules import PPE_ITEMS, V2_CLASSES, canonical_label, evaluate_frame_rules, iou_box  # noqa: E402

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
# Violation types scored per image: items whose "No-X" class exists in the v2 classes.
SCORED_ITEMS = tuple(item for item, (_, neg, _) in PPE_ITEMS.items() if neg in V2_CLASSES)
SWEEP = (0.15, 0.25, 0.35, 0.5)

# A box here: (class name, conf, [x1, y1, x2, y2] in pixels)
Det = Tuple[str, float, List[int]]


# ---------------------------------------------------------------- pure scoring functions

def nms_per_class(dets: List[Det], iou_thr: float = 0.6) -> List[Det]:
    """Merge repeated boxes of the same class (v1 predicts 'Helmet' and 'HELMET' on one head)."""
    kept: List[Det] = []
    for d in sorted(dets, key=lambda d: -d[1]):
        if all(k[0] != d[0] or iou_box(k[2], d[2]) < iou_thr for k in kept):
            kept.append(d)
    return kept


def match_image(gts: List[Tuple[str, List[int]]], dets: List[Det], iou_thr: float = 0.5) -> List[Tuple[str, float, bool]]:
    """Greedy matching, highest confidence first. Returns (class, conf, is_true_positive) per detection."""
    used = set()
    out = []
    for cls, conf, box in sorted(dets, key=lambda d: -d[1]):
        best, best_iou = None, iou_thr
        for j, (gcls, gbox) in enumerate(gts):
            if j in used or gcls != cls:
                continue
            v = iou_box(box, gbox)
            if v >= best_iou:
                best, best_iou = j, v
        if best is not None:
            used.add(best)
        out.append((cls, conf, best is not None))
    return out


def average_precision(matches: Sequence[Tuple[float, bool]], n_gt: int) -> float:
    """COCO-style 101-point interpolated AP from (conf, is_tp) pairs."""
    if n_gt == 0:
        return float("nan")
    if not matches:
        return 0.0
    tp = fp = 0
    prec, rec = [], []
    for _, ok in sorted(matches, key=lambda m: -m[0]):
        tp, fp = tp + ok, fp + (not ok)
        prec.append(tp / (tp + fp))
        rec.append(tp / n_gt)
    for i in range(len(prec) - 2, -1, -1):  # precision envelope
        prec[i] = max(prec[i], prec[i + 1])
    ap, k = 0.0, 0
    for t in (i / 100 for i in range(101)):
        while k < len(rec) and rec[k] < t:
            k += 1
        ap += prec[k] if k < len(rec) else 0.0
    return ap / 101


def box_metrics(per_image: List[Tuple[List[Tuple[str, List[int]]], List[Det]]], classes: Iterable[str],
                conf: float, iou_thr: float = 0.5) -> Dict[str, Dict]:
    matches: Dict[str, List[Tuple[float, bool]]] = {c: [] for c in classes}
    n_gt = {c: 0 for c in classes}
    for gts, dets in per_image:
        for gcls, _ in gts:
            if gcls in n_gt:
                n_gt[gcls] += 1
        for cls, c, ok in match_image(gts, dets, iou_thr):
            if cls in matches:
                matches[cls].append((c, ok))
    out = {}
    for c in classes:
        sel = [ok for cf, ok in matches[c] if cf >= conf]
        tp = sum(sel)
        out[c] = {"gt": n_gt[c], "ap50": average_precision(matches[c], n_gt[c]),
                  "precision": tp / len(sel) if sel else float("nan"),
                  "recall": tp / n_gt[c] if n_gt[c] else float("nan")}
    return out


def violation_types(dets: List[Det], frame_size: Tuple[int, int]) -> set:
    """Violation types the app would flag in this frame (explicit No-X evidence only)."""
    as_dicts = [{"label": c, "conf": s, "box": b, "track_id": None} for c, s, b in dets]
    found = evaluate_frame_rules(as_dicts, required=(), checked=SCORED_ITEMS, frame_size=frame_size)
    return {v["item"] for v in found}


def violation_metrics(per_image: List[Tuple[List[Tuple[str, List[int]]], List[Det], Tuple[int, int]]],
                      conf: float) -> Dict[str, Dict]:
    """Per image: does the app flag item X exactly when a No-X box is labelled?"""
    counts = {i: {"tp": 0, "fp": 0, "fn": 0, "clean_images": 0} for i in SCORED_ITEMS}
    for gts, dets, size in per_image:
        truth = {item for item in SCORED_ITEMS if any(g[0] == PPE_ITEMS[item][1] for g in gts)}
        flagged = violation_types([d for d in dets if d[1] >= conf], size)
        for item in SCORED_ITEMS:
            c = counts[item]
            c["clean_images"] += item not in truth
            if item in flagged and item in truth:
                c["tp"] += 1
            elif item in flagged:
                c["fp"] += 1
            elif item in truth:
                c["fn"] += 1
    out = {}
    for item, c in counts.items():
        flagged, real = c["tp"] + c["fp"], c["tp"] + c["fn"]
        out[item] = {**c, "precision": c["tp"] / flagged if flagged else float("nan"),
                     "recall": c["tp"] / real if real else float("nan"),
                     "false_alarm_rate": c["fp"] / c["clean_images"] if c["clean_images"] else float("nan")}
    return out


# ---------------------------------------------------------------- data and model

def load_split(data_dir: Path, split: str) -> Tuple[List[Path], Dict[Path, List[Tuple[str, List[float]]]], List[str]]:
    meta = yaml.safe_load((data_dir / "data.yaml").read_text(encoding="utf-8"))
    names = meta["names"]
    names = [names[k] for k in sorted(names, key=int)] if isinstance(names, dict) else list(names)
    rel = meta.get(split) or f"images/{split}"
    img_dir = (data_dir / rel).resolve()
    parts = list(img_dir.parts)
    if "images" not in parts:
        raise SystemExit(f"Expected an 'images' folder in {img_dir}")
    k = len(parts) - 1 - parts[::-1].index("images")  # same rule as Ultralytics: last 'images' -> 'labels'
    lbl_dir = Path(*parts[:k], "labels", *parts[k + 1:])
    images = sorted(p for p in img_dir.iterdir() if p.suffix.lower() in IMAGE_EXTS)
    labels = {}
    for img in images:
        f = lbl_dir / (img.stem + ".txt")
        rows = []
        if f.exists():
            for line in f.read_text(encoding="utf-8").splitlines():
                p = line.split()
                if len(p) == 5:
                    c = canonical_label(names[int(p[0])])
                    if c in V2_CLASSES:
                        rows.append((c, [float(v) for v in p[1:]]))
        labels[img] = rows
    return images, labels, names


def to_pixels(rows: List[Tuple[str, List[float]]], w: int, h: int) -> List[Tuple[str, List[int]]]:
    return [(c, [int((xc - bw / 2) * w), int((yc - bh / 2) * h), int((xc + bw / 2) * w), int((yc + bh / 2) * h)])
            for c, (xc, yc, bw, bh) in rows]


def predict_all(model_path: Path, images: List[Path], imgsz: int, iou: float) -> Tuple[List, float, List[str]]:
    from ultralytics import YOLO

    model = YOLO(str(model_path))
    names = {int(k): str(v) for k, v in model.names.items()}
    model.predict(str(images[0]), imgsz=imgsz, verbose=False)  # warm-up
    out, total = [], 0.0
    for n, img in enumerate(images, 1):
        t = time.perf_counter()
        r = model.predict(str(img), conf=0.001, iou=iou, imgsz=imgsz, max_det=300, verbose=False)[0]
        total += time.perf_counter() - t
        h, w = r.orig_shape
        dets = []
        for b, c, s in zip(r.boxes.xyxy.tolist(), r.boxes.cls.tolist(), r.boxes.conf.tolist()):
            canon = canonical_label(names[int(c)])
            if canon in V2_CLASSES:
                dets.append((canon, float(s), [int(v) for v in b]))
        out.append((dets, (w, h)))
        if n % 100 == 0:
            print(f"  {n}/{len(images)} images", flush=True)
    return out, total / len(images) * 1000, sorted(set(names.values()))


# ---------------------------------------------------------------- report

def fmt(v: float) -> str:
    return "-" if v != v else f"{v:.2f}"  # NaN -> "-"


def markdown(r: Dict) -> str:
    lines = [f"# Evaluation: {r['name']}", "",
             f"Model `{r['model']}` on `{r['data']}` split **{r['split']}** ({r['images']} images), "
             f"confidence {r['conf']}, image size {r['imgsz']}, {r['ms_per_image']:.0f} ms/image on this computer.", "",
             "## Boxes per class", "", "| class | labelled boxes | AP50 | precision | recall |", "|---|---|---|---|---|"]
    for c, m in r["boxes"].items():
        lines.append(f"| {c} | {m['gt']} | {fmt(m['ap50'])} | {fmt(m['precision'])} | {fmt(m['recall'])} |")
    aps = [m["ap50"] for m in r["boxes"].values() if m["ap50"] == m["ap50"]]
    lines += ["", f"mAP50 over classes with labels: **{sum(aps) / len(aps):.3f}**" if aps else "", "",
              "## Violations per image (what the app flags)", "",
              "| violation | real | caught | missed | false alarms | precision | recall | false-alarm rate |",
              "|---|---|---|---|---|---|---|---|"]
    for item, m in r["violations"].items():
        lines.append(f"| No {item} | {m['tp'] + m['fn']} | {m['tp']} | {m['fn']} | {m['fp']} | "
                     f"{fmt(m['precision'])} | {fmt(m['recall'])} | {fmt(m['false_alarm_rate'])} |")
    lines += ["", "## Confidence sweep (violation recall / precision)", "",
              "| conf | " + " | ".join(f"No {i}" for i in SCORED_ITEMS) + " |", "|---|" + "---|" * len(SCORED_ITEMS)]
    for conf, per in r["sweep"].items():
        lines.append(f"| {conf} | " + " | ".join(f"{fmt(per[i]['recall'])} / {fmt(per[i]['precision'])}"
                                                 for i in SCORED_ITEMS) + " |")
    lines += ["", "Violation scores use labelled No-X boxes as the truth, so they do not cover "
                  "'person without any helmet box' cases. Person boxes in the v2 data are machine-made.", ""]
    return "\n".join(lines)


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--model", required=True, type=Path)
    ap.add_argument("--data", required=True, type=Path, help="dataset folder with data.yaml")
    ap.add_argument("--split", default="test")
    ap.add_argument("--name", help="label for the report (default: model file name)")
    ap.add_argument("--conf", type=float, default=0.25, help="the app's confidence threshold (SAFEEYE_CONF)")
    ap.add_argument("--iou", type=float, default=0.45, help="NMS IoU (SAFEEYE_IOU)")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--out", type=Path, default=Path("training/reports"), help="folder for the .md and .json report")
    args = ap.parse_args(argv)

    data_dir = args.data.resolve()
    images, labels, _ = load_split(data_dir, args.split)
    if not images:
        raise SystemExit(f"No images in split '{args.split}' of {data_dir}")
    print(f"Scoring {args.model} on {len(images)} images ...", flush=True)
    preds, ms, model_names = predict_all(args.model, images, args.imgsz, args.iou)

    rows = []
    for img, (dets, (w, h)) in zip(images, preds):
        rows.append((to_pixels(labels[img], w, h), nms_per_class(dets), (w, h)))
    classes = [c for c in V2_CLASSES]
    report = {
        "name": args.name or args.model.stem, "model": str(args.model), "model_classes": model_names,
        "data": data_dir.name, "split": args.split, "images": len(images), "conf": args.conf,
        "imgsz": args.imgsz, "ms_per_image": ms,
        "boxes": box_metrics([(g, d) for g, d, _ in rows], classes, args.conf),
        "violations": violation_metrics(rows, args.conf),
        "sweep": {str(c): violation_metrics(rows, c) for c in SWEEP},
    }
    args.out.mkdir(parents=True, exist_ok=True)
    stem = f"eval_{report['name']}_{args.split}"
    (args.out / f"{stem}.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    md = markdown(report)
    (args.out / f"{stem}.md").write_text(md, encoding="utf-8")
    print(md)
    print(f"Saved {args.out / (stem + '.md')}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
