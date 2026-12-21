"""Build the SafeEye v2 training dataset from one or more YOLO-format exports.

Steps:
1. Read each source: a folder with data.yaml and train/valid/test split folders (a Roboflow
   export), or a flat images/ + labels/ folder given as  path=train  (or =val / =test).
2. Map every class name to the SafeEye v2 classes (safeeye.rules.V2_CLASSES) using the same
   name table as the app (safeeye.rules.CLASS_MAP). Classes we do not train (e.g. MASK) are dropped.
3. Remove leaks: copies of the same photo (same bytes, or the same original file name in a
   Roboflow export, which also catches flipped/rotated copies) are kept in ONE split only,
   test > val > train. Exact duplicates inside a split are kept once.
4. Add "person" boxes with a COCO-pretrained detector. Results are cached by image hash, so an
   interrupted run continues where it stopped and changing --person-conf needs no new inference.
5. Write images/<split>, labels/<split>, data.yaml, manifest.csv, report.json, README.md and
   review sheets (review/*.jpg) to spot-check the automatic person boxes.

Usage (from the repo folder):
    python training/prepare_dataset.py --src ../data --out ../datasets/ppe-v2
    python training/prepare_dataset.py --src ../data --src ../india_photos=train --out ../datasets/ppe-v2 --zip
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import logging
import os
import random
import shutil
import sys
import time
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from safeeye.rules import V2_CLASSES, canonical_label, containment, iou_box  # noqa: E402

log = logging.getLogger("prepare")

SPLITS = ("train", "val", "test")
SPLIT_ALIASES = {"train": "train", "valid": "val", "val": "val", "validation": "val", "test": "test"}
SPLIT_PRIORITY = {"test": 0, "val": 1, "train": 2}  # lower wins when a photo is in several splits
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
PERSON = V2_CLASSES.index("person")
# An automatic person box is kept only if one of these lies inside it. Without this, close-ups of
# feet, legs and gloved hands (common in this data) become "person" boxes, and SafeEye would then
# flag a "missing helmet" on a foot.
ANCHOR_CLASSES = frozenset(V2_CLASSES.index(c) for c in ("helmet", "no_helmet", "goggles", "vest", "no_vest"))

# A normalized YOLO box: (class index, x_center, y_center, width, height), all 0..1.
Box = Tuple[int, float, float, float, float]
# person_fn(list of image paths) -> {path: [(conf, x1, y1, x2, y2), ...]} with normalized corners.
PersonFn = Callable[[List[Path]], Dict[Path, List[Tuple[float, float, float, float, float]]]]


@dataclass
class Item:
    image: Path
    split: str
    source: str
    boxes: List[Box]
    md5: str
    name_key: str
    dropped_labels: Counter = field(default_factory=Counter)
    auto_persons: List[Tuple[float, float, float, float, float]] = field(default_factory=list)  # conf + xyxy

    @property
    def out_name(self) -> str:
        return f"{self.source}-{self.md5[:16]}{self.image.suffix.lower()}"


# ---------------------------------------------------------------- reading sources

def parse_src(spec: str) -> Tuple[Path, Optional[str]]:
    """'path' or 'path=train' -> (path, forced split or None)."""
    if "=" in spec:
        path, split = spec.rsplit("=", 1)
        if split.lower() not in SPLIT_ALIASES:
            raise SystemExit(f"Unknown split '{split}' in --src {spec} (use train, val or test)")
        return Path(path), SPLIT_ALIASES[split.lower()]
    return Path(spec), None


def read_names(root: Path) -> List[str]:
    for name in ("data.yaml", "data.yml", "dataset.yaml"):
        f = root / name
        if f.exists():
            names = yaml.safe_load(f.read_text(encoding="utf-8")).get("names")
            if isinstance(names, dict):
                return [str(names[k]) for k in sorted(names, key=int)]
            return [str(n) for n in names]
    classes = root / "classes.txt"  # CVAT / LabelImg style
    if classes.exists():
        return [line.strip() for line in classes.read_text(encoding="utf-8").splitlines() if line.strip()]
    raise SystemExit(f"No data.yaml or classes.txt in {root}")


def class_table(names: Sequence[str]) -> Dict[int, Optional[int]]:
    """Source class index -> v2 class index (None = dropped)."""
    table = {}
    for i, n in enumerate(names):
        c = canonical_label(n)
        table[i] = V2_CLASSES.index(c) if c in V2_CLASSES else None
    return table


def parse_label_line(parts: List[str]) -> Optional[Tuple[int, float, float, float, float]]:
    """A YOLO box line, or a polygon line (cls x1 y1 x2 y2 ...) turned into its bounding box."""
    if len(parts) < 5:
        return None
    cls = int(float(parts[0]))
    vals = [float(v) for v in parts[1:]]
    if len(vals) == 4:
        xc, yc, w, h = vals
    elif len(vals) % 2 == 0:
        xs, ys = vals[0::2], vals[1::2]
        x1, x2, y1, y2 = min(xs), max(xs), min(ys), max(ys)
        xc, yc, w, h = (x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1
    else:
        return None
    # clip to the image
    x1, y1 = max(0.0, xc - w / 2), max(0.0, yc - h / 2)
    x2, y2 = min(1.0, xc + w / 2), min(1.0, yc + h / 2)
    if x2 - x1 <= 1e-4 or y2 - y1 <= 1e-4:
        return None
    return cls, (x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1


def name_key(filename: str) -> str:
    """Original photo name: Roboflow adds '.rf.<hash>' to every exported copy."""
    return filename.split(".rf.")[0] if ".rf." in filename else Path(filename).stem


def md5_file(path: Path) -> str:
    return hashlib.md5(path.read_bytes()).hexdigest()


def find_split_dirs(root: Path, forced: Optional[str]) -> List[Tuple[str, Path, Path]]:
    """[(split, images_dir, labels_dir)] for a source."""
    if forced:
        img, lbl = root / "images", root / "labels"
        if not img.is_dir():
            raise SystemExit(f"{root} needs images/ and labels/ folders for --src {root}={forced}")
        return [(forced, img, lbl)]
    found = []
    for d in sorted(p for p in root.iterdir() if p.is_dir()):
        split = SPLIT_ALIASES.get(d.name.lower())
        if split and (d / "images").is_dir():  # Roboflow layout: train/images, train/labels
            found.append((split, d / "images", d / "labels"))
    if not found and (root / "images").is_dir():  # Ultralytics layout: images/train, labels/train
        for d in sorted(p for p in (root / "images").iterdir() if p.is_dir()):
            split = SPLIT_ALIASES.get(d.name.lower())
            if split:
                found.append((split, d, root / "labels" / d.name))
    if not found:
        raise SystemExit(f"No train/valid/test folders in {root}. For a flat folder use --src {root}=train")
    return found


def read_source(root: Path, forced: Optional[str], source: str) -> Tuple[List[Item], Dict]:
    # Absolute, normalized paths: Windows counts "..\" against its 260-character path limit
    # and Roboflow file names can be 200+ characters long.
    root = root.resolve()
    names = read_names(root)
    table = class_table(names)
    items: List[Item] = []
    missing_labels = 0
    for split, img_dir, lbl_dir in find_split_dirs(root, forced):
        for img in sorted(p for p in img_dir.iterdir() if p.suffix.lower() in IMAGE_EXTS):
            lbl = lbl_dir / (img.stem + ".txt")
            boxes, dropped = [], Counter()
            if lbl.exists():
                for line in lbl.read_text(encoding="utf-8").splitlines():
                    parsed = parse_label_line(line.split())
                    if parsed is None:
                        continue
                    cls, xc, yc, w, h = parsed
                    new = table.get(cls)
                    if new is None:
                        dropped[names[cls] if cls < len(names) else str(cls)] += 1
                    else:
                        boxes.append((new, xc, yc, w, h))
            else:
                missing_labels += 1
            items.append(Item(img, split, source, boxes, md5_file(img), name_key(img.name), dropped))
    info = {"path": str(root.resolve()), "classes": names,
            "class_map": {names[i]: (V2_CLASSES[j] if j is not None else None) for i, j in table.items()},
            "images": len(items), "images_without_label_file": missing_labels}
    meta = root / "data.yaml"
    if meta.exists():
        rf = (yaml.safe_load(meta.read_text(encoding="utf-8")) or {}).get("roboflow") or {}
        if rf:
            info["license"], info["url"] = rf.get("license"), rf.get("url")
    return items, info


# ---------------------------------------------------------------- leaks and duplicates

def remove_leaks(items: List[Item]) -> Tuple[List[Item], Counter]:
    """Keep each photo in one split only. Returns (kept items, drop reasons)."""
    parent = list(range(len(items)))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    first_by_key: Dict[Tuple, int] = {}
    for i, it in enumerate(items):
        for key in (("md5", it.md5), ("name", it.source, it.name_key)):
            j = first_by_key.setdefault(key, i)
            if j != i:
                parent[find(i)] = find(j)

    groups: Dict[int, List[int]] = defaultdict(list)
    for i in range(len(items)):
        groups[find(i)].append(i)

    kept, reasons = [], Counter()
    for members in groups.values():
        best = min(SPLIT_PRIORITY[items[i].split] for i in members)
        seen_md5 = set()
        for i in members:
            it = items[i]
            if SPLIT_PRIORITY[it.split] != best:
                reasons[f"leak_{it.split}_copy_of_{_split_name(best)}"] += 1
                continue
            if it.md5 in seen_md5:
                reasons["exact_duplicate"] += 1
                continue
            seen_md5.add(it.md5)
            kept.append(it)
    kept.sort(key=lambda it: (SPLIT_PRIORITY[it.split], it.source, it.image.name))
    return kept, reasons


def _split_name(priority: int) -> str:
    return next(s for s, p in SPLIT_PRIORITY.items() if p == priority)


# ---------------------------------------------------------------- automatic person boxes

def yolo_person_fn(model_name: str, cache_file: Path, min_conf: float = 0.2, imgsz: int = 640,
                   reuse: Sequence[Path] = ()) -> PersonFn:
    """Person detector with a JSON cache keyed by image md5 (inference is slow on CPU).

    `reuse`: cache files made by other person models; images found there are not detected again
    (e.g. start with yolo26m, finish faster with yolo26s). `run.provenance` counts images per model.
    """
    cache: Dict[str, List[List[float]]] = {}
    model_id = Path(model_name).name
    if cache_file.exists():
        data = json.loads(cache_file.read_text(encoding="utf-8"))
        if data.get("model") == model_id and data.get("min_conf", 1) <= min_conf:
            cache = data["results"]
            log.info("Person cache: %d images already done (%s)", len(cache), cache_file.name)
    borrowed: Dict[str, Tuple[str, List[List[float]]]] = {}
    for f in reuse:
        data = json.loads(Path(f).read_text(encoding="utf-8"))
        if data.get("min_conf", 1) > min_conf:
            log.warning("Not reusing %s: made with min_conf %s > %s", f, data.get("min_conf"), min_conf)
            continue
        for h, boxes in data["results"].items():
            borrowed.setdefault(h, (data.get("model", "?"), boxes))
        log.info("Reusing %d results made by %s (%s)", len(data["results"]), data.get("model"), Path(f).name)

    def save() -> None:
        tmp = cache_file.with_suffix(".tmp")
        tmp.write_text(json.dumps({"model": model_id, "min_conf": min_conf, "results": cache}), encoding="utf-8")
        os.replace(tmp, cache_file)

    def run(paths: List[Path]) -> Dict[Path, List[Tuple[float, float, float, float, float]]]:
        hashes = {p: md5_file(p) for p in paths}
        todo = [p for p in paths if hashes[p] not in cache and hashes[p] not in borrowed]
        if todo:
            from ultralytics import YOLO
            model = YOLO(model_name)
            person_ids = [k for k, v in model.names.items() if str(v).lower() == "person"]
            if not person_ids:
                raise SystemExit(f"{model_name} has no 'person' class; use a COCO model such as yolo26m.pt")
            log.info("Detecting people in %d images with %s (cached: %d)", len(todo), model_name, len(paths) - len(todo))
            t0, last_save = time.time(), time.time()
            for n, p in enumerate(todo, 1):
                r = model.predict(str(p), classes=person_ids, conf=min_conf, imgsz=imgsz, verbose=False)[0]
                h, w = r.orig_shape
                cache[hashes[p]] = [
                    [round(float(c), 4), round(float(b[0]) / w, 5), round(float(b[1]) / h, 5),
                     round(float(b[2]) / w, 5), round(float(b[3]) / h, 5)]
                    for b, c in zip(r.boxes.xyxy.tolist(), r.boxes.conf.tolist())
                ]
                if time.time() - last_save > 60 or n == len(todo):
                    save()
                    last_save = time.time()
                    rate = n / (time.time() - t0)
                    log.info("  people: %d/%d images (%.1f img/s, about %.0f min left)",
                             n, len(todo), rate, (len(todo) - n) / max(rate, 1e-6) / 60)
        out, provenance = {}, Counter()
        for p in paths:
            h = hashes[p]
            made_by, boxes = (model_id, cache[h]) if h in cache else borrowed[h]
            out[p] = [tuple(v) for v in boxes]
            provenance[made_by] += 1
        run.provenance = dict(provenance)
        return out

    return run


def add_persons(items: List[Item], person_fn: PersonFn, conf: float, min_size: float = 0.01,
                match_iou: float = 0.5, require_anchor: bool = True) -> Tuple[int, Counter]:
    """Add detected people as person boxes unless a labelled person box is already there.

    With `require_anchor`, a box is kept only if a head or vest label (ANCHOR_CLASSES) lies inside it.
    Returns (boxes added, skipped boxes by reason).
    """
    found = person_fn([it.image for it in items])
    added, skipped = 0, Counter()
    for it in items:
        existing = [_xyxy(b) for b in it.boxes if b[0] == PERSON]
        anchors = [_xyxy(b) for b in it.boxes if b[0] in ANCHOR_CLASSES]
        for c, x1, y1, x2, y2 in found.get(it.image, []):
            if c < conf or (x2 - x1) < min_size or (y2 - y1) < min_size:
                continue
            if any(iou_box(_scaled((x1, y1, x2, y2)), _scaled(e)) >= match_iou for e in existing):
                skipped["already_labelled"] += 1
                continue
            if require_anchor:
                w, h = x2 - x1, y2 - y1
                region = _scaled((x1 - 0.15 * w, y1 - 0.15 * h, x2 + 0.15 * w, y2 + 0.15 * h))
                if not any(containment(_scaled(a), region) >= 0.5 for a in anchors):
                    skipped["no_head_or_vest_inside"] += 1
                    continue
            it.boxes.append((PERSON, (x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1))
            it.auto_persons.append((c, x1, y1, x2, y2))
            added += 1
    return added, skipped


def _xyxy(b: Box) -> Tuple[float, float, float, float]:
    _, xc, yc, w, h = b
    return xc - w / 2, yc - h / 2, xc + w / 2, yc + h / 2


def _scaled(b: Iterable[float], s: int = 10000) -> List[int]:
    return [int(v * s) for v in b]


# ---------------------------------------------------------------- writing

def place_file(src: Path, dst: Path, copy: bool) -> None:
    if dst.exists():
        dst.unlink()
    if not copy:
        try:
            os.link(src, dst)  # hard link: no extra disk space
            return
        except OSError:
            pass
    shutil.copy2(src, dst)


def write_dataset(items: List[Item], out: Path, copy: bool) -> None:
    for split in SPLITS:
        (out / "images" / split).mkdir(parents=True, exist_ok=True)
        (out / "labels" / split).mkdir(parents=True, exist_ok=True)
    with open(out / "manifest.csv", "w", newline="", encoding="utf-8") as f:
        wr = csv.writer(f)
        wr.writerow(["file", "split", "source", "original", "boxes", "auto_persons"])
        for it in items:
            place_file(it.image, out / "images" / it.split / it.out_name, copy)
            lines = [f"{c} {xc:.6f} {yc:.6f} {w:.6f} {h:.6f}" for c, xc, yc, w, h in it.boxes]
            (out / "labels" / it.split / (Path(it.out_name).stem + ".txt")).write_text(
                "\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
            wr.writerow([it.out_name, it.split, it.source, str(it.image), len(it.boxes), len(it.auto_persons)])
    names = "\n".join(f"  {i}: {n}" for i, n in enumerate(V2_CLASSES))
    (out / "data.yaml").write_text(
        "# SafeEye PPE dataset v2, made by training/prepare_dataset.py\n"
        "# No 'path' key on purpose: paths are relative to this file, so the folder can be moved.\n"
        f"train: images/train\nval: images/val\ntest: images/test\n\nnc: {len(V2_CLASSES)}\nnames:\n{names}\n",
        encoding="utf-8")


def stats(items: List[Item]) -> Dict:
    out: Dict[str, Dict] = {}
    for split in SPLITS:
        sub = [it for it in items if it.split == split]
        boxes, imgs = Counter(), Counter()
        for it in sub:
            seen = set()
            for b in it.boxes:
                boxes[V2_CLASSES[b[0]]] += 1
                seen.add(V2_CLASSES[b[0]])
            for c in seen:
                imgs[c] += 1
        out[split] = {"images": len(sub), "background_images": sum(1 for it in sub if not it.boxes),
                      "boxes": {c: boxes[c] for c in V2_CLASSES}, "images_with": {c: imgs[c] for c in V2_CLASSES}}
    return out


def review_sheets(items: List[Item], out: Path, n_sheets: int = 3, grid: int = 4, tile: int = 320,
                  seed: int = 0) -> List[str]:
    """Contact sheets with the automatic person boxes (green) drawn on random and low-confidence images."""
    from PIL import Image, ImageDraw

    colors = {"person": (0, 200, 0)}
    (out / "review").mkdir(exist_ok=True)
    with_auto = [it for it in items if it.auto_persons]
    rng = random.Random(seed)
    picks = []
    per = grid * grid
    sample = rng.sample(with_auto, min(len(with_auto), per * n_sheets))
    for s in range(n_sheets):
        if sample[s * per:(s + 1) * per]:
            picks.append((f"persons_random_{s + 1}.jpg", sample[s * per:(s + 1) * per]))
    lowest = sorted(with_auto, key=lambda it: min(c for c, *_ in it.auto_persons))[:per]
    if lowest:
        picks.append(("persons_lowest_conf.jpg", lowest))

    written = []
    for fname, chosen in picks:
        sheet = Image.new("RGB", (tile * grid, tile * grid), "white")
        for k, it in enumerate(chosen):
            im = Image.open(it.image).convert("RGB")
            im.thumbnail((tile, tile))
            dr = ImageDraw.Draw(im)
            W, H = im.size
            for c, xc, yc, w, h in it.boxes:
                if c == PERSON:
                    continue
                dr.rectangle([(xc - w / 2) * W, (yc - h / 2) * H, (xc + w / 2) * W, (yc + h / 2) * H],
                             outline=(255, 140, 0) if V2_CLASSES[c].startswith("no_") else (60, 120, 255))
            for conf, x1, y1, x2, y2 in it.auto_persons:
                dr.rectangle([x1 * W, y1 * H, x2 * W, y2 * H], outline=colors["person"], width=3)
                dr.text((x1 * W + 3, y1 * H + 2), f"{conf:.2f}", fill=colors["person"])
            dr.text((4, H - 14), it.out_name[:40], fill=(255, 255, 0))
            sheet.paste(im, ((k % grid) * tile, (k // grid) * tile))
        sheet.save(out / "review" / fname, quality=85)
        written.append(fname)
    return written


def write_readme(out: Path, report: Dict) -> None:
    lines = ["# SafeEye PPE dataset v2", "",
             "Made by `training/prepare_dataset.py`. Do not edit by hand: change the script or the sources and run it again.",
             "", "## Classes", "", ", ".join(f"{i} {n}" for i, n in enumerate(V2_CLASSES)), "",
             "## Size", "", "| split | images | " + " | ".join(V2_CLASSES) + " |",
             "|---|---|" + "---|" * len(V2_CLASSES)]
    for split, s in report["splits"].items():
        lines.append(f"| {split} | {s['images']} | " + " | ".join(str(s["boxes"][c]) for c in V2_CLASSES) + " |")
    persons = report["persons"]
    if persons["model"]:
        by_model = persons.get("images_by_model") or {persons["model"]: report["kept_images"]}
        lines += ["", f"Person boxes added automatically: {persons['added']} (confidence >= {persons['conf']}; "
                      "images per model: " + ", ".join(f"{m} {n}" for m, n in by_model.items()) + "). "
                      "They are machine-made: check review/*.jpg before trusting them."]
    else:
        lines += ["", "No person boxes were added automatically."]
    lines += ["",
              "## Sources and licences", ""]
    for name, src in report["sources"].items():
        lic = src.get("license") or "unknown licence: check before sharing"
        url = f" <{src['url']}>" if src.get("url") else ""
        lines.append(f"- **{name}**: {src['images']} images, {lic}{url}")
    lines += ["", "CC BY 4.0 sources must be credited (name + link) wherever the model or data is shared.", ""]
    (out / "README.md").write_text("\n".join(lines), encoding="utf-8")


# ---------------------------------------------------------------- main

def prepare(sources: List[Tuple[Path, Optional[str], str]], out: Path, person_fn: Optional[PersonFn],
            person_conf: float = 0.4, person_model: str = "", copy: bool = False, review: bool = True,
            require_anchor: bool = True) -> Dict:
    all_items: List[Item] = []
    source_info: Dict[str, Dict] = {}
    for path, forced, name in sources:
        items, info = read_source(path, forced, name)
        all_items += items
        source_info[name] = info
        log.info("Source %s: %d images from %s", name, len(items), path)

    kept, reasons = remove_leaks(all_items)
    log.info("Kept %d of %d images (removed: %s)", len(kept), len(all_items), dict(reasons) or "none")

    added, skipped = add_persons(kept, person_fn, person_conf, require_anchor=require_anchor) if person_fn else (0, Counter())
    if out.exists():
        for sub in ("images", "labels", "review"):
            shutil.rmtree(out / sub, ignore_errors=True)
    out.mkdir(parents=True, exist_ok=True)
    write_dataset(kept, out, copy)

    dropped = Counter()
    for it in kept:
        dropped.update(it.dropped_labels)
    report = {
        "classes": list(V2_CLASSES),
        "sources": source_info,
        "input_images": len(all_items),
        "kept_images": len(kept),
        "removed_images": dict(reasons),
        "dropped_labels_by_class": dict(dropped),
        "persons": {"added": added, "model": person_model if person_fn else None, "conf": person_conf,
                    "images_by_model": getattr(person_fn, "provenance", None),
                    "require_head_or_vest_inside": require_anchor,
                    "skipped": dict(skipped)},
        "splits": stats(kept),
    }
    report["review_sheets"] = review_sheets(kept, out) if (review and added) else []
    (out / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    write_readme(out, report)
    return report


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--src", action="append", required=True,
                    help="dataset folder (with train/valid/test), or folder=train|val|test for a flat images/labels folder; repeatable")
    ap.add_argument("--name", action="append", help="short name per --src (default: folder name)")
    ap.add_argument("--out", required=True, type=Path, help="output folder (replaced)")
    ap.add_argument("--person-model", default="yolo26m.pt", help="COCO model used to add person boxes")
    ap.add_argument("--person-conf", type=float, default=0.4, help="minimum confidence for an automatic person box")
    ap.add_argument("--person-cache", type=Path, help="cache file (default: next to --out)")
    ap.add_argument("--reuse-cache", action="append", type=Path, default=[],
                    help="person cache of another model to reuse (no new detection for those images); repeatable")
    ap.add_argument("--no-person", action="store_true", help="do not add person boxes")
    ap.add_argument("--keep-all-persons", action="store_true",
                    help="keep automatic person boxes even with no head or vest label inside (close-ups of feet, hands)")
    ap.add_argument("--copy", action="store_true", help="copy images instead of hard-linking them")
    ap.add_argument("--zip", action="store_true", help="also write <out>.zip for uploading to Google Drive")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")

    sources = []
    for i, spec in enumerate(args.src):
        path, forced = parse_src(spec)
        name = (args.name[i] if args.name and i < len(args.name) else path.resolve().name).replace(" ", "_")
        sources.append((path, forced, name))
    if len({n for *_, n in sources}) != len(sources):
        raise SystemExit("Two sources have the same name: give each one --name")

    out = args.out.resolve()
    person_fn = None
    if not args.no_person:
        cache = args.person_cache or out.parent / f"person_cache_{Path(args.person_model).stem}.json"
        cache.parent.mkdir(parents=True, exist_ok=True)
        person_fn = yolo_person_fn(args.person_model, cache, reuse=args.reuse_cache)

    report = prepare(sources, out, person_fn, args.person_conf, args.person_model, args.copy,
                     require_anchor=not args.keep_all_persons)
    for split, s in report["splits"].items():
        log.info("%-5s %5d images | %s", split, s["images"],
                 ", ".join(f"{c}={n}" for c, n in s["boxes"].items()))
    if args.zip:
        archive = shutil.make_archive(str(out), "zip", root_dir=out)
        log.info("Zip for Google Drive: %s (%.0f MB)", archive, Path(archive).stat().st_size / 1e6)
    log.info("Done: %s (open review/*.jpg to spot-check the person boxes)", out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
