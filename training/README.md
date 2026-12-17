# Model v2: how to build, train and check it

Goal of Phase 2: a model you can trust on Indian sites.
Target: helmet and vest recall of **85% or more** on an Indian test set, and **fewer than 5 false alerts per camera per day**.

```
 your PC (CPU)                          Google Colab (free GPU)                 your PC
 ─────────────                          ───────────────────────                 ───────
 1. prepare_dataset.py  ──zip──►  2. train_colab.ipynb  ──best.pt──►  3. evaluate.py  ──►  4. use it
    clean classes, remove leaks          trains YOLO26, saves                  same test, same scoring
    add person boxes, review sheets      to Google Drive                       as v1, plus CPU speed
```

Folders (datasets and weights stay **outside** the repo; they are large):

```
SafeEyeAi/
├── data/                  # original Roboflow export (20 messy classes)
├── datasets/ppe-v2/       # made by step 1 (+ ppe-v2.zip for Drive)
├── weights/               # COCO models used to add person boxes (downloaded automatically)
└── SafeEye_Ai/            # this repo
```

## 1. Build the dataset (on your PC)

```bat
cd SafeEye_Ai
.venv\Scripts\python training\prepare_dataset.py --src ..\data --name roboflow-apd --out ..\datasets\ppe-v2 --person-model ..\weights\yolo26m.pt --zip
```

What it does, and why:

| Step | Why |
|---|---|
| Maps the 20 original classes (`Helmet`, `HELMET`, `BOOTS`, `Googles`…) to 10 clean ones: `person, helmet, no_helmet, vest, no_vest, shoes, no_shoes, gloves, no_gloves, goggles` | Duplicate classes split the training signal and confuse the rules. `MASK` (1 label) is dropped. |
| Keeps every photo in one split only | The export had flipped/rotated/mosaic copies of the same photo in train **and** test, so test scores looked better than reality. 697 copies removed (see `report.json`). |
| Adds `person` boxes with a COCO-pretrained YOLO detector, kept only when a head or vest label is inside | The original data had 3 person boxes in 9,154 images, so the model could not tell *who* is missing PPE. The head/vest rule drops boxes around close-ups of feet and hands; otherwise SafeEye would flag a "missing helmet" on a foot. Result: 7,246 person boxes. |
| Writes `review/*.jpg` | Automatic boxes need a human check. |

Person detection is slow on a laptop CPU: about 2 hours with `yolo26m.pt`, about 40 minutes with
`yolo26s.pt` (finds almost the same people). Results are cached in `datasets/person_cache_<model>.json`, so later
runs take about 3 minutes. The current `ppe-v2` was made with both (yolo26m first, then yolo26s for the rest);
to rebuild it exactly, reuse both caches:

```bat
.venv\Scripts\python training\prepare_dataset.py --src ..\data --name roboflow-apd --out ..\datasets\ppe-v2 --person-model ..\weights\yolo26s.pt --reuse-cache ..\datasets\person_cache_yolo26m.json --zip
```

**Spot-check (10 minutes):** open `datasets/ppe-v2/review/`. Green boxes are the automatic people. Look for:
people with no green box, green boxes on things that are not people, and boxes that cut a person in half.
If many low-confidence boxes are wrong, run again with a higher `--person-conf` (default 0.4; cached, so fast).

## 2. Train on Google Colab

1. Upload `datasets/ppe-v2.zip` to Google Drive in a folder named `safeeye`.
2. Open `training/train_colab.ipynb` in Colab (File → Upload notebook).
3. Runtime → Change runtime type → **T4 GPU**, then Runtime → **Run all**.

Training takes a few hours. It saves to Drive after every epoch: if Colab disconnects, open it again and
Run all; it continues. At the end it copies the model to `My Drive/safeeye/models/v2-yolo26s.pt`.

Which model size? The PC that runs SafeEye has no GPU, so speed matters:

| Model | Accuracy | Speed on a laptop CPU |
|---|---|---|
| `yolo26n.pt` | lower | fastest (like v1) |
| `yolo26s.pt` (default) | better recall | about 2-3x slower than n |

Train `yolo26s` first. If it is too slow on your PC (step 3 prints ms per image), train `yolo26n` too
(change `MODEL` and `RUN_NAME` in the notebook) and compare both.

## 3. Compare with the old model (on your PC)

Put the downloaded model in `model/`, then:

```bat
.venv\Scripts\python training\evaluate.py --model model\best.pt --data ..\datasets\ppe-v2 --name v1
.venv\Scripts\python training\evaluate.py --model model\v2-yolo26s.pt --data ..\datasets\ppe-v2 --name v2-yolo26s
```

Each run writes `training/reports/eval_<name>_test.md`. Both models are scored the same way on the same images:

- **Boxes per class:** AP50, precision and recall.
- **Violations per image:** does SafeEye flag "No helmet" on images that really have one (recall), and how often
  on images that do not (false-alarm rate). This is what users feel.
- **Confidence sweep:** helps choose `SAFEEYE_CONF`.
- **ms per image** on this computer. 200 ms means at most about 5 frames per second for one camera.

## 4. Use the new model

If v2 is better, add this to `.env` and restart SafeEye:

```
SAFEEYE_MODEL_PATH=model/v2-yolo26s.pt
```

`python -m safeeye check` shows what the model can detect. With a person class, SafeEye can also flag
**missing** PPE (a person with no helmet box at all), not only explicit `No-Helmet` detections. To avoid false
alerts, that check skips people smaller than 15% of the frame height (`SAFEEYE_MISSING_MIN_PERSON_HEIGHT`) and
people whose head (or feet, for shoes) is cut off by the frame edge.

Then update `model/MODEL_CARD.md` with the new scores.

## 5. Indian site images (the part that makes the model trustworthy)

The current data is mostly stock photos, close-ups and augmented copies. A model can score well on it and still
fail on a real Indian site. Collect and label 300-500 site images: see [labeling_guide.md](labeling_guide.md).
Keep a separate Indian **test** set that is never used for training, and add the rest to training:

```bat
REM training data: the Roboflow export + your Indian training images
.venv\Scripts\python training\prepare_dataset.py --src ..\data --name roboflow-apd --src ..\india\train=train --name india --out ..\datasets\ppe-v2 --person-model ..\weights\yolo26m.pt --zip

REM the Indian test set on its own (never mixed into training)
.venv\Scripts\python training\prepare_dataset.py --src ..\india\test=test --name india-test --out ..\datasets\india-test --no-person
.venv\Scripts\python training\evaluate.py --model model\v2-yolo26s.pt --data ..\datasets\india-test --name v2-india
```

The Phase 2 target (85% helmet/vest recall) is measured on **india-test**, not on the Roboflow test split.
