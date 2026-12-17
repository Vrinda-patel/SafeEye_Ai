# Collecting and labelling Indian site images

The model learns only what it sees. Today it has seen mostly stock photos and close-ups. To work on a real
Indian site it needs real Indian site images, labelled carefully. Target: **300-500 images**, of which about
**100 are a test set** that is never used for training.

## 1. Permission and privacy first

- Ask the site owner or contractor before taking photos or video. Tell workers what it is for
  (training a safety tool, not checking on individuals).
- Keep raw images private: on your PC or a private Drive folder. Do not post them anywhere.
- Label on your own PC with **Label Studio** (below), so images are not uploaded to a public service.
  Some free online labelling plans make projects public: check before you upload anything.
- Never put real site images in the GitHub repo.

## 2. What to collect

Short videos are easiest: walk around, or hold the phone where a CCTV camera would be (high, looking down).
Take **1 frame every 2-3 seconds**. Frames next to each other are near-copies and add little.

Aim for variety. Tick as many as you can:

- [ ] Different sites: building construction, road work, factory floor, warehouse
- [ ] Camera height: eye level **and** high CCTV angle looking down
- [ ] Distance: close (person fills the frame) and far (person 1/5 of the frame height)
- [ ] Light: morning, noon sun, evening, night under site lights
- [ ] Weather and air: dust, haze, rain
- [ ] Crowds: 1 person, 3-5 people, 10+ people overlapping
- [ ] PPE colours: yellow, white, red, blue, orange helmets; orange, green, yellow vests
- [ ] **Common Indian non-compliance:** cloth head wrap, gamchha, turban, cap instead of a helmet; helmet carried
      in the hand; vest open or tied around the waist; chappals, slippers, sandals or bare feet
- [ ] Women workers (saree, dupatta), people seen from behind and from the side
- [ ] Images with **no** violation (fully compliant workers) and images with **no people** (empty site):
      they teach the model what *not* to flag

## 3. Keep the test set separate

The test set must be **different from training**, or the score lies (this is exactly what went wrong
with the Roboflow export).

- Best: test images from **sites you do not use for training at all** (for example, 2 sites only for test).
- At least: a different day and a different camera position. Never frames of the same video in both.
- Decide the split **before** labelling, by putting the files in different folders.

## 4. Labelling tool: Label Studio (free, runs on your PC)

Use a separate environment so it does not disturb SafeEye:

```bat
python -m venv %USERPROFILE%\labelstudio-env
%USERPROFILE%\labelstudio-env\Scripts\pip install label-studio
%USERPROFILE%\labelstudio-env\Scripts\label-studio start
```

Create a project → Labeling Setup → **Object Detection with Bounding Boxes** → use exactly these labels:

```
person, helmet, no_helmet, vest, no_vest, shoes, no_shoes, gloves, no_gloves, goggles
```

## 5. Labelling rules (be consistent; consistency matters more than speed)

Label **every** instance in an image. A missed person or helmet teaches the model to ignore it.

| Label | Draw the box around | Notes |
|---|---|---|
| `person` | the whole visible person, head to feet | Also partly hidden people, if about a third or more is visible. Skip people smaller than about 20 pixels tall. |
| `helmet` | the hard hat, **only when worn on the head** | A helmet in the hand or on the ground: do not label. |
| `no_helmet` | the **head** of a person without a hard hat | Bare head, cap, cloth, turban, gamchha: all `no_helmet`. |
| `vest` | the part of the body covered by the hi-vis vest | Only when worn. A vest tied at the waist or hanging open is `no_vest`. |
| `no_vest` | the **torso** of a person without a hi-vis vest | |
| `shoes` | each foot with a closed shoe or boot (one box per foot) | |
| `no_shoes` | each foot with chappals, slippers, sandals or bare feet | |
| `gloves` | each hand with a glove | Label hands only when clearly visible. |
| `no_gloves` | each bare hand | |
| `goggles` | safety glasses or goggles worn on the face | |

If you cannot tell (too small, too blurry): leave that item out, but still box the person.

Speed: about 1-2 minutes per image. 400 images is about 10 hours: split it over several days.

## 6. Export and folder layout

In Label Studio: Export → **YOLO**. Unzip each export so you get:

```
SafeEyeAi/india/
├── train/
│   ├── images/        (.jpg)
│   ├── labels/        (.txt, same names as the images)
│   └── classes.txt
└── test/
    ├── images/
    ├── labels/
    └── classes.txt
```

Then follow step 5 in [README.md](README.md) to add `train` to the training data and score the model on `test`.
`prepare_dataset.py` checks the class names: anything it does not know is reported as dropped in `report.json`.
