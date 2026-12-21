# SafeEye PPE model card

What the model can and cannot do. Update this file whenever `model/` gets a new model.

## Intended use

- Helping a site supervisor notice missing PPE (helmet, vest, safety shoes; gloves and goggles in some zones).
- Every alert is a *suggestion* that a person reviews. Not for automatic fines or discipline of individuals.
- Faces are pixelated in saved pictures; the model itself does not identify people.

## v1: `model/best.pt` (current)

| | |
|---|---|
| Architecture | YOLOv8n (3 M parameters), 640 px input |
| Training | Fine-tuned from COCO-pretrained `yolov8n.pt`, 30 epochs, batch 16, on a Google Colab GPU (Ultralytics 8.3.229) |
| Data | [APD-Juru Selamat v1](https://universe.roboflow.com/industrial-area-data/apd-juru-selamat-lxn2f-uzhe5) (Roboflow Universe, CC BY 4.0), 9,154 images |
| Classes | 20 names with duplicates: `BOOTS, Boots, GLASS, GLOVE, Glass, Glove, Gloves, Googles, HELMET, Helmet, MASK, No-Gloves, No-Helmet, No-Shoes, No-Vest, PERSON, Person, Shoes, VEST, Vest` |

### Test scores

Measured with `training/evaluate.py` on the **cleaned** test split of `ppe-v2` (426 images; copies of test photos
removed from training data; never trained on). Confidence 0.25.
Full report: [training/reports/eval_v1-baseline_test.md](../training/reports/eval_v1-baseline_test.md).

| class | boxes | AP50 | precision | recall |
|---|---|---|---|---|
| helmet | 512 | 0.85 | 0.86 | 0.85 |
| no_helmet | 371 | 0.81 | 0.80 | 0.80 |
| vest | 525 | 0.85 | 0.90 | 0.79 |
| no_vest | 327 | 0.76 | 0.68 | 0.78 |
| shoes | 506 | 0.66 | 0.72 | 0.62 |
| no_shoes | 181 | 0.80 | 0.70 | 0.81 |
| gloves | 271 | 0.54 | 0.64 | 0.50 |
| no_gloves | 520 | 0.72 | 0.73 | 0.69 |
| goggles | 8 | 0.00 | - | 0.00 |

mAP50 over the 10 classes: 0.600 (0.667 without person).
| person | 824 (machine-made) | 0.00 | - | 0.00 |

What the app flags, per image (a violation counts as real when a `No-X` box is labelled):

| violation | recall | precision | false-alarm rate on clean images |
|---|---|---|---|
| No helmet | 0.90 | 0.88 | 0.07 |
| No vest | 0.91 | 0.81 | 0.12 |
| No shoes | 0.89 | 0.77 | 0.06 |
| No gloves | 0.88 | 0.83 | 0.14 |

Speed: 123 ms per image on an Intel Core i5-1035G1 laptop CPU (640 px), so at most about 8 frames per second.

### Known weaknesses

- **Cannot find people** (person AP50 0.00). Only 3 `Person` boxes in the training data, so it cannot tell *which*
  person is missing PPE, and "missing helmet" (no helmet box at all) is never raised. Most alerts come from `No-X` boxes.
- **Goggles** are almost untrained (about 120 boxes); **gloves** are weak (AP50 0.54).
- **"Shoes" means any closed footwear**, including sports shoes and product photos, not only safety shoes.
- **Not Indian sites.** Mostly stock photos, close-ups of hands and feet, and copies already augmented by an earlier
  dataset (4-picture mosaics, rotations, mirror images), also in the test split. Real CCTV views (high angle,
  far away, dust, night, crowds) are rare, so real-site accuracy is **unknown and probably lower** than above.
- The test split had leaked copies of training photos. The scores above are after removing them.

## v2 (in progress)

| | |
|---|---|
| Classes | `person, helmet, no_helmet, vest, no_vest, shoes, no_shoes, gloves, no_gloves, goggles` |
| Data | `ppe-v2`, built by `training/prepare_dataset.py` from the same Roboflow export: 8,457 images (train 7,112 / val 919 / test 426) after removing 697 leaked or duplicate copies |
| Person boxes | 7,246, machine-made by COCO-pretrained YOLO26m (2,948 images) and YOLO26s (5,509 images), confidence 0.4 or more. Kept only when a head or vest label is inside: 4,100 boxes around close-ups of feet, legs and hands were dropped. Spot-checked on review sheets; weak point: in rotated crowd photos one box sometimes covers several people. |
| Planned models | YOLO26s (recall) and YOLO26n (CPU speed), trained on Google Colab |
| Phase 2 target | helmet and vest recall 85% or more on an **Indian site test set**; under 5 false alerts per camera per day |

Scores: to be added after training (`training/evaluate.py`, same test split as v1, plus the Indian test set).

## Licences

- Training data: APD-Juru Selamat (Roboflow Universe user "industrial-area-data"), **CC BY 4.0**: credit the
  dataset with a link wherever the model or data is shared.
- Model code and pretrained weights: Ultralytics YOLO, **AGPL-3.0**. Fine for learning and open-source use.
  Before selling SafeEye or running it as a paid service, either publish your source code under AGPL-3.0 or buy an
  Ultralytics Enterprise licence. Alternatively, switch to a model under a permissive licence, after checking its licence.
- Face detector for privacy: YuNet (OpenCV Zoo), MIT.
