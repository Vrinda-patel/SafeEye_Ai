# Evaluation: v1-baseline

Model `model\best.pt` on `ppe-v2` split **test** (426 images), confidence 0.25, image size 640, 123 ms/image on this computer.

## Boxes per class

| class | labelled boxes | AP50 | precision | recall |
|---|---|---|---|---|
| person | 824 | 0.00 | - | 0.00 |
| helmet | 512 | 0.85 | 0.86 | 0.85 |
| no_helmet | 371 | 0.81 | 0.80 | 0.80 |
| vest | 525 | 0.85 | 0.90 | 0.79 |
| no_vest | 327 | 0.76 | 0.68 | 0.78 |
| shoes | 506 | 0.66 | 0.72 | 0.62 |
| no_shoes | 181 | 0.80 | 0.70 | 0.81 |
| gloves | 271 | 0.54 | 0.64 | 0.50 |
| no_gloves | 520 | 0.72 | 0.73 | 0.69 |
| goggles | 8 | 0.00 | - | 0.00 |

mAP50 over classes with labels: **0.600**

## Violations per image (what the app flags)

| violation | real | caught | missed | false alarms | precision | recall | false-alarm rate |
|---|---|---|---|---|---|---|---|
| No helmet | 157 | 141 | 16 | 19 | 0.88 | 0.90 | 0.07 |
| No vest | 160 | 145 | 15 | 33 | 0.81 | 0.91 | 0.12 |
| No shoes | 75 | 67 | 8 | 20 | 0.77 | 0.89 | 0.06 |
| No gloves | 182 | 160 | 22 | 33 | 0.83 | 0.88 | 0.14 |

## Confidence sweep (violation recall / precision)

| conf | No helmet | No vest | No shoes | No gloves |
|---|---|---|---|---|
| 0.15 | 0.90 / 0.85 | 0.94 / 0.79 | 0.89 / 0.70 | 0.93 / 0.78 |
| 0.25 | 0.90 / 0.88 | 0.91 / 0.81 | 0.89 / 0.77 | 0.88 / 0.83 |
| 0.35 | 0.87 / 0.89 | 0.88 / 0.83 | 0.89 / 0.80 | 0.82 / 0.87 |
| 0.5 | 0.82 / 0.90 | 0.80 / 0.87 | 0.88 / 0.85 | 0.71 / 0.92 |

Violation scores use labelled No-X boxes as the truth, so they do not cover 'person without any helmet box' cases. Person boxes in the v2 data are machine-made.
