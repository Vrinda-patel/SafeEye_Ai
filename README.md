# SafeEye AI

AI-powered PPE (personal protective equipment) monitoring for work sites.
SafeEye watches cameras, detects workers without a helmet, vest or safety shoes,
records one event per violation with a privacy-blurred snapshot, and sends alerts.

## How it works

```
 cameras (webcam / phone / CCTV / video file)
        │
        ▼
 ┌─────────────── worker (one per camera, runs 24x7, no UI) ───────────────┐
 │ detect (YOLO) → track people (ByteTrack) → PPE rules → zones →          │
 │ "must last 3 s" → event → snapshot (faces pixelated) → DB → alert        │
 └──────────────────────────────────────────────────────────────────────────┘
        │ SQLite database + data/ folder
        ├──────────────► API (FastAPI)       http://localhost:8000/docs
        └──────────────► Dashboard (Streamlit) http://localhost:8501
```

A **supervisor** starts all of these and restarts any part that crashes.
Monitoring keeps running when the browser is closed.

## Quick Start (Windows)

1. **Create a virtual environment and install** (once):
   ```bash
   python -m venv .venv
   .venv\Scripts\activate
   pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu   # no NVIDIA GPU
   pip install -r requirements-dev.txt
   ```
2. **Configure cameras:** copy `config/cameras.example.yaml` to `config/cameras.yaml` and edit it.
   The example has a laptop webcam (on), a looping test video, and a phone/CCTV camera with zones.
3. **Start:** double-click **`start_safeeye.bat`**, or run `python -m safeeye run --ui`.
   Open the dashboard at http://localhost:8501. Close the window (or Ctrl+C) to stop.

Linux/macOS: use `source .venv/bin/activate` and `python -m safeeye run --ui`.

## Commands

| Command | What it does |
|---|---|
| `python -m safeeye run --ui` | Start camera workers + API + dashboard (recommended) |
| `python -m safeeye run --max-seconds 86400` | Run for 24 hours then stop (soak test) |
| `python -m safeeye worker --camera webcam` | Run one camera worker only |
| `python -m safeeye api` | Run the API only |
| `python -m safeeye check` | Show settings, model and cameras |
| `python -m safeeye cleanup` | Delete snapshots older than the retention period |
| `python -m pytest -q` | Run the tests |

## Configuration

- **Settings:** `.env` (copy `.env.example`). Every setting can be written as `SAFEEYE_<NAME>`.
- **Cameras and zones:** `config/cameras.yaml` (git-ignored, because camera URLs can contain passwords).
- **PPE rules:**
  - `required_ppe`: a detected person *without* the item is a violation (default `helmet, vest`).
  - `checked_ppe`: the model seeing `No-<item>` is a violation (default `helmet, vest, shoes`).
  - **Zones** (polygons in 0..1 coordinates) can require more PPE (e.g. gloves + goggles in a welding bay)
    or be ignored completely (e.g. the site office).
- **Events:** a violation must last `SAFEEYE_MIN_VIOLATION_SECONDS` (3 s) to become an event; the same tracked
  person is not reported again for `SAFEEYE_EVENT_MEMORY_SECONDS` (10 min); alerts are limited to one per camera and
  type every `SAFEEYE_ALERT_COOLDOWN_SECONDS` (2 min).

### Using a phone as a camera
Install an IP camera app on an Android phone (for example "IP Webcam"), connect the phone and PC to the same Wi-Fi,
start the server in the app and put its video URL (e.g. `http://192.168.1.50:8080/video`) as the camera `source`.
Real CCTV cameras work the same way with an `rtsp://` URL.

## Privacy and security

- Faces are pixelated in every saved snapshot and live preview (YuNet face detector; it can miss turned-away faces).
- Snapshots are deleted automatically after 30 days (`SAFEEYE_SNAPSHOT_RETENTION_DAYS`).
- The dashboard and API listen on **this PC only** (`127.0.0.1`). There is no login yet (planned for Phase 3),
  so do not expose them to a network.
- Never commit `.env` or `config/cameras.yaml`.

## Project structure

```
SafeEye_Ai/
├── app.py                    # Dashboard (Streamlit): reads data, never opens cameras
├── safeeye/
│   ├── worker.py             # Camera worker: capture → pipeline, reconnects, heartbeat
│   ├── supervisor.py         # Starts/restarts workers, API, dashboard; hourly cleanup
│   ├── pipeline.py           # detect → rules → zones → events → snapshot/DB/alert
│   ├── detector.py           # YOLO + ByteTrack wrapper
│   ├── rules.py              # PPE rule engine (pure Python)
│   ├── policy.py             # Zones and per-zone PPE policy
│   ├── events.py             # "Must last N seconds", one event per tracked person
│   ├── sources.py            # Webcam / RTSP / HTTP / video file readers
│   ├── db.py                 # SQLAlchemy models + Store (SQLite now, Postgres later)
│   ├── api.py                # FastAPI endpoints
│   ├── notify.py             # Email alerts (background, rate-limited)
│   ├── drawing.py            # Boxes, face pixelation, safe image writes
│   ├── cameras.py            # cameras.yaml loading and validation
│   ├── config.py             # Settings (.env)
│   └── maintenance.py        # Snapshot retention
├── config/cameras.example.yaml
├── model/best.pt             # PPE model (YOLOv8n)
├── model/face_detection_yunet_2023mar.onnx   # Face detector for privacy (OpenCV Zoo, MIT licence)
├── training/                 # Model v2: dataset builder, evaluator, Colab notebook, labelling guide
├── model/MODEL_CARD.md       # What the model can and cannot do, with test scores
├── tests/                    # pytest suite (runs on GitHub Actions)
├── start_safeeye.bat         # One-click start on Windows
└── data/                     # Created at runtime: database, snapshots, logs, live previews (git-ignored)
```

## Known limitations

- The current model (v1) was trained on a dataset with almost no `Person` labels, so it cannot yet link PPE to a
  specific person; most events come from `No-Helmet` / `No-Vest` / `No-Shoes` detections. Phase 2 (in progress,
  see [training/README.md](training/README.md) and [model/MODEL_CARD.md](model/MODEL_CARD.md)) retrains it with
  person labels and Indian site images.
- CPU only: about 5–8 frames per second for one camera on a normal PC.
- Credits: PPE dataset "APD-Juru Selamat" (Roboflow Universe, CC BY 4.0); YuNet face detector (OpenCV Zoo, MIT).
