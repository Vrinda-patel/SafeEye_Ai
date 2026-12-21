# SafeEye AI

AI-powered PPE (personal protective equipment) monitoring for work sites.
SafeEye watches cameras, detects workers without a helmet, vest or safety shoes,
records one event per violation with a snapshot, and acts like a
virtual safety officer for small sites:

- sends the snapshot to supervisors on **Telegram** (or email);
- says **"ध्यान दें। कृपया हेलमेट पहनिए।"** on the site speaker, in Hindi;
- has a **quiet mode** that records everything without disturbing anyone, for the first weeks of a pilot;
- sends a **daily report** every morning: violations by zone, shift and hour, the top hotspots and the
  false-alarm share.

## How it works

```
 cameras (webcam / phone / CCTV / video file)
        │
        ▼
 ┌─────────────── worker (one per camera, runs 24x7, no UI) ───────────────┐
 │ detect (YOLO) → track people (ByteTrack) → PPE rules → zones →          │
 │ "must last 3 s" → event → snapshot (faces pixelated) → DB                │
 │   → unless quiet / off-shift: Telegram + email alert, Hindi voice        │
 └──────────────────────────────────────────────────────────────────────────┘
        │ SQLite database + data/ folder
        ├──────────────► API (FastAPI)       http://localhost:8000/docs
        └──────────────► Dashboard (Streamlit) http://localhost:8501
```

A **supervisor** starts all of these, restarts any part that crashes, deletes old
snapshots every hour and sends the daily report. Monitoring keeps running when the
browser is closed.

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
3. **Alerts (optional):** copy `.env.example` to `.env`, then set up
   [Telegram alerts](#telegram-alerts) and/or [Hindi voice alerts](#hindi-voice-alerts).
   Without them SafeEye still records events and shows them on the dashboard.
4. **Start:** double-click **`start_safeeye.bat`**, or run `python -m safeeye run --ui`.
   Open the dashboard at http://localhost:8501. Close the window (or Ctrl+C) to stop.
5. **Check:** `python -m safeeye check` shows the model, cameras, alert channels, voice, shifts and report.

Linux/macOS: use `source .venv/bin/activate` and `python -m safeeye run --ui`.

## Commands

| Command | What it does |
|---|---|
| `python -m safeeye run --ui` | Start camera workers + API + dashboard (recommended) |
| `python -m safeeye run --max-seconds 86400` | Run for 24 hours then stop (soak test) |
| `python -m safeeye worker --camera webcam` | Run one camera worker only |
| `python -m safeeye api` | Run the API only |
| `python -m safeeye check` | Show settings, model, cameras, alert channels, shifts and report |
| `python -m safeeye cleanup` | Delete snapshots older than the retention period |
| `python -m safeeye telegram-chats` | List the chats that messaged your Telegram bot (to find chat ids) |
| `python -m safeeye test-alert` | Send one test message through every configured channel |
| `python tools/make_voice_clips.py` | Make the Hindi voice clips (once, needs internet) |
| `python -m safeeye test-voice --item helmet` | Play one voice clip on this PC's speaker |
| `python -m safeeye report [--day 2026-12-21] [--send]` | Print the daily report (and send it) |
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

## Alerts and the daily report

### Telegram alerts
Free, and supervisors already have Telegram on their phones. Each alert is the snapshot with a
short caption (camera, zone, violation, time).

1. In Telegram, message **@BotFather**, send `/newbot`, choose a name and copy the **token** it gives you.
2. Send any message to your new bot, or add the bot to your supervisors' group.
3. Put the token in `.env` as `SAFEEYE_TELEGRAM_TOKEN=...`, then run `python -m safeeye telegram-chats`
   and copy the chat id(s) into `SAFEEYE_TELEGRAM_CHAT_IDS=` (comma-separated for several chats).
4. Run `python -m safeeye test-alert`: a test message should arrive on the phone.

The token stays in `.env` only and is hidden (`***`) in every log line and stored error. A failed send is stored
as `failed` on the event (see the event's alerts in the API).

### Hindi voice alerts
SafeEye can speak on the PC's speaker (Windows), so the worker hears the warning right away. It plays offline in
the background and never slows down detection.

1. Make the clips once: `pip install -r requirements-dev.txt` (gTTS) and
   `python tools/make_voice_clips.py`. This needs internet and `ffmpeg` once; the clips are saved in
   `assets/voice/hi/` (git-ignored). To use your own recording for an item:
   `python tools/make_voice_clips.py --use-recording helmet my_voice.m4a`.
2. Listen: `python -m safeeye test-voice --item helmet`.
3. Turn it on for a camera or zone in `config/cameras.yaml`:
   ```yaml
   cameras:
     - id: gate
       voice: {enabled: true, language: hi}
       zones:
         - name: Welding bay
           voice: {enabled: false}      # too loud there: phone alerts only
   ```
   or for every camera with `SAFEEYE_VOICE_ENABLED=true` in `.env`.

The same camera, zone and item is not repeated within 30 s (`SAFEEYE_VOICE_COOLDOWN_SECONDS`), and at most
two clips wait in the queue, so old warnings are dropped instead of piling up.

### Quiet mode and shifts
Set these under `site:` in `config/cameras.yaml`:

```yaml
site:
  name: Demo site
  alert_mode: live              # live = alerts on; quiet = record only, alert nobody
  alerts_only_in_shifts: false  # true = no alerts outside the shifts below
  shifts:
    - {name: Day,   start: "08:00", end: "20:00"}
    - {name: Night, start: "20:00", end: "08:00"}   # may cross midnight
```

- **Quiet mode** still stores every event and shows it on the dashboard and in the daily report; only the
  phone and voice alerts are off. A camera can override the site with its own `alert_mode`.
- **Shifts** use this PC's local time and must not overlap (the file is rejected if they do). With
  `alerts_only_in_shifts: true`, an event between shifts is stored without an alert and counts as
  "Off-shift" in the report.
- The worker log says why an event got no alert, e.g. `(no alert: quiet mode)`.

### Daily report
Every morning the supervisor sends a short report of the last **site day** through Telegram and/or email.
A site day starts with the first shift (08:00 to 08:00 with the shifts above), so a night shift is never split;
without shifts it runs from midnight to midnight.

```yaml
site:
  report:
    enabled: true
    time: "08:15"                 # local time it is sent
    channels: [telegram, email]   # only channels set up in .env are used
```

The report has the violations (confirmed, false alarm, not reviewed), counts by shift, zone and type, the
top 3 hotspots (zone + violation + hour), the **false-alarm share** (false alarms / reviewed events) and the
**phone alerts sent per shift**. It is sent once per day: `data/report_state.json` remembers the last day sent,
so a restart never sends it twice, and if the PC was off only the latest missed day is sent. If every channel
fails it tries again after 15 minutes.

You can also see any day on the dashboard's **📊 Reports** page, with `python -m safeeye report --day YYYY-MM-DD`,
or from the API at `GET /api/reports/daily?day=YYYY-MM-DD`.

### Turning a camera off and on
On the dashboard's **Live cameras** page each camera has an **On** switch. Turning it off makes the worker
release the camera within about a second (a laptop webcam's light goes off) and stop recording events; turning it
on starts it again. SafeEye remembers the choice after a restart (`data/control/<camera>.paused`). The same
switch is in the API: `POST /api/cameras/<id>/power` with `{"on": false}`.

### Deleting events
On the **Events** page each event has a **Delete** button, and **Delete these N** removes every event shown
with the current filters; both ask first. The event's alert records and snapshot picture are deleted too
(API: `DELETE /api/events/<id>`). To teach the model, prefer **False alarm** over deleting: those events are
kept as training data.

### Using a phone as a camera
Install an IP camera app on an Android phone (for example "IP Webcam"), connect the phone and PC to the same Wi-Fi,
start the server in the app and put its video URL (e.g. `http://192.168.1.50:8080/video`) as the camera `source`.
Real CCTV cameras work the same way with an `rtsp://` URL.

## Privacy and security

- Face blurring is **off** by default. Set `SAFEEYE_BLUR_FACES=true` to pixelate faces in every saved snapshot,
  live preview and alert (YuNet face detector; it can miss turned-away faces). Turn it on before using SafeEye
  on a real site where workers have not agreed to be photographed.
- Snapshots are deleted automatically after 30 days (`SAFEEYE_SNAPSHOT_RETENTION_DAYS`).
- The dashboard and API listen on **this PC only** (`127.0.0.1`). There is no login yet (planned for later),
  so do not expose them to a network.
- Never commit `.env` or `config/cameras.yaml`.
- Telegram alerts send the snapshot through Telegram's servers. Use quiet mode, or leave the token empty, if
  pictures must not leave the PC.

## Project structure

```
SafeEye_Ai/
├── app.py                    # Dashboard (Streamlit): reads data, never opens cameras; camera on/off switch
├── safeeye/
│   ├── worker.py             # Camera worker: capture → pipeline, reconnects, heartbeat
│   ├── supervisor.py         # Starts/restarts workers, API, dashboard; hourly cleanup; daily report
│   ├── pipeline.py           # detect → rules → zones → events → snapshot/DB → alert + voice (unless muted)
│   ├── detector.py           # YOLO + ByteTrack wrapper
│   ├── rules.py              # PPE rule engine (pure Python)
│   ├── policy.py             # Zones and per-zone PPE policy
│   ├── events.py             # "Must last N seconds", one event per tracked person
│   ├── sources.py            # Webcam / RTSP / HTTP / video file readers
│   ├── db.py                 # SQLAlchemy models + Store (SQLite now, Postgres later)
│   ├── api.py                # FastAPI endpoints
│   ├── notify.py             # Email + Telegram alerts (background, rate-limited)
│   ├── voice.py              # Spoken alerts on the PC speaker (cooldown, small queue)
│   ├── control.py            # Camera on/off switch (a flag file the worker checks)
│   ├── shifts.py             # Shifts and site days (local time, crossing midnight)
│   ├── report.py             # Daily report: build, format, schedule
│   ├── drawing.py            # Boxes, face pixelation, safe image writes
│   ├── cameras.py            # cameras.yaml loading and validation
│   ├── config.py             # Settings (.env)
│   └── maintenance.py        # Snapshot retention
├── config/cameras.example.yaml
├── .streamlit/config.toml    # Dashboard theme
├── tools/make_voice_clips.py # Makes the Hindi voice clips (gTTS + ffmpeg) or converts your recording
├── assets/voice/             # Generated voice clips (git-ignored)
├── docs/PHASE3_SPEC.md       # Spec for the alerts, voice, quiet mode and daily report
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
  specific person; most events come from `No-Helmet` / `No-Vest` / `No-Shoes` detections. A retrained model (v2)
  with person labels and Indian site images is planned; the dataset tools are ready (see
  [training/README.md](training/README.md) and [model/MODEL_CARD.md](model/MODEL_CARD.md)).
- Voice alerts warn everyone near the speaker; they cannot name a specific worker.
- Voice playback works on Windows only. Telegram and email need internet; events are still stored without it.
- Times in the report and on the dashboard are this PC's local time, so keep the PC clock right.
- CPU only: about 5–8 frames per second for one camera on a normal PC.
- Credits: PPE dataset "APD-Juru Selamat" (Roboflow Universe, CC BY 4.0); YuNet face detector (OpenCV Zoo, MIT).
