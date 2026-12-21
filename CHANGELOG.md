# Changelog

All notable changes to SafeEye AI are listed here.

## [Unreleased] - Phase 3: Virtual Safety Officer (spec: `docs/PHASE3_SPEC.md`)

### Added
- Telegram alerts: the face-blurred snapshot plus a caption goes to every chat in `SAFEEYE_TELEGRAM_CHAT_IDS`.
  A failed send is stored as `failed`, like email, and the bot token is hidden in every logged or stored error.
- `python -m safeeye telegram-chats` (find chat ids) and `python -m safeeye test-alert` (check every channel).
- Spoken alerts in Hindi on the PC speaker ("ध्यान दें। कृपया हेलमेट पहनिए।"), offline, in a background thread.
  Turn on per camera or zone with `voice: {enabled: true, language: hi}`, or for all with `SAFEEYE_VOICE_ENABLED`.
  Own cooldown per camera + zone + item (default 30 s), and at most 2 clips queued so old warnings are dropped.
- `tools/make_voice_clips.py`: makes the clips once with gTTS (or converts your own recording with ffmpeg).
  Clips are git-ignored. `python -m safeeye test-voice` plays one.
- Quiet mode: `alert_mode: quiet` in `cameras.yaml` (site level, a camera can override it) stores and shows
  every event but sends no phone or voice alert, for the first weeks of a pilot.
- Work shifts in `cameras.yaml` (`site.shifts`, local time, may cross midnight; overlaps are rejected when the
  file loads). With `alerts_only_in_shifts: true`, an event outside every shift is stored without an alert.
- `python -m safeeye check` and the worker log show the alert mode and the shifts.
- Daily report of the last site day (a site day starts with the first shift, so a night shift is not split):
  violations by zone, shift, type and hour, the top 3 hotspots, the false-alarm share and phone alerts sent
  per shift. The supervisor sends it once a day at `site.report.time` (default 08:15) via Telegram/email;
  `data/report_state.json` stops double sends after a restart, and a missed day is sent once. No database change.
- `python -m safeeye report [--day YYYY-MM-DD] [--send]`, `GET /api/reports/daily?day=YYYY-MM-DD`, and a
  "📊 Reports" dashboard page with a day picker.

- Camera on/off switch on the Live page (and `POST /api/cameras/<id>/power`): the worker releases a turned-off
  camera within about a second and remembers the choice after a restart. `/health` does not count a camera that
  was turned off on purpose as a fault.
- Delete events from the Events page (one, or all shown with the current filters, each after a confirm) and
  with `DELETE /api/events/<id>`. The alert records and the snapshot picture go too.

### Changed
- Dashboard redesign: sidebar navigation with sections and icons, card-style KPIs, status badges, event cards with
  one-click review, thin bar charts with tooltips, empty states, an aligned settings view and a theme
  (`.streamlit/config.toml`, now committed; only `secrets.toml` is ignored). Navy gradient sidebar and page
  headers, an orange-to-amber accent on the KPI cards and gradient chart bars.
- Face blurring is now **off** by default (`SAFEEYE_BLUR_FACES=true` turns it on).
- README: setup guides for Telegram alerts, Hindi voice alerts, quiet mode and shifts, and the daily report;
  new commands; privacy note on Telegram; updated limitations.
- `httpx` is now a runtime dependency (Telegram).
- CI now runs `ruff` (settings in `ruff.toml`) before the tests.
- Dashboard: the "False alarms" metric shows the share of reviewed events, as its help text says (was a count).
- Model card: v1 was trained on a Google Colab GPU, not a laptop CPU (as recorded in the checkpoint).

### Removed
- `run_streamlit.bat` (old dashboard-only launcher; use `start_safeeye.bat`) and `fix_torch_warning.py`
  (had no effect on a separate Streamlit process; `app.py` already applies the fix).

## [Unreleased] - Phase 2: model v2 (in progress)

### Added
- `training/prepare_dataset.py`: builds the v2 dataset from one or more YOLO exports. Maps 20 messy classes
  to 10 clean ones, keeps each photo in one split only (697 leaked or duplicate copies removed from the Roboflow
  export), adds `person` boxes with a COCO-pretrained YOLO26 model (cached, resumable, can reuse another
  model's results) and keeps them only when a head or vest label is inside (7,246 kept; 4,100 boxes around
  close-ups of feet and hands dropped), writes review sheets, a manifest, a licence README and a zip for Drive.
- `training/evaluate.py`: scores any model the same way (v1 and v2 class names), per class (COCO-style AP50,
  precision, recall) and per violation type as the app sees it (recall, false-alarm rate), with a confidence
  sweep and CPU speed.
- `training/train_colab.ipynb`: free-GPU training on Colab that saves to Drive and resumes after disconnects.
- `training/labeling_guide.md`: how to collect and label Indian site images, with privacy and test-set rules.
- `model/MODEL_CARD.md` with the v1 baseline on the cleaned test split.
- `python -m safeeye check` and the worker log show what the loaded model can detect.

### Changed
- "Missing PPE" (person seen, item not seen) is only judged when the person is big enough
  (`SAFEEYE_MISSING_MIN_PERSON_HEIGHT`, default 15% of the frame height) and the head (helmet, goggles)
  or feet (shoes) are not cut off by the frame edge. Needed once the model detects people.

## [0.2.0] - Phase 1: core engine foundation

### Changed (architecture)
- Split into **worker** (one per camera, runs 24x7 with no UI), **API** (FastAPI) and **dashboard** (Streamlit).
  The dashboard no longer opens cameras; monitoring continues when the browser is closed.
- **Supervisor** (`python -m safeeye run`) starts everything and restarts crashed parts with back-off.
- Logic moved from `utils.py` into the `safeeye/` package (`utils.py` removed).

### Added
- **Event pipeline:** ByteTrack tracking + a violation must last 3 s + one event per tracked person
  (not one per frame) + alert cooldown per camera and type.
- **Camera sources:** webcam, RTSP/HTTP stream (e.g. phone IP-camera app), video file (with loop for soak tests).
  Live sources use a background reader (always newest frame). Automatic reconnect 2 s → 60 s.
- **Zones** with their own PPE rules or ignored areas; `config/cameras.yaml` with validation.
- **Database** (SQLAlchemy, SQLite WAL): sites, cameras (status/heartbeat), zones, events (review status), alerts.
- **Event review:** mark events Real / False alarm in the dashboard or API (training data for Phase 2).
- **API:** `/health`, cameras, live preview, events (filter, review, snapshot), stats.
- **Privacy:** faces pixelated (YuNet) in snapshots and live previews; snapshots deleted after 30 days;
  services bound to localhost by default; camera passwords hidden in DB/UI.
- Settings via `.env` with `SAFEEYE_*` names (old names still work); `SAFEEYE_EMAIL_ENABLED` switch.
- Rotating log files per process in `data/logs/`.
- Tests: 36 (rules, events, zones, pipeline, alerts, API, worker on a real video file, config);
  GitHub Actions runs them on every push.
- `start_safeeye.bat` one-click start.

### Fixed
- Gloves are no longer flagged everywhere by default (task-specific: enable per camera or zone).
- A stronger "Helmet" detection on the same person now beats a weaker "No-Helmet" one.

## [0.1.1] - Phase 0: secure and clean up

### Fixed
- **Violation rules hid real violations.** Labels were matched by substring, so the model's
  `No-Helmet`, `No-Vest` and `No-Shoes` classes counted as the item being worn. Labels are now
  mapped exactly (`CLASS_MAP` in `utils.py`), and `No-…` detections are reported as violations.
- The old rules only checked detected people, but the training data has almost no `Person`
  labels (3 in 9,154 images), so the app reported no violations at all. `No-…` detections are
  now reported even when no person box is found.
- "No Mask" no longer fires for every person (the model has no `No-Mask` class).
- Duplicate classes from the dataset (e.g. `PERSON` / `Person`) are counted once.
- Hard-coded `D:\Desktop\coding\Flask_app` paths removed; defaults are relative to the app folder,
  with a fallback to the bundled `model/best.pt`.
- `run_streamlit.bat` now uses the project `.venv`.

### Added
- `REQUIRED_PPE` setting (default `helmet,vest`): items whose absence is a violation.
- Rule-engine tests in `tests/test_rules.py`.
- `.env.example`, `requirements-dev.txt`, this changelog.

### Security
- `.env` (with SMTP credentials) is no longer tracked and was removed from git history.
  Any credentials that were in it must be treated as leaked and changed.
