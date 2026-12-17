# Changelog

All notable changes to SafeEye AI are listed here.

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
