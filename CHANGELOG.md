# Changelog

All notable changes to SafeEye AI are listed here.

## [Unreleased] - Phase 0: secure and clean up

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
