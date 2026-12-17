# SafetyEye - Streamlit Application

Simple, user-friendly AI-powered PPE detection system.

## Features

- 📸 **Image Detection**: Upload and detect PPE violations in images
- 🎥 **Video Processing**: Process videos with progress tracking
- 📊 **Dashboard**: View violation statistics and recent incidents

## Quick Start

1. **Create a virtual environment and install dependencies:**
```bash
python -m venv .venv
.venv\Scripts\activate          # Windows  (Linux/macOS: source .venv/bin/activate)
pip install -r requirements-dev.txt
```

2. **Run the app:**
```bash
streamlit run app.py
```

Or double-click `run_streamlit.bat` on Windows.

The app will open at `http://localhost:8501` (default port)

## Usage

### Image Detection
1. Go to "📸 Image Detection" tab
2. Upload an image (PNG, JPG, JPEG)
3. Adjust confidence and IoU thresholds if needed
4. Click "🔍 Detect Violations"
5. View results and download annotated image

### Video Processing
1. Go to "🎥 Video Processing" tab
2. Upload a video (MP4, AVI, MOV, MKV)
3. Adjust detection settings
4. Click "🎬 Process Video"
5. Wait for processing (progress bar shows status)
6. Download the annotated video

### Dashboard
- View total violations and statistics
- See violation distribution chart
- Review recent incidents table

## Configuration

Optional: copy `.env.example` to `.env` and fill it in. **Never commit `.env`** (it is git-ignored).
By default the app uses this folder and `model/best.pt`, so no paths are needed.

`REQUIRED_PPE` (default `helmet,vest`) lists the items whose absence counts as a violation.
Other items (shoes, gloves, mask) are flagged only when the model sees an explicit
"No-…" class, because feet and hands are often out of frame.

Run the rule tests with `python -m pytest -q`.

## Troubleshooting

**Port already in use:**
- Check what's using the port: `netstat -ano | findstr :8501`
- Or specify a different port: `streamlit run app.py --server.port 8502`

**Model not loading:**
- Check model path in `.env` or default location
- Verify model file exists

**PyTorch warnings:**
- These are harmless and can be ignored
- The app uses the polling file watcher to minimize them

## File Structure

```
SafeEye_Ai/
├── app.py                # Streamlit UI (single file)
├── utils.py              # Model loading, inference, violation rules, DB, email
├── model/best.pt         # Trained YOLOv8n PPE model
├── tests/                # Rule-engine tests (python -m pytest -q)
├── requirements.txt      # Runtime dependencies
├── requirements-dev.txt  # + test tools
├── .env.example          # Config template (copy to .env, never commit .env)
└── CHANGELOG.md
```

## Notes

- All violations are logged to `logs/violations.sqlite`
- Processed files saved to `flask_outputs/`
- Snapshots saved to `logs/snaps/`
- Email alerts sent if SMTP configured in `.env`
