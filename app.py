"""SafeEye AI dashboard (Streamlit).

The dashboard never opens cameras itself: camera workers run separately
(`python -m safeeye run`) and write events, heartbeats and live previews.
This page only reads them, so monitoring keeps running when the browser is closed.

    python -m safeeye run --ui      (everything)   or   streamlit run app.py   (dashboard only)
"""
import os
import tempfile
from datetime import datetime, timedelta
from pathlib import Path

os.environ.setdefault("STREAMLIT_SERVER_FILE_WATCHER_TYPE", "poll")  # avoids a torch + watcher clash

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402
from PIL import Image  # noqa: E402

from safeeye import __version__  # noqa: E402
from safeeye.api import camera_health  # noqa: E402
from safeeye.cameras import CameraConfig, load_cameras  # noqa: E402
from safeeye.config import get_settings  # noqa: E402
from safeeye.db import Store, to_local, utcnow  # noqa: E402
from safeeye.drawing import blur_faces, draw_detections, limit_size  # noqa: E402
from safeeye.pipeline import MemorySink, Pipeline  # noqa: E402
from safeeye.report import build_daily_report, format_report_text, last_full_day  # noqa: E402
from safeeye.rules import PPE_ITEMS, evaluate_frame_rules  # noqa: E402
from safeeye.sources import FileSource  # noqa: E402

st.set_page_config(page_title="SafeEye AI", page_icon="🛡️", layout="wide")
st.markdown("""
<style>
  .block-container {padding-top: 1.5rem;}
  .badge {display:inline-block;padding:2px 10px;border-radius:12px;font-weight:600;font-size:0.85rem;}
  .ok {background:#DCFCE7;color:#166534;} .bad {background:#FEE2E2;color:#991B1B;} .idle {background:#E5E7EB;color:#374151;}
</style>""", unsafe_allow_html=True)

settings = get_settings()
settings.ensure_dirs()
STATUS_LABEL = {"new": "🔴 New", "acknowledged": "✅ Acknowledged", "false_alarm": "⚪ False alarm"}
MAX_IMAGE_MB = 10


@st.cache_resource
def get_store() -> Store:
    return Store(settings.database_url)


@st.cache_resource
def get_image_detector():
    from safeeye.detector import Detector
    return Detector(settings.model_path, settings.conf, settings.iou, settings.imgsz, track=False)


def fmt_time(dt) -> str:
    return to_local(dt).strftime("%d %b %H:%M:%S") if dt else "—"


def badge(text: str, kind: str) -> str:
    return f'<span class="badge {kind}">{text}</span>'


def bgr_to_rgb(img: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


store = get_store()
camera_names = {c["id"]: c["name"] for c in store.list_cameras()}

st.sidebar.title("🛡️ SafeEye AI")
page = st.sidebar.radio("Menu", ["🏠 Overview", "📹 Live", "🚨 Events", "📊 Reports", "📸 Test an image",
                                 "🎞️ Test a video", "⚙️ Settings"], label_visibility="collapsed")
st.sidebar.caption(f"Version {__version__}")


# ---------------------------------------------------------------- Overview
def page_overview():
    st.title("Overview")
    now = utcnow()
    stats = store.stats(now - timedelta(hours=24))
    cams = [camera_health(c, settings.camera_stale_seconds, now) for c in store.list_cameras() if c["enabled"]]
    online = sum(c["healthy"] for c in cams)
    reviewed = stats["by_status"]["acknowledged"] + stats["by_status"]["false_alarm"]

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Events (last 24 h)", stats["total"])
    c2.metric("Waiting for review", stats["by_status"]["new"])
    false_alarm_share = f"{stats['by_status']['false_alarm'] / reviewed:.0%}" if reviewed else "-"
    c3.metric("False alarms", false_alarm_share,
              help="Share of reviewed events marked as false alarm. These become training data.")
    c4.metric("Cameras online", f"{online} / {len(cams)}")

    if cams and online < len(cams):
        st.warning("Some cameras are offline. See the 📹 Live page for details.")
    if not cams or online == 0:
        st.info("Monitoring is not running. Start it with **start_safeeye.bat** "
                "(or `python -m safeeye run --ui`). Cameras are set in `config/cameras.yaml`.")

    left, right = st.columns([1, 1])
    with left:
        st.subheader("Violations by type (24 h)")
        if stats["by_type"]:
            st.bar_chart(pd.Series(stats["by_type"], name="events").sort_values(ascending=False))
        else:
            st.caption("No events in the last 24 hours.")
    with right:
        st.subheader("Latest events")
        recent = store.list_events(limit=6)
        if not recent:
            st.caption("No events yet.")
        for e in recent:
            st.markdown(f"**{e['type']}** · {camera_names.get(e['camera_id'], e['camera_id'])}"
                        f"{' · ' + e['zone'] if e['zone'] else ''} · {fmt_time(e['detected_at'])} · "
                        f"{STATUS_LABEL[e['status']]}")
    if reviewed:
        st.caption(f"Alert precision so far (24 h): "
                   f"{stats['by_status']['acknowledged'] / reviewed:.0%} of reviewed events were real.")


# ---------------------------------------------------------------- Live
def page_live():
    st.title("Live view")
    st.caption("Pictures refresh every 2 seconds. Faces are blurred. Detection runs in the background "
               "even when this page is closed.")

    @st.fragment(run_every=2)
    def grid():
        now = utcnow()
        cams = [c for c in store.list_cameras() if c["enabled"]]
        if not cams:
            st.info("No cameras enabled. Edit `config/cameras.yaml`, then restart SafeEye.")
            return
        cols = st.columns(2)
        for i, c in enumerate(cams):
            h = camera_health(c, settings.camera_stale_seconds, now)
            with cols[i % 2]:
                if h["healthy"]:
                    state = badge(f"● Online · {h['fps'] or 0:.1f} fps", "ok")
                elif c["status"] in ("offline", "online"):
                    state = badge("● Offline", "bad")
                else:
                    state = badge(f"● {c['status'].capitalize()}", "idle")
                st.markdown(f"**{c['name']}** &nbsp; {state}", unsafe_allow_html=True)
                img = settings.live_dir / f"{c['id']}.jpg"
                if h["healthy"] and img.exists():
                    try:
                        st.image(img.read_bytes(), width="stretch")
                    except OSError:
                        st.caption("Picture is updating…")
                else:
                    msg = c["last_error"] or "No picture. Is SafeEye running?"
                    st.info(msg)
                if h["last_frame_age_s"] is not None and not h["healthy"]:
                    st.caption(f"Last picture {h['last_frame_age_s']:.0f} s ago")
    grid()


# ---------------------------------------------------------------- Events
def page_events():
    st.title("Events")
    st.caption("One event = one person seen without required PPE for at least "
               f"{settings.min_violation_seconds:.0f} seconds. Mark false alarms: they are used to improve the model.")
    types = sorted({v[2] for v in PPE_ITEMS.values()})
    f1, f2, f3, f4 = st.columns(4)
    cam = f1.selectbox("Camera", ["All"] + list(camera_names), format_func=lambda k: camera_names.get(k, k))
    vtype = f2.selectbox("Type", ["All"] + types)
    status = f3.selectbox("Status", ["All", "new", "acknowledged", "false_alarm"],
                          format_func=lambda s: STATUS_LABEL.get(s, s))
    period = f4.selectbox("Period", ["Last 24 hours", "Last 7 days", "Last 30 days", "All time"])
    hours = {"Last 24 hours": 24, "Last 7 days": 168, "Last 30 days": 720}.get(period)

    events = store.list_events(camera_id=None if cam == "All" else cam, type=None if vtype == "All" else vtype,
                               status=None if status == "All" else status,
                               since=utcnow() - timedelta(hours=hours) if hours else None, limit=50)
    if not events:
        st.info("No events match these filters.")
        return
    st.caption(f"Showing the latest {len(events)} event(s).")
    for e in events:
        title = (f"{STATUS_LABEL[e['status']]} — {e['type']} · {camera_names.get(e['camera_id'], e['camera_id'])}"
                 f"{' · ' + e['zone'] if e['zone'] else ''} · {fmt_time(e['detected_at'])}")
        with st.expander(title, expanded=e["status"] == "new" and e is events[0]):
            img_col, info_col = st.columns([3, 2])
            snap = settings.data_dir / e["snapshot_path"] if e["snapshot_path"] else None
            with img_col:
                if snap and snap.is_file():
                    st.image(str(snap), width="stretch")
                else:
                    st.caption("No snapshot (deleted after "
                               f"{settings.snapshot_retention_days} days, or not saved).")
            with info_col:
                duration = (e["detected_at"] - e["started_at"]).total_seconds()
                st.markdown(f"**Type:** {e['type']}  \n"
                            f"**Why:** {'model saw ' + e['type'] if e['reason'] == 'detected' else 'item not seen on person'}  \n"
                            f"**Confidence:** {e['confidence']:.0%}  \n"
                            f"**Seen for:** {duration:.0f} s before the alert  \n"
                            f"**Event ID:** {e['id']}")
                b1, b2, b3 = st.columns(3)
                if b1.button("✅ Real", key=f"ack{e['id']}", disabled=e["status"] == "acknowledged",
                             width="stretch"):
                    store.review_event(e["id"], "acknowledged")
                    st.rerun()
                if b2.button("⚪ False alarm", key=f"fa{e['id']}", disabled=e["status"] == "false_alarm",
                             width="stretch"):
                    store.review_event(e["id"], "false_alarm")
                    st.rerun()
                if b3.button("↩ Reset", key=f"new{e['id']}", disabled=e["status"] == "new",
                             width="stretch"):
                    store.review_event(e["id"], "new")
                    st.rerun()


# ---------------------------------------------------------------- Test image
def page_test_image():
    st.title("Test an image")
    st.caption("Checks one photo with the current model and rules. Nothing is saved.")
    up = st.file_uploader("Photo", type=["jpg", "jpeg", "png"])
    c1, c2 = st.columns(2)
    conf = c1.slider("Confidence threshold", 0.05, 0.95, float(settings.conf), 0.05)
    blur = c2.toggle("Blur faces", value=settings.blur_faces)
    if not up:
        return
    data = up.getvalue()
    if len(data) > MAX_IMAGE_MB * 1024 * 1024:
        st.error(f"Image is larger than {MAX_IMAGE_MB} MB.")
        return
    frame = limit_size(np.array(Image.open(up).convert("RGB"))[:, :, ::-1].copy())
    detector = get_image_detector()
    detector.conf = conf
    dets = detector.detect(frame)
    violations = evaluate_frame_rules(dets, settings.default_required, settings.default_checked,
                                      frame_size=(frame.shape[1], frame.shape[0]),
                                      min_person_height=settings.missing_min_person_height)
    out = draw_detections(frame, dets)
    for v in violations:
        x1, y1, x2, y2 = v["box"]
        cv2.rectangle(out, (x1 - 4, y1 - 4), (x2 + 4, y2 + 4), (40, 40, 230), 3)
    if blur:
        blur_faces(out)

    left, right = st.columns([3, 2])
    left.image(bgr_to_rgb(out), width="stretch")
    with right:
        st.metric("Objects detected", len(dets))
        st.metric("Violations", len(violations))
        if violations:
            for t, n in pd.Series([v["type"] for v in violations]).value_counts().items():
                st.error(f"**{t}** × {n}")
        else:
            st.success("No violations found.")
        if dets:
            st.dataframe(pd.DataFrame([{"object": d["label"], "confidence": round(d["conf"], 2)} for d in dets]),
                         hide_index=True, width="stretch")
        ok, buf = cv2.imencode(".jpg", out)
        st.download_button("Download result", buf.tobytes(), f"safeeye_{Path(up.name).stem}.jpg", "image/jpeg")


# ---------------------------------------------------------------- Test video
def page_test_video():
    st.title("Test a video")
    st.caption(f"Runs the full monitoring logic on a recorded video ({settings.process_fps:g} frames per second "
               f"analysed, a violation must last {settings.min_violation_seconds:g} s). Nothing is saved.")
    up = st.file_uploader("Video", type=["mp4", "avi", "mov", "mkv"])
    if not up or not st.button("▶ Analyse video", type="primary"):
        return
    from safeeye.detector import Detector

    with tempfile.TemporaryDirectory() as tmp:
        src_path = Path(tmp) / f"input{Path(up.name).suffix}"
        src_path.write_bytes(up.getvalue())
        out_path = Path(tmp) / "result.mp4"
        source = FileSource(str(src_path), settings.process_fps)
        try:
            source.open()
        except Exception as e:
            st.error(f"Cannot open this video: {e}")
            return
        cam = CameraConfig(id="test", name=up.name, source=str(src_path))
        detector = Detector(settings.model_path, settings.conf, settings.iou, settings.imgsz, track=True)
        pipeline = Pipeline(cam, settings, detector, MemorySink(), dispatcher=None, save_snapshots=False)
        writer, thumbs, rows, frames = None, [], [], 0
        bar = st.progress(0.0, text="Analysing…")
        start = utcnow()
        while True:
            ok, frame, t = source.read()
            if not ok:
                break
            frame = limit_size(frame)
            res = pipeline.process(frame, t, start + timedelta(seconds=t))
            out = draw_detections(frame, res.detections)
            if settings.blur_faces:
                blur_faces(out)
            if writer is None:
                writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"),
                                         settings.process_fps, (out.shape[1], out.shape[0]))
            writer.write(out)
            for ev in res.events:
                rows.append({"time in video": f"{t:.1f} s", "type": ev["type"], "track": ev.get("track_id"),
                             "confidence": round(ev.get("conf", 0), 2)})
                if len(thumbs) < 24:
                    snap = draw_detections(frame, res.detections, highlight=ev["box"], title=ev["type"])
                    if settings.blur_faces:
                        blur_faces(snap)
                    thumbs.append((t, ev, bgr_to_rgb(snap)))
            frames += 1
            if frames % 5 == 0:
                bar.progress(source.progress, text=f"Analysing… {t:.0f} s")
        source.close()
        if writer is not None:
            writer.release()
        bar.progress(1.0, text="Done")

        c1, c2, c3 = st.columns(3)
        c1.metric("Video length analysed", f"{t:.0f} s" if frames else "0 s")
        c2.metric("Frames analysed", frames)
        c3.metric("Events", len(rows))
        if rows:
            st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
            cols = st.columns(3)
            for i, (tt, ev, img) in enumerate(thumbs):
                cols[i % 3].image(img, caption=f"{ev['type']} at {tt:.1f} s", width="stretch")
        else:
            st.success("No events in this video.")
        if out_path.exists():
            st.download_button("Download annotated video", out_path.read_bytes(),
                               f"safeeye_{Path(up.name).stem}.mp4", "video/mp4")


# ---------------------------------------------------------------- Reports
def page_reports():
    st.title("Daily report")
    try:
        site = load_cameras(settings.cameras_file).site
    except Exception as e:
        st.error(f"cameras.yaml has an error: {e}")
        return
    shifts = ", ".join(f"{s.name} {s.start}-{s.end}" for s in site.shifts) or "no shifts set (midnight to midnight)"
    st.caption(f"A site day starts with the first shift. Shifts: {shifts}. "
               + (f"Sent every day at {site.report.time} via {', '.join(site.report.channels)}."
                  if site.report.enabled else "Automatic sending is off."))
    day = st.date_input("Site day", value=last_full_day(site, datetime.now()), format="DD/MM/YYYY")
    r = build_daily_report(store, site, day)
    t = r["totals"]
    st.caption(f"From {r['from'].replace('T', ' ')} to {r['to'].replace('T', ' ')} (this PC's time)")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Violations", t["events"])
    c2.metric("Not reviewed", t["unreviewed"])
    c3.metric("False-alarm share", f"{r['false_alarm_share']:.0%}" if r["false_alarm_share"] is not None else "-",
              help="False alarms as a share of reviewed events (confirmed + false alarm).")
    c4.metric("Phone alerts sent", r["alerts_sent"], help="Events that reached a supervisor by Telegram or email.")
    if t["events"] == 0:
        st.success("No violations recorded on this day.")
        return

    left, right = st.columns(2)
    with left:
        st.subheader("By zone")
        st.bar_chart(pd.Series(r["by_zone"], name="violations"), horizontal=True)
    with right:
        st.subheader("By shift")
        shift_df = pd.DataFrame({"violations": r["by_shift"], "phone alerts": r["alerts_by_shift"]}).fillna(0)
        st.dataframe(shift_df.astype(int), width="stretch")
        st.subheader("Hotspots")
        for i, h in enumerate(r["hotspots"], 1):
            st.markdown(f"**{i}. {h['zone']}**, {h['type']}, {h['hours']}: {h['events']} violation(s)")
    st.subheader("By hour of day")
    st.bar_chart(pd.Series(r["by_hour"], index=[f"{h:02d}:00" for h in range(24)], name="violations"))
    with st.expander("Table and message text"):
        st.dataframe(pd.DataFrame({"type": list(r["by_type"]), "violations": list(r["by_type"].values())}),
                     hide_index=True)
        subject, body = format_report_text(r)
        st.code(f"{subject}\n\n{body}", language=None)


# ---------------------------------------------------------------- Settings
def page_settings():
    st.title("Settings")
    st.caption("Settings are read from `.env` (see `.env.example`) and cameras from `config/cameras.yaml`. "
               "Restart SafeEye after changing them.")
    s = settings
    st.subheader("Detection")
    st.markdown(f"- Model: `{s.model_path.name}` {'✅' if s.model_path.exists() else '❌ missing'}\n"
                f"- Confidence threshold: **{s.conf}**, frames analysed per second: **{s.process_fps:g}**\n"
                f"- A violation must last **{s.min_violation_seconds:g} s** to become an event; "
                f"the same person is not reported again for **{s.event_memory_seconds / 60:g} min**\n"
                f"- Required PPE (missing = violation): **{', '.join(sorted(s.default_required))}**\n"
                f"- Checked PPE (model sees \"No-…\" = violation): **{', '.join(sorted(s.default_checked))}**")
    st.subheader("Alerts and privacy")
    st.markdown(f"- Email alerts: **{'on' if s.email_configured else 'off'}** "
                f"(max one per camera and type every {s.alert_cooldown_seconds / 60:g} min)\n"
                f"- Faces blurred in saved pictures: **{'yes' if s.blur_faces else 'no'}**\n"
                f"- Snapshots kept for **{s.snapshot_retention_days} days**\n"
                f"- Dashboard and API reachable from: **{s.api_host}** "
                f"{'(this PC only)' if s.api_host in ('127.0.0.1', 'localhost') else '⚠️ network: there is no login yet'}")
    st.subheader("Cameras")
    try:
        cfg = load_cameras(s.cameras_file)
        if not s.cameras_file.exists():
            st.warning("`config/cameras.yaml` not found: showing the example file. Copy it and edit.")
        st.dataframe(pd.DataFrame([{"id": c.id, "name": c.name, "source": c.display_source, "enabled": c.enabled,
                                    "zones": ", ".join(z.name for z in c.zones)} for c in cfg.cameras]),
                     hide_index=True, width="stretch")
    except Exception as e:
        st.error(f"cameras.yaml has an error: {e}")
    st.subheader("Storage")
    st.markdown(f"- Data folder: `{s.data_dir}`\n- Database: `{s.database_url.split('///')[-1]}`")


{"🏠 Overview": page_overview, "📹 Live": page_live, "🚨 Events": page_events, "📊 Reports": page_reports,
 "📸 Test an image": page_test_image, "🎞️ Test a video": page_test_video,
 "⚙️ Settings": page_settings}[page]()
