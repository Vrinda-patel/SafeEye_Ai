"""SafeEye AI dashboard (Streamlit).

The dashboard never opens cameras itself: camera workers run separately
(`python -m safeeye run`) and write events, heartbeats and live previews.
This page only reads them (and can turn a camera off or on), so monitoring
keeps running when the browser is closed.

    python -m safeeye run --ui      (everything)   or   streamlit run app.py   (dashboard only)
"""
import html
import os
import re
import tempfile
from datetime import datetime, timedelta
from pathlib import Path

os.environ.setdefault("STREAMLIT_SERVER_FILE_WATCHER_TYPE", "poll")  # avoids a torch + watcher clash

import altair as alt  # noqa: E402
import cv2  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402
from PIL import Image  # noqa: E402

from safeeye import __version__  # noqa: E402
from safeeye.api import camera_health  # noqa: E402
from safeeye.cameras import CameraConfig, load_cameras  # noqa: E402
from safeeye.config import get_settings  # noqa: E402
from safeeye.control import CameraControl  # noqa: E402
from safeeye.db import Store, to_local, utcnow  # noqa: E402
from safeeye.drawing import blur_faces, draw_detections, limit_size  # noqa: E402
from safeeye.maintenance import delete_events  # noqa: E402
from safeeye.pipeline import MemorySink, Pipeline  # noqa: E402
from safeeye.report import build_daily_report, format_report_text, last_full_day  # noqa: E402
from safeeye.rules import PPE_ITEMS, evaluate_frame_rules  # noqa: E402
from safeeye.sources import FileSource  # noqa: E402

st.set_page_config(page_title="SafeEye AI", page_icon="🛡️", layout="wide")

# Design tokens (the theme itself is in .streamlit/config.toml)
ACCENT = "#C2410C"        # safety orange, dark enough for white text
BAR = "#EA580C"           # chart bars (gradient from BAR_LIGHT to BAR)
BAR_LIGHT = "#FB923C"
INK_MUTED = "#64748B"
NAVY = "#0B1220"          # sidebar / header gradient: deep navy -> steel blue
NAVY_2 = "#1E3A5F"

st.markdown(f"""
<style>
  .block-container {{padding-top: 1.5rem; padding-bottom: 3rem; max-width: 1280px;}}

  /* Page header: a calm navy band with a hint of safety orange at the far end */
  .se-head {{position: relative; overflow: hidden; border-radius: 16px; padding: 1.4rem 1.6rem 1.3rem;
             margin-bottom: 1.25rem; color: #F8FAFC;
             background: linear-gradient(115deg, {NAVY} 0%, #13213A 50%, {NAVY_2} 100%);
             box-shadow: 0 8px 24px -12px rgba(15, 23, 42, .45);}}
  .se-head::after {{content: ""; position: absolute; right: -40px; top: -90px; width: 240px; height: 240px;
                    border-radius: 50%; background: radial-gradient(circle, rgba(249,115,22,.30), transparent 68%);}}
  .se-head h1 {{font-size: 1.6rem; font-weight: 700; margin: 0; padding: 0; letter-spacing: -0.01em;
                color: #FFFFFF;}}
  .se-head p {{color: #CBD5E1; margin: .3rem 0 0 0; font-size: .93rem; max-width: 70ch;}}

  /* Sidebar: deep navy gradient */
  [data-testid="stSidebar"] {{background: linear-gradient(180deg, {NAVY} 0%, #111C31 55%, #172A46 100%);}}
  [data-testid="stSidebar"] hr {{border-color: rgba(148,163,184,.18);}}
  .se-brand {{font-size: 1.25rem; font-weight: 700; letter-spacing: -0.01em; margin-bottom: .2rem; color: #F8FAFC;}}
  .se-brand span {{background: linear-gradient(90deg, {BAR_LIGHT}, #F59E0B); -webkit-background-clip: text;
                   background-clip: text; color: transparent;}}
  .se-section {{font-size: .78rem; font-weight: 600; text-transform: uppercase; letter-spacing: .06em;
                color: {INK_MUTED}; margin: 1.25rem 0 .5rem 0;}}
  .se-empty {{border: 1px dashed #CBD5E1; border-radius: 12px; padding: 2.5rem 1rem; text-align: center;
              color: {INK_MUTED}; background: #F8FAFC;}}
  .se-empty b {{display: block; color: #0F172A; font-size: 1.05rem; margin-bottom: .25rem;}}
  .se-meta {{color: {INK_MUTED}; font-size: .88rem;}}
  .se-kv {{width: 100%; border-collapse: collapse; font-size: .92rem;}}
  .se-kv th, .se-kv td {{border: 0; border-bottom: 1px solid #EEF2F7; padding: .5rem 0; vertical-align: top;
                         text-align: left; background: transparent;}}
  .se-kv tr:last-child th, .se-kv tr:last-child td {{border-bottom: 0;}}
  .se-kv th {{width: 45%; font-weight: 400; color: {INK_MUTED}; padding-right: 1rem;}}
  .se-kv code {{font-size: .8rem; word-break: break-all;}}
  /* KPI cards: white, with a thin orange -> amber line on top */
  [data-testid="stMetric"] {{background: linear-gradient(#FFFFFF, #FFFFFF) padding-box,
                                         linear-gradient(90deg, {ACCENT}, #F59E0B) border-box;
                             border-top: 3px solid transparent !important;
                             box-shadow: 0 1px 2px rgba(15, 23, 42, .05);}}
  [data-testid="stMetricLabel"] p {{font-weight: 600; color: {INK_MUTED};}}
</style>""", unsafe_allow_html=True)

settings = get_settings()
settings.ensure_dirs()
control = CameraControl(settings.data_dir)
STATUS_BADGE = {"new": ":red-badge[New]", "acknowledged": ":green-badge[Real]",
                "false_alarm": ":gray-badge[False alarm]"}
STATUS_LABEL = {"new": "New", "acknowledged": "Real (acknowledged)", "false_alarm": "False alarm"}
MAX_IMAGE_MB = 10
EVENTS_PAGE = 20


@st.cache_resource
def get_store() -> Store:
    return Store(settings.database_url)


@st.cache_resource
def get_image_detector():
    from safeeye.detector import Detector
    return Detector(settings.model_path, settings.conf, settings.iou, settings.imgsz, track=False)


def load_site():
    try:
        return load_cameras(settings.cameras_file).site, None
    except Exception as e:  # a broken cameras.yaml must not take the dashboard down
        return None, str(e)


def fmt_time(dt) -> str:
    return to_local(dt).strftime("%d %b, %H:%M:%S") if dt else "—"


def ago(dt) -> str:
    if not dt:
        return "—"
    s = (utcnow() - dt).total_seconds()
    if s < 60:
        return "just now"
    if s < 3600:
        return f"{s // 60:.0f} min ago"
    if s < 86400:
        return f"{s // 3600:.0f} h ago"
    return to_local(dt).strftime("%d %b")


def bgr_to_rgb(img: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def header(title: str, subtitle: str = "") -> None:
    st.markdown(f"<div class='se-head'><h1>{html.escape(title)}</h1><p>{html.escape(subtitle)}</p></div>",
                unsafe_allow_html=True)


def section(text: str) -> None:
    st.markdown(f"<div class='se-section'>{html.escape(text)}</div>", unsafe_allow_html=True)


def empty(title: str, text: str = "") -> None:
    st.markdown(f"<div class='se-empty'><b>{html.escape(title)}</b>{html.escape(text)}</div>",
                unsafe_allow_html=True)


def camera_state(c: dict, now) -> dict:
    return camera_health(c, settings.camera_stale_seconds, now, control.is_paused(c["id"]))


def state_badge(h: dict) -> str:
    if h["paused"]:
        return ":gray-badge[:material/videocam_off: Off]"
    if h["healthy"]:
        return f":green-badge[:material/videocam: Live · {h['fps'] or 0:.1f} fps]"
    if h["status"] in ("offline", "online"):
        return ":red-badge[:material/error: Offline]"
    if h["status"] == "finished":
        return ":blue-badge[Video finished]"
    return ":orange-badge[Not running]"


def bar_chart(labels, values, horizontal=False, height=260, keep_order=False, title="violations"):
    """Thin single-series bar chart with tooltips (Altair). keep_order: don't sort the categories."""
    df = pd.DataFrame({"label": list(labels), title: list(values)})
    sort = None if keep_order else "-x" if horizontal else "-y"
    cat = alt.X if not horizontal else alt.Y
    val = alt.Y if not horizontal else alt.X
    # gradient runs from the baseline (lighter) to the bar end (stronger)
    fill = alt.Gradient(gradient="linear", stops=[alt.GradientStop(color=BAR_LIGHT, offset=0),
                                                  alt.GradientStop(color=BAR, offset=1)],
                        x1=0, x2=1 if horizontal else 0, y1=0 if horizontal else 1, y2=0)
    mark = {"color": fill, "cornerRadiusEnd": 4, **({"size": 14} if horizontal else {})}
    chart = alt.Chart(df).mark_bar(**mark).encode(
        cat("label:N", sort=sort, title=None,
            axis=alt.Axis(labelAngle=0, labelLimit=180, ticks=False, labelOverlap=True)),
        val(f"{title}:Q", title=None, axis=alt.Axis(tickMinStep=1, grid=True, gridColor="#EEF2F7",
                                                    domain=False, ticks=False)),
        tooltip=[alt.Tooltip("label:N", title=""), alt.Tooltip(f"{title}:Q", title=title.capitalize())],
    ).properties(height=height).configure_view(strokeWidth=0)
    st.altair_chart(chart, width="stretch")


store = get_store()
camera_names = {c["id"]: c["name"] for c in store.list_cameras()}


# ---------------------------------------------------------------- Overview
def page_overview():
    site, _ = load_site()
    now = utcnow()
    header("Overview", f"{site.name if site else 'Your site'} · last 24 hours")
    stats = store.stats(now - timedelta(hours=24))
    cams = [camera_state(c, now) for c in store.list_cameras() if c["enabled"]]
    active = [c for c in cams if not c["paused"]]
    online = sum(c["healthy"] for c in active)
    reviewed = stats["by_status"]["acknowledged"] + stats["by_status"]["false_alarm"]

    if not active:
        st.info("No camera is on. Turn one on in **Live cameras**." if cams else
                "Monitoring is not running. Start it with **start_safeeye.bat** (or `python -m safeeye run --ui`).",
                icon=":material/info:")
    elif online == 0:
        st.warning("Monitoring is not running. Start it with **start_safeeye.bat** "
                   "(or `python -m safeeye run --ui`).", icon=":material/warning:")
    elif online < len(active):
        st.warning("Some cameras are offline. See **Live cameras** for details.", icon=":material/warning:")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Violations", stats["total"], border=True, help="Events in the last 24 hours.")
    c2.metric("Waiting for review", stats["by_status"]["new"], border=True,
              help="Mark them Real or False alarm on the Events page.")
    c3.metric("False-alarm share", f"{stats['by_status']['false_alarm'] / reviewed:.0%}" if reviewed else "–",
              border=True, help="False alarms as a share of reviewed events. Lower is better.")
    off = len(cams) - len(active)
    c4.metric("Cameras live", f"{online} / {len(active)}", border=True,
              help="Cameras sending pictures right now." + (f" {off} turned off." if off else ""))

    left, right = st.columns([3, 2], gap="large")
    with left:
        section("Violations by hour")
        events = store.list_events(since=now - timedelta(hours=24), limit=1000)
        start = to_local(now).replace(minute=0, second=0, microsecond=0) - timedelta(hours=23)
        counts = [0] * 24
        for e in events:
            i = int((to_local(e["detected_at"]) - start).total_seconds() // 3600)
            if 0 <= i < 24:
                counts[i] += 1
        if events:
            bar_chart([(start + timedelta(hours=i)).strftime("%H:00") for i in range(24)], counts,
                      keep_order=True, height=240)
        else:
            empty("No violations in the last 24 hours", "")
    with right:
        section("By type")
        if stats["by_type"]:
            bar_chart(stats["by_type"].keys(), stats["by_type"].values(), horizontal=True,
                      height=max(120, 44 * len(stats["by_type"])))
        else:
            st.caption("Nothing to show yet.")
        section("Cameras")
        if not cams:
            st.caption("No cameras enabled in `config/cameras.yaml`.")
        for c in cams:
            st.markdown(f"**{c['name']}** &nbsp; {state_badge(c)}")

    section("Latest events")
    recent = store.list_events(limit=4)
    if not recent:
        empty("No events yet", "")
        return
    for col, e in zip(st.columns(4), recent):
        with col.container(border=True):
            snap = settings.data_dir / e["snapshot_path"] if e["snapshot_path"] else None
            if snap and snap.is_file():
                st.image(str(snap), width="stretch")
            st.markdown(f"**{e['type']}** &nbsp; {STATUS_BADGE[e['status']]}")
            st.markdown(f"<div class='se-meta'>{html.escape(camera_names.get(e['camera_id'], e['camera_id']))}"
                        f"{' · ' + html.escape(e['zone']) if e['zone'] else ''}<br>{ago(e['detected_at'])}</div>",
                        unsafe_allow_html=True)
    st.page_link(PAGES["events"], label="Review all events", icon=":material/arrow_forward:")


# ---------------------------------------------------------------- Live
def _set_power(camera_id: str) -> None:
    control.set_paused(camera_id, not st.session_state[f"power_{camera_id}"])


def page_live():
    header("Live cameras", "Pictures refresh every 2 seconds. Turn a camera off to release it "
                           "(the webcam light goes off); SafeEye remembers this after a restart.")

    @st.fragment(run_every=2)
    def grid():
        now = utcnow()
        cams = [c for c in store.list_cameras() if c["enabled"]]
        if not cams:
            empty("No cameras enabled", "Add one in config/cameras.yaml, then restart SafeEye.")
            return
        for row in range(0, len(cams), 2):
            for col, c in zip(st.columns(2, gap="medium"), cams[row:row + 2]):
                h = camera_state(c, now)
                key = f"power_{c['id']}"
                st.session_state[key] = not h["paused"]        # follow changes made elsewhere (API)
                with col.container(border=True):
                    name_col, switch_col = st.columns([3, 1], vertical_alignment="center")
                    name_col.markdown(f"**{c['name']}** &nbsp; {state_badge(h)}")
                    switch_col.toggle("On", key=key, on_change=_set_power, args=(c["id"],))
                    img = settings.live_dir / f"{c['id']}.jpg"
                    if h["paused"]:
                        empty("Camera is off", "Turn it on to start monitoring again.")
                    elif h["healthy"] and img.exists():
                        try:
                            st.image(img.read_bytes(), width="stretch")
                        except OSError:
                            st.caption("Picture is updating…")
                    else:
                        empty("No picture", c["last_error"] or "Is SafeEye running? Start it with start_safeeye.bat.")
                    meta = [f"Camera device {c['source']}" if str(c["source"]).isdigit() else c["source"]]
                    if h["last_frame_age_s"] is not None and not h["healthy"] and not h["paused"]:
                        meta.append(f"last picture {h['last_frame_age_s']:.0f} s ago")
                    st.caption(" · ".join(meta))
    grid()


# ---------------------------------------------------------------- Events
def _review(event_id: int, status: str) -> None:
    store.review_event(event_id, status)


def _delete(event_ids) -> None:
    n = len(delete_events(settings, store, event_ids))
    st.toast(f"Deleted {n} event(s)", icon=":material/delete:")


def page_events():
    header("Events", f"One event = a violation that lasted at least {settings.min_violation_seconds:.0f} s. "
                     "Marking false alarms helps improve the model.")
    types = sorted({v[2] for v in PPE_ITEMS.values()})
    with st.container(border=True):
        f1, f2, f3, f4 = st.columns(4)
        cam = f1.selectbox("Camera", ["All"] + list(camera_names), format_func=lambda k: camera_names.get(k, k))
        vtype = f2.selectbox("Type", ["All"] + types)
        status = f3.selectbox("Status", ["All", "new", "acknowledged", "false_alarm"],
                              format_func=lambda s: STATUS_LABEL.get(s, s))
        period = f4.selectbox("Period", ["Last 24 hours", "Last 7 days", "Last 30 days", "All time"])
    hours = {"Last 24 hours": 24, "Last 7 days": 168, "Last 30 days": 720}.get(period)
    limit = st.session_state.setdefault("events_limit", EVENTS_PAGE)

    events = store.list_events(camera_id=None if cam == "All" else cam, type=None if vtype == "All" else vtype,
                               status=None if status == "All" else status,
                               since=utcnow() - timedelta(hours=hours) if hours else None, limit=limit + 1)
    more, events = len(events) > limit, events[:limit]
    if not events:
        empty("No events match these filters", "Try a longer period or another camera.")
        return
    count_col, bulk_col = st.columns([3, 1], vertical_alignment="center")
    count_col.caption(f"{len(events)}{'+' if more else ''} event(s), newest first")
    with bulk_col.popover(f"Delete these {len(events)}", icon=":material/delete_sweep:", width="stretch"):
        st.markdown(f"Delete the **{len(events)} event(s)** shown here, with their pictures? This cannot be undone.")
        st.caption("Tip: marking an event as False alarm keeps it as training data for a better model.")
        st.button("Yes, delete them", key="bulk_delete", type="primary", icon=":material/delete_forever:",
                  width="stretch", on_click=_delete, args=([e["id"] for e in events],))
    for e in events:
        with st.container(border=True):
            img_col, info_col, act_col = st.columns([2, 3, 1.4], gap="medium", vertical_alignment="center")
            snap = settings.data_dir / e["snapshot_path"] if e["snapshot_path"] else None
            with img_col:
                if snap and snap.is_file():
                    st.image(str(snap), width="stretch")
                else:
                    empty("No snapshot", f" Snapshots are kept for {settings.snapshot_retention_days} days.")
            with info_col:
                duration = (e["detected_at"] - e["started_at"]).total_seconds()
                why = "model saw it" if e["reason"] == "detected" else "item not seen on the person"
                st.markdown(f"#### {e['type']} &nbsp; {STATUS_BADGE[e['status']]}")
                st.markdown(
                    f"<div class='se-meta'>{html.escape(camera_names.get(e['camera_id'], e['camera_id']))}"
                    f"{' · ' + html.escape(e['zone']) if e['zone'] else ''} · {fmt_time(e['detected_at'])}<br>"
                    f"Why: {why} · confidence {e['confidence']:.0%} · seen for {duration:.0f} s · #{e['id']}</div>",
                    unsafe_allow_html=True)
            with act_col:
                st.button("Real", key=f"ack{e['id']}", icon=":material/check_circle:", width="stretch",
                          type="primary" if e["status"] == "new" else "secondary",
                          disabled=e["status"] == "acknowledged", on_click=_review, args=(e["id"], "acknowledged"))
                st.button("False alarm", key=f"fa{e['id']}", icon=":material/do_not_disturb_on:", width="stretch",
                          disabled=e["status"] == "false_alarm", on_click=_review, args=(e["id"], "false_alarm"))
                if e["status"] != "new":
                    st.button("Undo", key=f"new{e['id']}", icon=":material/undo:", width="stretch", type="tertiary",
                              on_click=_review, args=(e["id"], "new"))
                with st.popover("Delete", icon=":material/delete:", width="stretch"):
                    st.markdown("Delete this event and its picture? This cannot be undone.")
                    st.button("Yes, delete", key=f"del{e['id']}", type="primary", icon=":material/delete_forever:",
                              width="stretch", on_click=_delete, args=([e["id"]],))
    if more and st.button("Show more", icon=":material/expand_more:"):
        st.session_state["events_limit"] = limit + EVENTS_PAGE
        st.rerun()


# ---------------------------------------------------------------- Reports
def page_reports():
    site, err = load_site()
    if err:
        header("Daily report")
        st.error(f"cameras.yaml has an error: {err}")
        return
    shifts = ", ".join(f"{s.name} {s.start}–{s.end}" for s in site.shifts) or "no shifts (midnight to midnight)"
    sending = (f"sent daily at {site.report.time} via {', '.join(site.report.channels)}"
               if site.report.enabled else "automatic sending is off")
    header("Daily report", f"Shifts: {shifts} · {sending}")

    pick, span = st.columns([1, 3], vertical_alignment="bottom")
    day = pick.date_input("Site day", value=last_full_day(site, datetime.now()), format="DD/MM/YYYY")
    r = build_daily_report(store, site, day)
    t = r["totals"]
    span.caption(f"{r['from'].replace('T', ' ')} → {r['to'].replace('T', ' ')} (this PC's time). "
                 "A site day starts with the first shift.")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Violations", t["events"], border=True)
    c2.metric("Not reviewed", t["unreviewed"], border=True)
    c3.metric("False-alarm share", f"{r['false_alarm_share']:.0%}" if r["false_alarm_share"] is not None else "–",
              border=True, help="False alarms as a share of reviewed events (real + false alarm).")
    c4.metric("Phone alerts sent", r["alerts_sent"], border=True,
              help="Events that reached a supervisor by Telegram or email.")
    if t["events"] == 0:
        empty("No violations recorded on this day", "")
        return

    left, right = st.columns([3, 2], gap="large")
    with left:
        section("By hour of the site day")
        first = int(r["from"][11:13])
        hours = [(first + i) % 24 for i in range(24)]
        bar_chart([f"{h:02d}:00" for h in hours], [r["by_hour"][h] for h in hours], keep_order=True, height=240)
        section("By zone")
        bar_chart(r["by_zone"].keys(), r["by_zone"].values(), horizontal=True,
                  height=max(120, 40 * len(r["by_zone"])))
    with right:
        section("Hotspots")
        for i, hs in enumerate(r["hotspots"], 1):
            with st.container(border=True):
                st.markdown(f"**{i}. {hs['zone']}** &nbsp; :orange-badge[{hs['events']} violation(s)]")
                st.markdown(f"<div class='se-meta'>{html.escape(hs['type'])} · {hs['hours']}</div>",
                            unsafe_allow_html=True)
        section("By shift")
        shift_df = pd.DataFrame({"Violations": r["by_shift"], "Phone alerts": r["alerts_by_shift"]}).fillna(0)
        st.dataframe(shift_df.astype(int), width="stretch")
        section("By type")
        st.dataframe(pd.DataFrame({"Type": list(r["by_type"]), "Violations": list(r["by_type"].values())}),
                     hide_index=True, width="stretch")
    with st.expander("Message text (as sent on Telegram / email)", icon=":material/chat:"):
        subject, body = format_report_text(r)
        st.code(f"{subject}\n\n{body}", language=None)


# ---------------------------------------------------------------- Test image
def page_test_image():
    header("Test an image", "Checks one photo with the current model and rules. Nothing is saved.")
    with st.container(border=True):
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

    left, right = st.columns([3, 2], gap="large")
    left.image(bgr_to_rgb(out), width="stretch")
    with right:
        m1, m2 = st.columns(2)
        m1.metric("Objects", len(dets), border=True)
        m2.metric("Violations", len(violations), border=True)
        if violations:
            for t, n in pd.Series([v["type"] for v in violations]).value_counts().items():
                st.error(f"**{t}** × {n}", icon=":material/warning:")
        else:
            st.success("No violations found.", icon=":material/check_circle:")
        if dets:
            st.dataframe(pd.DataFrame([{"Object": d["label"], "Confidence": round(d["conf"], 2)} for d in dets]),
                         hide_index=True, width="stretch")
        ok, buf = cv2.imencode(".jpg", out)
        st.download_button("Download result", buf.tobytes(), f"safeeye_{Path(up.name).stem}.jpg", "image/jpeg",
                           icon=":material/download:")


# ---------------------------------------------------------------- Test video
def page_test_video():
    header("Test a video", f"Runs the full monitoring logic on a recording ({settings.process_fps:g} frames per "
                           f"second, a violation must last {settings.min_violation_seconds:g} s). Nothing is saved.")
    with st.container(border=True):
        up = st.file_uploader("Video", type=["mp4", "avi", "mov", "mkv"])
        go = st.button("Analyse video", type="primary", icon=":material/play_arrow:", disabled=not up)
    if not up or not go:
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
                rows.append({"Time in video": f"{t:.1f} s", "Type": ev["type"], "Track": ev.get("track_id"),
                             "Confidence": round(ev.get("conf", 0), 2)})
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
        c1.metric("Video analysed", f"{t:.0f} s" if frames else "0 s", border=True)
        c2.metric("Frames analysed", frames, border=True)
        c3.metric("Events", len(rows), border=True)
        if rows:
            st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
            cols = st.columns(3)
            for i, (tt, ev, img) in enumerate(thumbs):
                cols[i % 3].image(img, caption=f"{ev['type']} at {tt:.1f} s", width="stretch")
        else:
            st.success("No events in this video.", icon=":material/check_circle:")
        if out_path.exists():
            st.download_button("Download annotated video", out_path.read_bytes(),
                               f"safeeye_{Path(up.name).stem}.mp4", "video/mp4", icon=":material/download:")


# ---------------------------------------------------------------- Settings
def _inline(text: str) -> str:
    """Escape, then allow **bold** and `code` only."""
    out = html.escape(text)
    out = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", out)
    return re.sub(r"`(.+?)`", r"<code>\1</code>", out)


def _rows(pairs) -> None:
    """A two-column key/value list whose rows always line up."""
    body = "".join(f"<tr><th>{html.escape(k)}</th><td>{_inline(v)}</td></tr>" for k, v in pairs)
    st.markdown(f"<table class='se-kv'>{body}</table>", unsafe_allow_html=True)


def page_settings():
    header("Settings", "Read from .env (see .env.example) and config/cameras.yaml. Restart SafeEye after changes.")
    s = settings
    site, err = load_site()
    left, right = st.columns(2, gap="large")
    with left:
        with st.container(border=True):
            section("Detection")
            _rows([("Model", f"`{s.model_path.name}` {'✅' if s.model_path.exists() else '❌ missing'}"),
                   ("Confidence threshold", f"**{s.conf}**"),
                   ("Frames analysed per second", f"**{s.process_fps:g}**"),
                   ("Violation must last", f"**{s.min_violation_seconds:g} s**"),
                   ("Same person not reported again for", f"**{s.event_memory_seconds / 60:g} min**"),
                   ("Required PPE (missing = violation)", f"**{', '.join(sorted(s.default_required))}**"),
                   ("Checked PPE (model sees “No-…”)", f"**{', '.join(sorted(s.default_checked))}**")])
        with st.container(border=True):
            section("Privacy and storage")
            _rows([("Faces blurred in pictures", "**yes**" if s.blur_faces else "**no** (SAFEEYE_BLUR_FACES=true to turn on)"),
                   ("Snapshots kept for", f"**{s.snapshot_retention_days} days**"),
                   ("Dashboard and API reachable from",
                    f"**{s.api_host}** " + ("(this PC only)" if s.api_host in ("127.0.0.1", "localhost")
                                            else "⚠️ network: there is no login yet")),
                   ("Data folder", f"`{s.data_dir}`")])
    with right:
        with st.container(border=True):
            section("Alerts")
            rows = [("Telegram", f"**{'on' if s.telegram_configured else 'off'}**"
                                 + (f" · {len(s.telegram_chats)} chat(s)" if s.telegram_configured else "")),
                    ("Email", f"**{'on' if s.email_configured else 'off'}**"),
                    ("Max one alert per camera and type every", f"**{s.alert_cooldown_seconds / 60:g} min**"),
                    ("Voice (default)", f"**{'on' if s.voice_enabled else 'off'}** · language {s.voice_language}")]
            if site:
                shifts = ", ".join(f"{x.name} {x.start}–{x.end}" for x in site.shifts) or "none"
                rows += [("Alert mode", f"**{site.alert_mode}**"
                                        + (" · only during shifts" if site.alerts_only_in_shifts else "")),
                         ("Shifts", shifts),
                         ("Daily report", f"**{site.report.time}** via {', '.join(site.report.channels)}"
                                          if site.report.enabled else "**off**")]
            _rows(rows)
        with st.container(border=True):
            section("Cameras")
            if err:
                st.error(f"cameras.yaml has an error: {err}")
            else:
                cfg = load_cameras(s.cameras_file)
                if not s.cameras_file.exists():
                    st.caption("`config/cameras.yaml` not found: showing the example file. Copy it and edit.")
                st.dataframe(pd.DataFrame([{"ID": c.id, "Name": c.name, "Source": c.display_source,
                                            "Enabled": c.enabled, "Zones": ", ".join(z.name for z in c.zones)}
                                           for c in cfg.cameras]), hide_index=True, width="stretch")


# ---------------------------------------------------------------- Navigation
PAGES = {
    "overview": st.Page(page_overview, title="Overview", icon=":material/dashboard:", default=True),
    "live": st.Page(page_live, title="Live cameras", icon=":material/videocam:", url_path="live"),
    "events": st.Page(page_events, title="Events", icon=":material/notifications:", url_path="events"),
    "reports": st.Page(page_reports, title="Daily report", icon=":material/bar_chart:", url_path="reports"),
    "image": st.Page(page_test_image, title="Test an image", icon=":material/image:", url_path="test-image"),
    "video": st.Page(page_test_video, title="Test a video", icon=":material/movie:", url_path="test-video"),
    "settings": st.Page(page_settings, title="Settings", icon=":material/settings:", url_path="settings"),
}
nav = st.navigation({
    "Monitor": [PAGES["overview"], PAGES["live"], PAGES["events"], PAGES["reports"]],
    "Tools": [PAGES["image"], PAGES["video"]],
    "System": [PAGES["settings"]],
})

with st.sidebar:
    now = utcnow()
    cams = [camera_state(c, now) for c in store.list_cameras() if c["enabled"]]
    live = sum(c["healthy"] for c in cams)
    waiting = store.stats(now - timedelta(hours=24))["by_status"]["new"]
    st.markdown("<div class='se-brand'>🛡️ Safe<span>Eye</span> AI</div>", unsafe_allow_html=True)
    st.markdown((f":green-badge[:material/radio_button_checked: {live} camera(s) live]" if live
                 else ":gray-badge[:material/pause_circle: Monitoring idle]")
                + (f" &nbsp; :red-badge[{waiting} to review]" if waiting else ""))
    st.caption(f"Version {__version__}")

nav.run()
