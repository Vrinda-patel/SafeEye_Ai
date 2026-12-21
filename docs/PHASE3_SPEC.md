# Phase 3 spec: "Virtual Safety Officer"

Status: **agreed, in progress**. Branch: `phase-3-portfolio`.

## 1. Problem

Small Indian sites (fewer than 250 workers) do not have to hire a safety officer, and most do not.
These sites need something that watches PPE for them. Today SafeEye detects violations and sends
email. That is the wrong channel for a site supervisor: nobody on site reads email. There is also
no way to see *where* and *when* violations happen. The market research
(`reports/AI PPE safety market gaps.md`) shows that alert noise is the main reason these products
get switched off.

Phase 3 turns SafeEye into a small-site bundle:
- few, useful alerts on the phone;
- a spoken warning on site, in Hindi;
- a "quiet" pilot mode;
- a daily report a contractor can act on.

The model stays **v1** (`model/best.pt`). The v2 model is SafeEye 3.0.

## 2. Success measures

These are the two KPIs from the market report. Both are computed by the daily report.

- **Alerts per shift** sent to supervisors. Lower is better, provided real violations still get
  through.
- **False-alarm share**: false alarms as a share of reviewed events (`false_alarm / (confirmed + false_alarm)`).

## 3. Scope

| # | Feature | Out of scope for now |
|---|---------|----------------------|
| 1 | Telegram alerts (photo + caption) | WhatsApp Cloud API (needs Meta business verification) |
| 2 | Spoken alerts on site, WAV clips, Hindi first | Live TTS at runtime, other languages until requested |
| 3 | `alert_mode: quiet \| live`, alerts only in shift hours | Per-person tracking or face ID (no faces are stored) |
| 4 | Shifts + daily report (Telegram / email / API / dashboard) | PDF export, weekly or monthly reports |

Also out of scope: v2 model, gate check-in app, VLM second check, login/auth, Docker, ONNX.

## 4. Design

### 4.1 Telegram notifier (`safeeye/notify.py`)

- `TelegramNotifier` implements the existing `Notifier` protocol (`name = "telegram"`,
  `send(subject, body, attachment)`).
- If there is a snapshot (already face-blurred), it calls `sendPhoto` with the caption.
  Otherwise it calls `sendMessage`. The caption is cut to Telegram's 1024-character limit.
- The message goes to every chat ID, one call each. If any chat fails, the notifier raises
  *after* trying all of them. The existing `AlertDispatcher._send` then stores it as `failed`,
  just like email.
- It uses `httpx` with a 15 s timeout. `httpx` moves from `requirements-dev.txt` to
  `requirements.txt`.
- **Security:** the bot token is part of the Telegram URL. The notifier logs and stores errors
  only after replacing the token with `***`. The token lives only in `.env` (git-ignored).
- `build_notifiers()` adds Telegram when `telegram_configured` is true.
- CLI helpers:
  - `python -m safeeye telegram-chats` calls `getUpdates` and prints the chat IDs that have
    messaged the bot.
  - `python -m safeeye test-alert` sends one test message through every configured channel.

New settings:

```
SAFEEYE_TELEGRAM_TOKEN=123456:ABC...      # from @BotFather
SAFEEYE_TELEGRAM_CHAT_IDS=111111,-100222  # comma-separated; group IDs are negative
SAFEEYE_TELEGRAM_ENABLED=true
```

### 4.2 Spoken alerts (`safeeye/voice.py`)

- `VoiceAnnouncer.announce(camera_id, zone, item, now_s)` plays a WAV clip on the PC speaker.
  - It runs in a background thread, so detection never waits for audio.
  - On Windows it uses the built-in `winsound` (no install needed). On other systems it is
    turned off and a log line says so.
- **Clips:** `assets/voice/<lang>/<item>.wav`, e.g. `assets/voice/hi/helmet.wav`. There are
  4 items: helmet, vest, shoes, gloves. Any missing clip falls back to `<lang>/generic.wav`
  ("Kripya safety ka saaman pehniye"). If that is also missing, nothing plays and one warning is
  logged.
- **Cooldown:** its own setting, separate from phone alerts. The key is camera + zone + item,
  default 30 s, so one worker is not nagged non-stop.
- **Wiring:** `Pipeline.process` calls the announcer right after `dispatcher.dispatch`, for each
  new event. Each camera runs in its own worker process, so each has its own announcer. Two
  cameras can speak at the same time. That is acceptable for a site with 1-2 cameras.
- **Clip creation:** `python tools/make_voice_clips.py` writes the clips from a text table using
  gTTS (see §7). You can also record your own on a phone and drop the WAV files in. The tool
  converts other formats with `ffmpeg` when it is installed.

Messages (Hindi, to be confirmed):

| item | text |
|------|------|
| helmet | "Kripya helmet pehniye." |
| vest | "Kripya safety jacket pehniye." |
| shoes | "Kripya safety joote pehniye." |
| gloves | "Kripya dastane pehniye." |
| generic | "Kripya safety ka saaman pehniye." |

### 4.3 Alert-noise control

- `alert_mode: live | quiet` can be set at site level, and a camera can override it.
  - **quiet:** every event is still stored and shown on the dashboard. No phone alert and no
    voice. The daily report **is** still sent, because that is the point of a 30-day pilot:
    show the hotspots first, turn alerts on later.
- `alerts_only_in_shifts: true` (default `false`): an event outside every shift is stored but
  gets no phone or voice alert.
- Both rules are checked in one place, `Pipeline`, before it calls the dispatcher and the
  announcer.

### 4.4 Shifts and the daily report (`safeeye/report.py`)

Config in `cameras.yaml`:

```yaml
site:
  name: Demo site
  alert_mode: live            # live | quiet
  alerts_only_in_shifts: false
  shifts:
    - {name: Day,   start: "08:00", end: "20:00"}
    - {name: Night, start: "20:00", end: "08:00"}   # crosses midnight
  report:
    enabled: true
    time: "08:15"              # local time it is sent
    channels: [telegram, email]

cameras:
  - id: gate
    alert_mode: quiet          # optional override
    voice: {enabled: true, language: hi}
    zones:
      - name: Welding bay
        voice: {enabled: false}   # optional zone override
```

**Rules:**
- **Time:** everything uses the PC's local time, the same as the dashboard today (`to_local`).
- **Site day:** a site day starts at the start of the first shift. With the default shifts,
  day D runs from D 08:00 to D+1 08:00, so a night shift is never split. With no shifts
  configured, a day is midnight to midnight and everything counts as one shift, "All day".
- **Shift validation:** shifts must not overlap. Gaps are allowed; an event in a gap counts as
  "Off-shift".
- **No database change:** the shift is worked out from `detected_at` when the report is built.
  There is no migration, and older events also get shifts.

`build_daily_report(store, site_cfg, day) -> dict`:

- totals: events, confirmed, false alarm, unreviewed;
- events by zone, by shift, by violation type, and by hour (0-23);
- the top 3 hotspots (zone + violation type + hour band with the most events);
- false-alarm share (KPI 2);
- phone alerts sent per shift (KPI 1): events with at least one `sent` row in the `alerts` table,
  so one event sent by Telegram and email counts once. Voice is not stored there;
- camera uptime is **not** included (no data for it yet).

**Delivery:**
- `format_report_text(report)` makes a short text, under 1024 characters, for Telegram/email.
- **Scheduling:** the supervisor loop already runs an hourly cleanup. It also checks once a
  minute whether the report time has passed. If it has, it sends yesterday's site day.
- **No duplicates:** the last sent day is stored in `data/report_state.json`, so a restart never
  sends twice. A missed report (PC was off) is sent once on the next start; only the latest
  finished day is sent, not a backlog. On the very first start (no state file) nothing old is
  sent: the first report is for the current day. If every channel fails, it retries after
  15 minutes.
- **API:** `GET /api/reports/daily?day=YYYY-MM-DD` returns the JSON (under `/api` like the other
  endpoints). The default is the last full
  site day.
- **Dashboard:** a new "📊 Reports" page with a day picker and the KPIs, plus charts by
  zone/shift/hour and the hotspot list.

### 4.5 Config changes summary

- `Settings` (`.env`) gets these new fields:
  - `telegram_token`, `telegram_chat_ids`, `telegram_enabled`;
  - `voice_enabled` (default `false`), `voice_language` (`hi`), `voice_cooldown_seconds` (30).
- `cameras.yaml` gets these new optional keys, all with defaults, so old files still load:
  - site level: `alert_mode`, `alerts_only_in_shifts`, `shifts`, `report`;
  - per camera or zone: `alert_mode` and `voice` (zones get `voice` only).
- `.env.example` documents every new setting. `cameras.example.yaml` shows the new keys.

## 5. Acceptance tests (all automated, no network, no speaker)

1. **Telegram:**
   - A fake HTTP transport records requests. A photo is sent with the right caption to 2 chats.
   - A failure in one chat is stored as `failed`.
   - The token never appears in the stored error.
2. **Telegram, no snapshot:** `sendMessage` is used, and a long caption is cut to 1024
   characters.
3. **Voice:**
   - A fake player records clips. The right clip is played for the language and item.
   - The cooldown blocks a repeat within 30 s and allows it after.
   - A missing clip falls back to `generic.wav`.
4. **Quiet mode:** the event is stored, the dispatcher and announcer are not called, and a
   camera override works both ways.
5. **Shift hours:** with `alerts_only_in_shifts`, an event at 21:00 with a day-only shift gets no
   alert.
6. **Shift maths:**
   - 07:59 belongs to the previous site day's Night shift. 08:00 is Day. 23:30 and 02:00 are
     Night of the same site day.
   - Overlapping shifts are rejected when the config loads.
7. **Report:** built on a fixed set of events and alerts. It checks totals, by-zone/shift/hour
   counts, the top-3 hotspots, the false-alarm share, alerts per shift, and that a day with no
   reviews shows "-" for the share.
8. **Scheduling:**
   - The report is not sent before its time and is sent once after it.
   - After a restart there is no second send, and a missed day is sent once.
9. **API:** `GET /api/reports/daily` returns 200 with the expected keys, and a bad date returns 422.
10. **Back-compat:** the old `cameras.example.yaml` (without new keys) still loads, and all 47
    existing tests stay green. `ruff check .` passes in CI.

## 6. Delivery plan (one commit each; the app works after every commit)

| Step | Content | Est. |
|------|---------|------|
| 0 | Housekeeping commit + this spec | done |
| 1 | Telegram notifier + `telegram-chats` / `test-alert` commands + tests 1-2 | 0.5 day |
| 2 | Voice announcer + clip tool + tests 3 | 0.5 day |
| 3 | Quiet mode + shift-hours gate + tests 4-5 | 0.25 day |
| 4 | Shifts, report, scheduler, API, dashboard page + tests 6-9 | 1 day |
| 5 | README setup section, `.env.example`, CHANGELOG, resume bullet | 0.25 day |

## 7. Decisions (agreed 2026-12-21)

1. **Telegram first.** WhatsApp comes later through the same `Notifier` interface.
2. **Voice language: Hindi only.** The texts are in §4.2. The clip tool writes them in
   Devanagari so the TTS pronounces them correctly, e.g. "कृपया हेलमेट पहनिए।"
3. **Voice clips: TTS, using gTTS.**
   - This PC has no Hindi Windows voice, so gTTS is the practical choice. It needs internet
     only while the clips are made; playback is offline.
   - `ffmpeg`, already installed, converts the MP3 output to WAV.
   - The generated clips are git-ignored, not committed, because the terms for Google's TTS
     output are unclear. You run `tools/make_voice_clips.py` once after cloning.
   - gTTS is a dev/setup dependency only, not a runtime one.
4. **Default shifts:** Day 08:00-20:00 and Night 20:00-08:00, report at 08:15. No other
   timings were given, and these can be changed in `cameras.yaml`.

## 8. Risks

- **The v1 model misses people (Person AP50 = 0.00).** Alerts come from No-Helmet/No-Vest boxes.
  Phase 3 does not change detection quality. The report's false-alarm share will show how bad
  it is on a real site, and that is the input for v2.
- **Internet drops on site.** Telegram alerts fail and are recorded as `failed`. Voice and
  storage keep working offline. Retrying failed alerts is not in this phase.
- **Telegram bot rate limits** (about 30 messages/s): far above what a small site with a 120 s
  cooldown produces.
