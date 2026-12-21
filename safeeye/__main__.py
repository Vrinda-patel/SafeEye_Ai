"""SafeEye command line.

    python -m safeeye run [--ui] [--no-api] [--camera ID ...] [--max-seconds N]   start everything
    python -m safeeye worker --camera ID [--max-seconds N]      one camera worker
    python -m safeeye api                                       API only
    python -m safeeye check                                     show settings, model and cameras
    python -m safeeye cleanup                                   delete old snapshots now
    python -m safeeye telegram-chats                            find your Telegram chat ids
    python -m safeeye test-alert                                send a test alert on every channel
    python -m safeeye test-voice [--item helmet]                play a spoken alert on this PC
"""
from __future__ import annotations

import argparse
import sys
from datetime import date


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="safeeye", description="SafeEye AI PPE monitoring")
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="start camera workers + API (+ dashboard)")
    r.add_argument("--ui", action="store_true", help="also start the dashboard")
    r.add_argument("--no-api", action="store_true")
    r.add_argument("--camera", action="append", help="only these camera ids")
    r.add_argument("--max-seconds", type=float, default=None, help="stop after N seconds (soak tests)")
    w = sub.add_parser("worker", help="run one camera worker")
    w.add_argument("--camera", required=True)
    w.add_argument("--max-seconds", type=float, default=None, help="stop after N seconds (testing)")
    sub.add_parser("api", help="run the API server")
    sub.add_parser("check", help="show settings, model classes and cameras")
    sub.add_parser("cleanup", help="delete snapshots older than the retention period")
    sub.add_parser("telegram-chats", help="list chats that messaged your Telegram bot (to find chat ids)")
    sub.add_parser("test-alert", help="send one test alert through every configured channel")
    tv = sub.add_parser("test-voice", help="play one spoken alert on this PC's speaker")
    tv.add_argument("--item", default="helmet")
    tv.add_argument("--language", default=None)
    rp = sub.add_parser("report", help="print the daily report (default: the last full site day)")
    rp.add_argument("--day", type=date.fromisoformat, default=None, help="site day, YYYY-MM-DD")
    rp.add_argument("--send", action="store_true", help="also send it through the report channels")
    args = p.parse_args(argv)

    from .config import get_settings
    from .logging_setup import setup_logging

    settings = get_settings()
    settings.ensure_dirs()

    if args.cmd == "worker":
        from .worker import run_worker_cli
        return run_worker_cli(args.camera, args.max_seconds)

    setup_logging(args.cmd if args.cmd != "run" else "supervisor", settings.logs_dir, settings.log_level)
    if args.cmd == "run":
        from .supervisor import run_all
        return run_all(settings, with_api=not args.no_api, with_ui=args.ui, only=args.camera,
                       max_seconds=args.max_seconds)
    if args.cmd == "api":
        import uvicorn
        uvicorn.run("safeeye.api:create_app", factory=True, host=settings.api_host, port=settings.api_port)
        return 0
    if args.cmd == "cleanup":
        from .maintenance import cleanup_snapshots
        print(f"Removed {cleanup_snapshots(settings)} old snapshot folder(s)")
        return 0
    if args.cmd == "telegram-chats":
        from .notify import TelegramError, TelegramNotifier
        if not settings.telegram_token:
            print("Set SAFEEYE_TELEGRAM_TOKEN in .env first (create a bot with @BotFather).")
            return 1
        try:
            chats = TelegramNotifier(settings.telegram_token, ["-"]).recent_chats()
        except TelegramError as e:
            print(f"Telegram error: {e}")
            return 1
        if not chats:
            print("No messages yet. Send any message to your bot (or add it to a group and post there), "
                  "then run this again.")
            return 0
        for c in chats:
            print(f"  {c['id']:>16}  {c['type']:<10} {c['name']}")
        print("Put the ids in .env as SAFEEYE_TELEGRAM_CHAT_IDS (comma-separated).")
        return 0
    if args.cmd == "test-alert":
        from .notify import build_notifiers
        notifiers = build_notifiers(settings)
        if not notifiers:
            print("No alert channel is configured (see .env.example).")
            return 1
        failed = 0
        for n in notifiers:
            try:
                n.send("SafeEye: test alert", "This is a test message from SafeEye AI. Alerts are working.", None)
                print(f"  {n.name}: sent")
            except Exception as e:
                failed += 1
                print(f"  {n.name}: FAILED - {e}")
        return 1 if failed else 0
    if args.cmd == "report":
        from datetime import datetime

        from .cameras import load_cameras
        from .db import Store
        from .notify import build_notifiers
        from .report import build_daily_report, format_report_text, last_full_day
        site = load_cameras(settings.cameras_file).site
        day = args.day or last_full_day(site, datetime.now())
        subject, body = format_report_text(build_daily_report(Store(settings.database_url), site, day))
        print(f"{subject}\n\n{body}")
        if not args.send:
            return 0
        notifiers = [n for n in build_notifiers(settings) if n.name in site.report.channels]
        if not notifiers:
            print(f"\nNot sent: no configured channel in {site.report.channels} (see .env.example).")
            return 1
        failed = 0
        for n in notifiers:
            try:
                n.send(subject, body, None)
                print(f"  {n.name}: sent")
            except Exception as e:
                failed += 1
                print(f"  {n.name}: FAILED - {e}")
        return 1 if failed else 0
    if args.cmd == "test-voice":
        from .voice import VoiceAnnouncer
        lang = args.language or settings.voice_language
        announcer = VoiceAnnouncer(settings.voice_dir)
        clip = announcer.clip_for(lang, args.item)
        if announcer.player is None or clip is None:
            print(f"Cannot play: no clip in {settings.voice_dir / lang} or no speaker support. "
                  "Run: python tools/make_voice_clips.py")
            return 1
        print(f"Playing {clip} ...")
        announcer.player(clip)
        return 0
    if args.cmd == "check":
        from .cameras import load_cameras
        print(f"Model:      {settings.model_path} ({'found' if settings.model_path.exists() else 'MISSING'})")
        print(f"Data dir:   {settings.data_dir}")
        print(f"Cameras:    {settings.cameras_file}{'' if settings.cameras_file.exists() else ' (missing: using example)'}")
        print(f"Email:      {'on' if settings.email_configured else 'off'}")
        print(f"Telegram:   {'on (' + str(len(settings.telegram_chats)) + ' chat(s))' if settings.telegram_configured else 'off'}")
        print(f"Voice:      {'on' if settings.voice_enabled else 'off'} by default "
              f"(language {settings.voice_language}, clips in {settings.voice_dir})")
        print(f"Policy:     required={sorted(settings.default_required)} checked={sorted(settings.default_checked)}")
        if settings.model_path.exists():
            from ultralytics import YOLO
            from .rules import model_capabilities
            caps = model_capabilities(YOLO(str(settings.model_path)).names.values())
            can = [i for i, v in caps["items"].items() if v["positive"] or v["negative"]]
            print(f"Model sees: {', '.join(can) or 'no PPE items'}; person class: "
                  f"{'yes' if caps['has_person'] else 'NO (missing-PPE checks are off)'}")
            if caps["unknown"]:
                print(f"Unused model classes: {', '.join(caps['unknown'])}")
        cfg = load_cameras(settings.cameras_file)
        shifts = ", ".join(f"{s.name} {s.start}-{s.end}" for s in cfg.site.shifts) or "none (one 'All day' shift)"
        print(f"Alerts:     {cfg.site.alert_mode}{' (shift hours only)' if cfg.site.alerts_only_in_shifts else ''}"
              f"; shifts: {shifts}")
        rep = cfg.site.report
        print(f"Report:     {'daily at ' + rep.time + ' via ' + ', '.join(rep.channels) if rep.enabled else 'off'}")
        for c in cfg.cameras:
            mode = f" [alerts {c.alert_mode}]" if c.alert_mode else ""
            print(f"  - {c.id:<12} {'ON ' if c.enabled else 'off'} {c.name} <- {c.display_source}{mode}"
                  f"{' (zones: ' + ', '.join(z.name for z in c.zones) + ')' if c.zones else ''}")
        return 0
    return 1


if __name__ == "__main__":
    sys.exit(main())
