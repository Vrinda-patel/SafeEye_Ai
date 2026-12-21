"""Telegram alerts, tested against a fake Telegram server (no network)."""
import httpx
import pytest

from safeeye.cameras import CameraConfig
from safeeye.config import Settings
from safeeye.db import Store, utcnow
from safeeye.notify import (TELEGRAM_CAPTION_LIMIT, AlertDispatcher, TelegramError, TelegramNotifier,
                            build_notifiers)

TOKEN = "123456:SECRET-token-value"


class FakeTelegram:
    """Records every request; replies ok, or with an error for chats in `fail_chats`."""

    def __init__(self, fail_chats=(), updates=None):
        self.requests = []
        self.fail_chats = {str(c) for c in fail_chats}
        self.updates = updates or []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        method = request.url.path.rsplit("/", 1)[-1]
        body = request.content.decode("utf-8", "replace")
        self.requests.append((method, request.url, body))
        if method == "getUpdates":
            return httpx.Response(200, json={"ok": True, "result": self.updates})
        if any(f'"chat_id"\r\n\r\n{c}\r\n' in body or f"chat_id={c}" in body for c in self.fail_chats):
            return httpx.Response(400, json={"ok": False, "description": "Bad Request: chat not found"})
        return httpx.Response(200, json={"ok": True, "result": {}})


def notifier(fake, chats=("111", "-100222")):
    return TelegramNotifier(TOKEN, list(chats), client=httpx.Client(transport=httpx.MockTransport(fake)))


def test_photo_sent_to_every_chat_with_caption(tmp_path):
    snap = tmp_path / "snap.jpg"
    snap.write_bytes(b"\xff\xd8fake-jpeg")
    fake = FakeTelegram()
    notifier(fake).send("SafeEye: No Helmet at Gate", "Type: No Helmet\nZone: Welding bay", snap)

    assert [m for m, _, _ in fake.requests] == ["sendPhoto", "sendPhoto"]
    for (_, url, body), chat in zip(fake.requests, ["111", "-100222"]):
        assert url.path == f"/bot{TOKEN}/sendPhoto"
        assert f"\r\n\r\n{chat}\r\n" in body
        assert "No Helmet at Gate" in body and "Welding bay" in body
        assert "fake-jpeg" in body


def test_text_message_when_no_snapshot_and_long_text_is_cut():
    fake = FakeTelegram()
    notifier(fake, chats=["111"]).send("Subject", "x" * 5000, None)

    (method, _, body), = fake.requests
    assert method == "sendMessage"
    text = dict(httpx.QueryParams(body))["text"]
    assert len(text) == TELEGRAM_CAPTION_LIMIT and text.endswith("…")


def test_one_failing_chat_raises_after_trying_all_and_hides_the_token():
    fake = FakeTelegram(fail_chats=["111"])
    with pytest.raises(TelegramError) as err:
        notifier(fake).send("s", "b", None)
    assert len(fake.requests) == 2          # the second chat was still tried
    assert "chat 111" in str(err.value) and "chat not found" in str(err.value)
    assert TOKEN not in str(err.value)


def test_network_error_does_not_leak_the_token():
    def boom(request):
        raise httpx.ConnectError(f"cannot reach {request.url}")

    with pytest.raises(TelegramError) as err:
        notifier(boom, chats=["111"]).send("s", "b", None)
    assert TOKEN not in str(err.value) and "***" in str(err.value)


def test_failed_telegram_alert_is_stored_as_failed_without_token(settings):
    store = Store(settings.database_url)
    store.sync_camera("Site", CameraConfig(id="cam1", name="Gate", source=0))
    v = {"type": "No Helmet", "item": "helmet", "reason": "detected", "conf": 0.9, "box": [0, 0, 1, 1]}
    event_id = store.add_event("cam1", v, utcnow(), utcnow(), None)
    dispatcher = AlertDispatcher(store, [notifier(FakeTelegram(fail_chats=["111"]), chats=["111"])])
    assert dispatcher.dispatch(event_id, "cam1", "Gate", v, None, now_s=0.0)
    dispatcher.shutdown(wait=True)

    (alert,) = store.list_alerts(event_id)
    assert alert["channel"] == "telegram" and alert["status"] == "failed"
    assert TOKEN not in alert["error"]


def test_recent_chats_lists_private_and_group_chats():
    updates = [
        {"update_id": 1, "message": {"chat": {"id": 111, "type": "private", "first_name": "Asha"}}},
        {"update_id": 2, "message": {"chat": {"id": -100222, "type": "supergroup", "title": "Site supervisors"}}},
        {"update_id": 3, "message": {"chat": {"id": 111, "type": "private", "first_name": "Asha"}}},
    ]
    chats = notifier(FakeTelegram(updates=updates)).recent_chats()
    assert sorted((c["id"], c["name"]) for c in chats) == [(-100222, "Site supervisors"), (111, "Asha")]


def test_build_notifiers_adds_telegram_only_when_configured(tmp_path):
    base = dict(_env_file=None, data_dir=tmp_path, email_enabled=False)
    assert build_notifiers(Settings(**base)) == []
    assert build_notifiers(Settings(**base, telegram_token=TOKEN)) == []      # no chat id yet
    on = build_notifiers(Settings(**base, telegram_token=TOKEN, telegram_chat_ids=" 111, -100222 "))
    assert [n.name for n in on] == ["telegram"] and on[0].chat_ids == ["111", "-100222"]
    off = Settings(**base, telegram_token=TOKEN, telegram_chat_ids="111", telegram_enabled=False)
    assert build_notifiers(off) == []

