"""Spoken alerts, tested with a fake speaker (no audio device needed)."""
import threading
from datetime import timedelta

import numpy as np
from conftest import StubDetector, det

from safeeye.cameras import CameraConfig
from safeeye.db import utcnow
from safeeye.pipeline import MemorySink, Pipeline
from safeeye.voice import MAX_PENDING, VoiceAnnouncer


class FakeSpeaker:
    def __init__(self, block: threading.Event = None):
        self.played = []
        self.block = block

    def __call__(self, path):
        if self.block:
            self.block.wait(5)
        self.played.append(path)


def make_clips(root, lang="hi", items=("helmet", "generic")):
    for item in items:
        (root / lang).mkdir(parents=True, exist_ok=True)
        (root / lang / f"{item}.wav").write_bytes(b"RIFF")
    return root


def test_right_clip_for_language_and_item(tmp_path):
    speaker = FakeSpeaker()
    a = VoiceAnnouncer(make_clips(tmp_path), player=speaker)
    assert a.announce("cam1", None, "helmet", "hi", now_s=0)
    a.shutdown()
    assert speaker.played == [tmp_path / "hi" / "helmet.wav"]


def test_missing_clip_falls_back_to_generic_then_to_silence(tmp_path):
    speaker = FakeSpeaker()
    a = VoiceAnnouncer(make_clips(tmp_path), player=speaker)
    assert a.announce("cam1", None, "vest", "hi", now_s=0)          # no vest.wav -> generic.wav
    assert not a.announce("cam1", None, "helmet", "ta", now_s=0)    # no Tamil clips at all
    a.shutdown()
    assert speaker.played == [tmp_path / "hi" / "generic.wav"]


def test_cooldown_is_per_camera_zone_and_item(tmp_path):
    speaker = FakeSpeaker()
    a = VoiceAnnouncer(make_clips(tmp_path), cooldown_s=30, player=speaker)
    assert a.announce("cam1", "Gate", "helmet", "hi", now_s=0)
    assert not a.announce("cam1", "Gate", "helmet", "hi", now_s=29)  # same worker, too soon
    assert a.announce("cam1", "Bay", "helmet", "hi", now_s=29)       # other zone: allowed
    assert a.announce("cam1", "Gate", "helmet", "hi", now_s=31)      # cooldown over
    a.shutdown()
    assert len(speaker.played) == 3


def test_queue_is_capped_so_old_warnings_are_dropped(tmp_path):
    gate = threading.Event()
    speaker = FakeSpeaker(block=gate)
    a = VoiceAnnouncer(make_clips(tmp_path), player=speaker)
    results = [a.announce(f"cam{i}", None, "helmet", "hi", now_s=0) for i in range(MAX_PENDING + 2)]
    gate.set()
    a.shutdown()
    assert results == [True] * MAX_PENDING + [False, False]


def test_no_speaker_means_voice_off(tmp_path):
    a = VoiceAnnouncer(make_clips(tmp_path), use_default_player=False)
    assert not a.announce("cam1", None, "helmet", "hi", now_s=0)
    a.shutdown()


def test_player_error_does_not_break_the_announcer(tmp_path):
    def broken(path):
        raise RuntimeError("no audio device")

    a = VoiceAnnouncer(make_clips(tmp_path), cooldown_s=0, player=broken)
    assert a.announce("cam1", None, "helmet", "hi", now_s=0)
    a.shutdown()
    assert a._pending == 0


def test_voice_settings_zone_overrides_camera_overrides_default(settings):
    cam = CameraConfig(id="c", name="C", source=0, voice={"enabled": True, "language": "hi"}, zones=[
        {"name": "Bay", "polygon": [[0, 0], [1, 0], [1, 1]], "voice": {"enabled": False}},
        {"name": "Yard", "polygon": [[0, 0], [1, 0], [1, 1]], "voice": {"language": "mr"}},
    ])
    assert cam.voice_for(None, settings) == (True, "hi")
    assert cam.voice_for("Bay", settings) == (False, "hi")
    assert cam.voice_for("Yard", settings) == (True, "mr")
    plain = CameraConfig(id="p", name="P", source=0)
    assert plain.voice_for(None, settings) == (settings.voice_enabled, settings.voice_language)


def test_pipeline_speaks_once_per_event_only_when_enabled(settings, tmp_path):
    def run(voice):
        speaker = FakeSpeaker()
        a = VoiceAnnouncer(make_clips(tmp_path / "clips"), player=speaker)
        cam = CameraConfig(id="cam1", name="Gate", source=0, voice=voice)
        detector = StubDetector(lambda i: [det("No-Helmet", [100, 100, 150, 150], 0.8, 1)])
        p = Pipeline(cam, settings, detector, MemorySink(), save_snapshots=False, announcer=a)
        events, t0, frame = [], utcnow(), np.zeros((480, 640, 3), np.uint8)
        for i in range(30):                       # 6 s of a worker without a helmet at 5 fps
            events += p.process(frame, i / 5, t0 + timedelta(seconds=i / 5)).events
        a.shutdown()
        return events, speaker.played

    events, played = run({"enabled": True})
    assert len(events) == 1 and played == [tmp_path / "clips" / "hi" / "helmet.wav"]
    events, played = run({"enabled": False})
    assert len(events) == 1 and played == []
