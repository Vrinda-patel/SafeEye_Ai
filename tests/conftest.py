import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from safeeye.config import Settings  # noqa: E402


@pytest.fixture
def settings(tmp_path) -> Settings:
    """Isolated settings: temp data dir, no .env file, no email."""
    return Settings(_env_file=None, data_dir=tmp_path / "data", cameras_file=tmp_path / "cameras.yaml",
                    email_enabled=False, min_violation_seconds=3.0, max_gap_seconds=1.5,
                    event_memory_seconds=600.0, alert_cooldown_seconds=120.0, process_fps=5.0)


class StubDetector:
    """Returns scripted detections; `script(i)` gives the detections for call number i."""

    def __init__(self, script):
        self.script = script
        self.calls = 0

    def detect(self, frame):
        out = self.script(self.calls)
        self.calls += 1
        return out


class FakeNotifier:
    name = "fake"

    def __init__(self, fail=False):
        self.sent = []
        self.fail = fail

    def send(self, subject, body, attachment):
        if self.fail:
            raise RuntimeError("smtp down")
        self.sent.append((subject, attachment))


def det(label, box, conf=0.9, track_id=None):
    return {"label": label.lower(), "box": box, "conf": conf, "track_id": track_id}
