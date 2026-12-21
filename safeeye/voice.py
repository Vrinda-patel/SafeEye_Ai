"""Spoken alerts on site: plays a short pre-recorded clip ("Kripya helmet pehniye") on the PC speaker.

Clips live in assets/voice/<language>/<item>.wav (make them once with tools/make_voice_clips.py,
or drop in your own WAV recordings). Playback is offline and runs in a background thread,
so detection never waits for audio. It has its own cooldown per camera + zone + item, so one
worker is not told the same thing over and over.
"""
from __future__ import annotations

import logging
import platform
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Callable, Dict, Optional, Tuple

log = logging.getLogger(__name__)

Player = Callable[[Path], None]   # plays one WAV file and returns when it has finished
GENERIC = "generic"
MAX_PENDING = 2                   # never queue more than this many clips: old warnings are useless


def default_player() -> Optional[Player]:
    """winsound on Windows (built in, plays PCM WAV). None elsewhere: voice is then off."""
    if platform.system() != "Windows":
        return None
    import winsound

    def play(path: Path) -> None:
        winsound.PlaySound(str(path), winsound.SND_FILENAME | winsound.SND_NODEFAULT)
    return play


class VoiceAnnouncer:
    def __init__(self, clips_dir: Path, cooldown_s: float = 30.0, player: Optional[Player] = None,
                 use_default_player: bool = True):
        self.clips_dir = Path(clips_dir)
        self.cooldown_s = cooldown_s
        self.player = player if player is not None else (default_player() if use_default_player else None)
        self._last: Dict[Tuple, float] = {}
        self._warned: set = set()
        self._pending = 0
        self._lock = threading.Lock()
        self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="voice")  # one clip at a time
        if self.player is None:
            log.warning("Voice alerts need Windows (winsound); they are off on %s", platform.system())

    def clip_for(self, language: str, item: str) -> Optional[Path]:
        """The clip for this item, else the generic one, else None (logged once)."""
        for name in (item, GENERIC):
            path = self.clips_dir / language / f"{name}.wav"
            if path.is_file():
                return path
        key = (language, item)
        if key not in self._warned:
            self._warned.add(key)
            log.warning("No voice clip for '%s' in %s (run: python tools/make_voice_clips.py)",
                        item, self.clips_dir / language)
        return None

    def announce(self, camera_id: str, zone: Optional[str], item: str, language: str, now_s: float) -> bool:
        """Queue the clip for this violation. Returns False if on cooldown, busy or not possible."""
        if self.player is None:
            return False
        key = (camera_id, zone, item)
        with self._lock:
            last = self._last.get(key)
            if last is not None and now_s - last < self.cooldown_s:
                return False
            if self._pending >= MAX_PENDING:
                log.info("Voice busy; skipped '%s' on %s", item, camera_id)
                return False
            clip = self.clip_for(language, item)
            if clip is None:
                return False
            self._last[key] = now_s
            self._pending += 1
        self._pool.submit(self._play, clip)
        return True

    def _play(self, clip: Path) -> None:
        try:
            self.player(clip)
        except Exception as e:  # a speaker problem must never stop detection
            log.error("Could not play %s: %s", clip.name, e)
        finally:
            with self._lock:
                self._pending -= 1

    def shutdown(self, wait: bool = True) -> None:
        self._pool.shutdown(wait=wait)
