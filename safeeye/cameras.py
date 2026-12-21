"""Camera and zone configuration, loaded from config/cameras.yaml."""
from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import Annotated, List, Literal, Optional, Tuple, Union

import yaml
from pydantic import AfterValidator, BaseModel, Field, field_validator, model_validator

from .config import APP_DIR, Settings
from .policy import Policy, Zone
from .rules import ALL_ITEMS
from .shifts import HHMM, Shift, check_no_overlap

log = logging.getLogger(__name__)
EXAMPLE_FILE = APP_DIR / "config" / "cameras.example.yaml"

# live: phone + voice alerts. quiet: events are stored and reported, nobody is alerted.
AlertMode = Literal["live", "quiet"]


def _check_items(items: Optional[List[str]]) -> Optional[List[str]]:
    if items is None:
        return None
    items = [i.strip().lower() for i in items]
    unknown = sorted(set(items) - ALL_ITEMS)
    if unknown:
        raise ValueError(f"unknown PPE item(s) {unknown}; allowed: {sorted(ALL_ITEMS)}")
    return items


PPEList = Annotated[Optional[List[str]], AfterValidator(_check_items)]


class VoiceConfig(BaseModel):
    """Spoken alerts. Unset fields fall back to the camera, then to SAFEEYE_VOICE_* settings."""
    enabled: Optional[bool] = None
    language: Optional[str] = Field(None, pattern=r"^[a-z]{2,3}$")


class ZoneConfig(BaseModel):
    name: str
    polygon: List[List[float]] = Field(min_length=3)
    required_ppe: PPEList = None
    checked_ppe: PPEList = None
    ignore: bool = False
    voice: VoiceConfig = VoiceConfig()

    @field_validator("polygon")
    @classmethod
    def _normalized(cls, pts: List[List[float]]) -> List[List[float]]:
        for p in pts:
            if len(p) != 2 or not all(0.0 <= c <= 1.0 for c in p):
                raise ValueError("polygon points must be [x, y] with values between 0 and 1")
        return pts


class CameraConfig(BaseModel):
    id: str = Field(pattern=r"^[A-Za-z0-9_-]{1,64}$")
    name: str
    source: Union[int, str]
    enabled: bool = True
    loop: bool = False  # video files only: start again at the end (for testing)
    process_fps: Optional[float] = None
    required_ppe: PPEList = None
    checked_ppe: PPEList = None
    zones: List[ZoneConfig] = []
    voice: VoiceConfig = VoiceConfig()
    alert_mode: Optional[AlertMode] = None  # unset: the site's alert_mode

    def alert_mode_for(self, site: "SiteConfig") -> str:
        return self.alert_mode or site.alert_mode

    def voice_for(self, zone: Optional[str], settings: Settings) -> Tuple[bool, str]:
        """(enabled, language) for a violation in this zone: zone > camera > settings."""
        z = next((z.voice for z in self.zones if z.name == zone), VoiceConfig())
        enabled = next((x for x in (z.enabled, self.voice.enabled) if x is not None), settings.voice_enabled)
        language = z.language or self.voice.language or settings.voice_language
        return enabled, language

    @property
    def is_file(self) -> bool:
        return isinstance(self.source, str) and Path(self.resolved_source).is_file()

    @property
    def resolved_source(self) -> Union[int, str]:
        if isinstance(self.source, int):
            return self.source
        s = self.source.strip()
        if s.isdigit():
            return int(s)
        if "://" not in s and not Path(s).is_absolute():
            return str((APP_DIR / s).resolve())
        return s

    @property
    def display_source(self) -> str:
        """Source without passwords (RTSP URLs often contain user:pass@)."""
        return re.sub(r"//[^/@]+@", "//***@", str(self.source))

    def policy(self, settings: Settings) -> Policy:
        req = frozenset(self.required_ppe) if self.required_ppe is not None else settings.default_required
        chk = frozenset(self.checked_ppe) if self.checked_ppe is not None else settings.default_checked
        return Policy(required=req, checked=chk)

    def build_zones(self, settings: Settings) -> List[Zone]:
        base = self.policy(settings)
        zones = []
        for z in self.zones:
            policy = None
            if z.required_ppe is not None or z.checked_ppe is not None:
                policy = Policy(
                    required=frozenset(z.required_ppe) if z.required_ppe is not None else base.required,
                    checked=frozenset(z.checked_ppe) if z.checked_ppe is not None else base.checked,
                )
            zones.append(Zone(name=z.name, polygon=[tuple(p) for p in z.polygon], policy=policy, ignore=z.ignore))
        return zones


class ReportConfig(BaseModel):
    """Daily report of the last site day, sent once a day at `time` (local)."""
    enabled: bool = True
    time: str = Field("08:15", pattern=HHMM)
    channels: List[Literal["telegram", "email"]] = ["telegram", "email"]


class SiteConfig(BaseModel):
    name: str = "My site"
    alert_mode: AlertMode = "live"
    alerts_only_in_shifts: bool = False
    shifts: Annotated[List[Shift], AfterValidator(check_no_overlap)] = []
    report: ReportConfig = ReportConfig()


class CamerasFile(BaseModel):
    site: SiteConfig = SiteConfig()
    cameras: List[CameraConfig] = []

    @model_validator(mode="after")
    def _unique_ids(self) -> "CamerasFile":
        ids = [c.id for c in self.cameras]
        dupes = sorted({i for i in ids if ids.count(i) > 1})
        if dupes:
            raise ValueError(f"duplicate camera id(s): {dupes}")
        return self

    def get(self, camera_id: str) -> CameraConfig:
        for c in self.cameras:
            if c.id == camera_id:
                return c
        raise KeyError(f"camera '{camera_id}' not found in cameras file")


def load_cameras(path: Path) -> CamerasFile:
    if not path.exists():
        if EXAMPLE_FILE.exists():
            log.warning("%s not found; using %s (copy it to cameras.yaml and edit)", path, EXAMPLE_FILE)
            path = EXAMPLE_FILE
        else:
            return CamerasFile()
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    return CamerasFile.model_validate(data)
