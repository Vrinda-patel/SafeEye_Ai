"""Application settings, read from environment variables and the .env file.

Every setting can be set as SAFEEYE_<NAME> (e.g. SAFEEYE_PROCESS_FPS=5).
A few older names from the prototype still work (MODEL_PATH, STREAM_CONF, SMTP_HOST, ...).
"""
from __future__ import annotations

import logging
from functools import lru_cache
from pathlib import Path
from typing import List, Optional

from pydantic import AliasChoices, Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

APP_DIR = Path(__file__).resolve().parent.parent
DEFAULT_MODEL_PATH = APP_DIR / "model" / "best.pt"

log = logging.getLogger(__name__)


def _alias(*names: str) -> AliasChoices:
    return AliasChoices(*names)


def parse_items(value: str) -> frozenset:
    return frozenset(s.strip().lower() for s in value.split(",") if s.strip())


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=APP_DIR / ".env",
        env_prefix="SAFEEYE_",
        env_ignore_empty=True,
        extra="ignore",
        populate_by_name=True,
    )

    # Paths
    data_dir: Path = APP_DIR / "data"
    database_url: Optional[str] = None
    cameras_file: Path = APP_DIR / "config" / "cameras.yaml"
    model_path: Path = Field(DEFAULT_MODEL_PATH, validation_alias=_alias("SAFEEYE_MODEL_PATH", "MODEL_PATH"))

    # Detection
    conf: float = Field(0.25, validation_alias=_alias("SAFEEYE_CONF", "STREAM_CONF"))
    iou: float = Field(0.45, validation_alias=_alias("SAFEEYE_IOU", "STREAM_IOU"))
    imgsz: int = 640
    process_fps: float = 5.0

    # Default PPE policy (cameras and zones can override it in cameras.yaml)
    required_ppe: str = Field("helmet,vest", validation_alias=_alias("SAFEEYE_REQUIRED_PPE", "REQUIRED_PPE"))
    checked_ppe: str = "helmet,vest,shoes"
    # "Missing PPE" (person seen, item not seen) is only judged for people at least this tall,
    # as a fraction of the frame height: smaller people are too far away to see a helmet.
    missing_min_person_height: float = Field(0.15, ge=0.0, le=1.0)

    # Event pipeline
    min_violation_seconds: float = 3.0   # a violation must last this long to become an event
    max_gap_seconds: float = 1.5         # short detection drop-outs are tolerated
    event_memory_seconds: float = 600.0  # the same tracked violation is not reported again within this time
    alert_cooldown_seconds: float = 120.0  # max one alert per camera + violation type in this time

    # Storage and privacy
    snapshot_retention_days: int = 30
    blur_faces: bool = False             # pixelate faces in snapshots and live previews
    live_frame_interval: float = 1.0
    camera_stale_seconds: float = 15.0

    # Services (localhost only by default: there is no login yet)
    api_host: str = "127.0.0.1"
    api_port: int = 8000
    ui_port: int = 8501
    log_level: str = "INFO"

    # Email alerts
    email_enabled: bool = True
    smtp_host: Optional[str] = Field(None, validation_alias=_alias("SAFEEYE_SMTP_HOST", "SMTP_HOST"))
    smtp_port: int = Field(587, validation_alias=_alias("SAFEEYE_SMTP_PORT", "SMTP_PORT"))
    smtp_user: Optional[str] = Field(None, validation_alias=_alias("SAFEEYE_SMTP_USER", "SMTP_USER"))
    smtp_pass: Optional[str] = Field(None, validation_alias=_alias("SAFEEYE_SMTP_PASS", "SMTP_PASS"))
    alert_from: Optional[str] = Field(None, validation_alias=_alias("SAFEEYE_ALERT_FROM", "ALERT_FROM"))
    alert_to: Optional[str] = Field(None, validation_alias=_alias("SAFEEYE_ALERT_TO", "ALERT_TO"))

    # Telegram alerts (bot token from @BotFather; chat ids from `python -m safeeye telegram-chats`)
    telegram_enabled: bool = True
    telegram_token: Optional[str] = None
    telegram_chat_ids: str = ""  # comma-separated; group chat ids are negative

    # Spoken alerts on the PC speaker (cameras and zones can override in cameras.yaml)
    voice_enabled: bool = False
    voice_language: str = Field("hi", pattern=r"^[a-z]{2,3}$")
    voice_cooldown_seconds: float = 30.0  # per camera + zone + item
    voice_dir: Path = APP_DIR / "assets" / "voice"

    @model_validator(mode="after")
    def _resolve(self) -> "Settings":
        if not self.data_dir.is_absolute():
            self.data_dir = (APP_DIR / self.data_dir).resolve()
        if not self.cameras_file.is_absolute():
            self.cameras_file = (APP_DIR / self.cameras_file).resolve()
        if not self.voice_dir.is_absolute():
            self.voice_dir = (APP_DIR / self.voice_dir).resolve()
        if not self.model_path.is_absolute():
            self.model_path = (APP_DIR / self.model_path).resolve()
        if not self.model_path.exists() and DEFAULT_MODEL_PATH.exists():
            log.warning("Model %s not found; using bundled %s", self.model_path, DEFAULT_MODEL_PATH)
            self.model_path = DEFAULT_MODEL_PATH
        if not self.database_url:
            self.database_url = f"sqlite:///{(self.data_dir / 'safeeye.db').as_posix()}"
        return self

    # Derived paths
    @property
    def snapshots_dir(self) -> Path:
        return self.data_dir / "snapshots"

    @property
    def live_dir(self) -> Path:
        return self.data_dir / "live"

    @property
    def logs_dir(self) -> Path:
        return self.data_dir / "logs"

    @property
    def default_required(self) -> frozenset:
        return parse_items(self.required_ppe)

    @property
    def default_checked(self) -> frozenset:
        return parse_items(self.checked_ppe)

    @property
    def email_configured(self) -> bool:
        return self.email_enabled and all([self.smtp_host, self.smtp_user, self.smtp_pass, self.alert_to])

    @property
    def telegram_chats(self) -> List[str]:
        return [c.strip() for c in self.telegram_chat_ids.split(",") if c.strip()]

    @property
    def telegram_configured(self) -> bool:
        return self.telegram_enabled and bool(self.telegram_token) and bool(self.telegram_chats)

    def ensure_dirs(self) -> None:
        for d in (self.data_dir, self.snapshots_dir, self.live_dir, self.logs_dir):
            d.mkdir(parents=True, exist_ok=True)


@lru_cache
def get_settings() -> Settings:
    return Settings()
