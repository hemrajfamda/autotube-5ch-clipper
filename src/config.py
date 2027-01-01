"""Configuration loader for channels.json and environment variables."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

from dotenv import load_dotenv

from src.utils import REPO_ROOT

load_dotenv(REPO_ROOT / ".env", override=False)

DEFAULT_CONFIG_PATH = REPO_ROOT / "config" / "channels.json"


@dataclass
class ChannelConfig:
    id: str
    name: str
    niche: str
    language: str
    style_preset: str
    enabled: bool
    daily_generate_target: int
    daily_publish_target: int
    short_min_sec: int
    short_max_sec: int
    weekly_long_target_clips: int
    weekly_long_clip_sec: int
    privacy_status: str
    category_id: str
    refresh_token_env: str
    sources: dict[str, Any] = field(default_factory=dict)
    hashtags: list[str] = field(default_factory=list)
    hook_templates: list[str] = field(default_factory=list)
    subtitle_language: str = "en"

    @classmethod
    def from_dict(cls, ch_id: str, data: dict[str, Any]) -> "ChannelConfig":
        return cls(
            id=data.get("id", ch_id),
            name=data["name"],
            niche=data["niche"],
            language=data.get("language", "en"),
            style_preset=data.get("style_preset", "dark_focus_hud"),
            enabled=bool(data.get("enabled", True)),
            daily_generate_target=int(data.get("daily_generate_target", 10)),
            daily_publish_target=int(data.get("daily_publish_target", 3)),
            short_min_sec=int(data.get("short_min_sec", 30)),
            short_max_sec=int(data.get("short_max_sec", 55)),
            weekly_long_target_clips=int(data.get("weekly_long_target_clips", 6)),
            weekly_long_clip_sec=int(data.get("weekly_long_clip_sec", 30)),
            privacy_status=data.get("privacy_status", "public"),
            category_id=str(data.get("category_id", "24")),
            refresh_token_env=data["refresh_token_env"],
            sources=dict(data.get("sources", {})),
            hashtags=list(data.get("hashtags", [])),
            hook_templates=list(data.get("hook_templates", [])),
            subtitle_language=data.get("subtitle_language", "en"),
        )


class SystemConfig:
    """Loads and resolves channel configuration and runtime settings."""

    def __init__(self, config_path: Optional[Path] = None) -> None:
        self.config_path = Path(config_path or DEFAULT_CONFIG_PATH)
        with self.config_path.open("r", encoding="utf-8") as fh:
            raw = json.load(fh)
        self.timezone: str = raw.get("timezone", "Asia/Kolkata")
        self.publish_slots_ist: list[str] = raw.get(
            "publish_slots_ist", ["09:00", "15:00", "18:00"]
        )
        self.weekly_compile_schedule: dict[str, Any] = raw.get(
            "weekly_compile_schedule", {}
        )
        self.channels: dict[str, ChannelConfig] = {
            ch_id: ChannelConfig.from_dict(ch_id, ch_data)
            for ch_id, ch_data in raw.get("channels", {}).items()
        }

    def list_channels(self, only_enabled: bool = False) -> list[ChannelConfig]:
        items = list(self.channels.values())
        if only_enabled:
            items = [c for c in items if c.enabled]
        return items

    def get_channel(self, identifier: str) -> ChannelConfig:
        """Resolve channel by ID ('ch1'), number ('1'), or partial name ('mrbeast')."""
        key = identifier.strip().lower()
        if key in self.channels:
            return self.channels[key]
        if key.isdigit() and f"ch{key}" in self.channels:
            return self.channels[f"ch{key}"]
        for ch in self.channels.values():
            if key == ch.name.lower() or key in ch.name.lower() or key == ch.niche.lower():
                return ch
        raise KeyError(
            f"Unknown channel '{identifier}'. Valid IDs: {', '.join(self.channels.keys())}"
        )

    def resolve_channel_ids(self, identifier: str) -> list[str]:
        """Resolve 'all' or a single channel identifier into a list of channel IDs."""
        if identifier.strip().lower() == "all":
            return list(self.channels.keys())
        return [self.get_channel(identifier).id]


def get_work_dir() -> Path:
    work_dir = Path(os.getenv("WORK_DIR", str(REPO_ROOT / "work")))
    work_dir.mkdir(parents=True, exist_ok=True)
    return work_dir


def is_dry_run() -> bool:
    return os.getenv("DRY_RUN", "false").strip().lower() in ("1", "true", "yes")
