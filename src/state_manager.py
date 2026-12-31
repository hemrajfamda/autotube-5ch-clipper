"""Lightweight JSON state CRUD wrapper for state/queue.json & state/history.json."""

from __future__ import annotations

import json
import os
import uuid
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Optional

from src.utils import IST, REPO_ROOT, now_ist, now_ist_iso, today_ist_str

DEFAULT_QUEUE_PATH = REPO_ROOT / "state" / "queue.json"
DEFAULT_HISTORY_PATH = REPO_ROOT / "state" / "history.json"


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    with tmp_path.open("w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2, ensure_ascii=False)
        fh.write("\n")
    os.replace(tmp_path, path)


def _read_json(path: Path, default_factory: Any) -> dict[str, Any]:
    if not path.exists():
        data = default_factory()
        _atomic_write_json(path, data)
        return data
    with path.open("r", encoding="utf-8") as fh:
        return json.load(fh)


class StateManager:
    """Thread/process-safe JSON manager for queue.json and history.json."""

    def __init__(
        self,
        queue_path: Optional[Path] = None,
        history_path: Optional[Path] = None,
    ) -> None:
        self.queue_path = Path(queue_path or DEFAULT_QUEUE_PATH)
        self.history_path = Path(history_path or DEFAULT_HISTORY_PATH)

    # ------------------------------------------------------------------
    # Low-level load/save
    # ------------------------------------------------------------------
    def load_queue(self) -> dict[str, Any]:
        return _read_json(
            self.queue_path,
            lambda: {
                "version": 1,
                "updated_at_ist": now_ist_iso(),
                "telegram_pinned_message_id": None,
                "last_telegram_update_id": 0,
                "channels": {},
                "items": [],
            },
        )

    def save_queue(self, data: dict[str, Any]) -> None:
        data["updated_at_ist"] = now_ist_iso()
        _atomic_write_json(self.queue_path, data)

    def load_history(self) -> dict[str, Any]:
        return _read_json(
            self.history_path,
            lambda: {
                "version": 1,
                "updated_at_ist": now_ist_iso(),
                "processed_sources": {},
            },
        )

    def save_history(self, data: dict[str, Any]) -> None:
        data["updated_at_ist"] = now_ist_iso()
        _atomic_write_json(self.history_path, data)

    # ------------------------------------------------------------------
    # Source History (deduplication)
    # ------------------------------------------------------------------
    def is_source_processed(self, source_video_id: str) -> bool:
        history = self.load_history()
        return source_video_id in history.get("processed_sources", {})

    def mark_source_processed(
        self,
        source_video_id: str,
        channel_id: str,
        title: str,
        url: str,
        clips_generated: int = 0,
    ) -> dict[str, Any]:
        history = self.load_history()
        entry = {
            "source_video_id": source_video_id,
            "channel_id": channel_id,
            "title": title,
            "url": url,
            "clips_generated": clips_generated,
            "processed_at_ist": now_ist_iso(),
        }
        history.setdefault("processed_sources", {})[source_video_id] = entry
        self.save_history(history)
        return entry

    # ------------------------------------------------------------------
    # Channel control & counters
    # ------------------------------------------------------------------
    def _ensure_channel_state(self, queue: dict[str, Any], channel_id: str) -> dict[str, Any]:
        channels = queue.setdefault("channels", {})
        ch_state = channels.setdefault(
            channel_id,
            {
                "paused": False,
                "published_today_ist": "",
                "published_today_count": 0,
                "last_long_compiled_week": "",
            },
        )
        return ch_state

    def is_channel_paused(self, channel_id: str) -> bool:
        queue = self.load_queue()
        return bool(queue.get("channels", {}).get(channel_id, {}).get("paused", False))

    def set_channel_paused(self, channel_id: str, paused: bool) -> None:
        queue = self.load_queue()
        ch_state = self._ensure_channel_state(queue, channel_id)
        ch_state["paused"] = paused
        self.save_queue(queue)

    def get_daily_publish_count(self, channel_id: str) -> int:
        queue = self.load_queue()
        ch_state = queue.get("channels", {}).get(channel_id, {})
        if ch_state.get("published_today_ist") != today_ist_str():
            return 0
        return int(ch_state.get("published_today_count", 0))

    def increment_daily_publish_count(self, channel_id: str) -> int:
        queue = self.load_queue()
        ch_state = self._ensure_channel_state(queue, channel_id)
        today = today_ist_str()
        if ch_state.get("published_today_ist") != today:
            ch_state["published_today_ist"] = today
            ch_state["published_today_count"] = 0
        ch_state["published_today_count"] = int(ch_state["published_today_count"]) + 1
        self.save_queue(queue)
        return ch_state["published_today_count"]

    def set_last_long_compiled_week(self, channel_id: str, week_str: str) -> None:
        queue = self.load_queue()
        ch_state = self._ensure_channel_state(queue, channel_id)
        ch_state["last_long_compiled_week"] = week_str
        self.save_queue(queue)

    def get_last_telegram_update_id(self) -> int:
        queue = self.load_queue()
        return int(queue.get("last_telegram_update_id", 0))

    def set_last_telegram_update_id(self, update_id: int) -> None:
        queue = self.load_queue()
        queue["last_telegram_update_id"] = int(update_id)
        self.save_queue(queue)

    def get_pinned_message_id(self) -> Optional[int]:
        queue = self.load_queue()
        val = queue.get("telegram_pinned_message_id")
        return int(val) if val is not None else None

    def set_pinned_message_id(self, message_id: int) -> None:
        queue = self.load_queue()
        queue["telegram_pinned_message_id"] = int(message_id)
        self.save_queue(queue)

    # ------------------------------------------------------------------
    # Queue item CRUD
    # ------------------------------------------------------------------
    def enqueue_item(
        self,
        channel_id: str,
        video_type: str,
        telegram_file_id: str,
        telegram_message_id: int,
        source_video_ids: list[str],
        title: str,
        description: str,
        tags: list[str],
        duration_sec: float,
        style_preset: str,
        transcript_excerpt: str = "",
        aspect_ratio: str = "9:16",
    ) -> dict[str, Any]:
        queue = self.load_queue()
        self._ensure_channel_state(queue, channel_id)
        item = {
            "id": f"{channel_id}_{video_type.lower()}_{uuid.uuid4().hex[:10]}",
            "channel_id": channel_id,
            "video_type": video_type.upper(),  # SHORT | LONG
            "status": "staged",  # staged | published | failed
            "telegram_file_id": telegram_file_id,
            "telegram_message_id": telegram_message_id,
            "source_video_ids": source_video_ids,
            "title": title,
            "description": description,
            "tags": tags,
            "duration_sec": round(float(duration_sec), 2),
            "style_preset": style_preset,
            "aspect_ratio": aspect_ratio,
            "transcript_excerpt": transcript_excerpt[:400],
            "used_in_long": False,
            "created_at_ist": now_ist_iso(),
            "published_at_ist": None,
            "youtube_video_id": None,
            "youtube_url": None,
            "error": None,
        }
        queue.setdefault("items", []).append(item)
        self.save_queue(queue)
        return item

    def get_staged_items(
        self,
        channel_id: Optional[str] = None,
        video_type: Optional[str] = None,
    ) -> list[dict[str, Any]]:
        queue = self.load_queue()
        items = queue.get("items", [])
        results = []
        for item in items:
            if item.get("status") != "staged":
                continue
            if channel_id and item.get("channel_id") != channel_id:
                continue
            if video_type and item.get("video_type", "").upper() != video_type.upper():
                continue
            results.append(item)
        return results

    def get_next_publishable(
        self, channel_id: str, video_type: str = "SHORT"
    ) -> Optional[dict[str, Any]]:
        staged = self.get_staged_items(channel_id=channel_id, video_type=video_type)
        if not staged:
            return None
        staged.sort(key=lambda x: x.get("created_at_ist", ""))
        return staged[0]

    def mark_published(
        self, item_id: str, youtube_video_id: str, youtube_url: str
    ) -> Optional[dict[str, Any]]:
        queue = self.load_queue()
        for item in queue.get("items", []):
            if item.get("id") == item_id:
                item["status"] = "published"
                item["youtube_video_id"] = youtube_video_id
                item["youtube_url"] = youtube_url
                item["published_at_ist"] = now_ist_iso()
                item["error"] = None
                self.save_queue(queue)
                return item
        return None

    def mark_failed(self, item_id: str, error_msg: str) -> Optional[dict[str, Any]]:
        queue = self.load_queue()
        for item in queue.get("items", []):
            if item.get("id") == item_id:
                item["status"] = "failed"
                item["error"] = error_msg[:500]
                self.save_queue(queue)
                return item
        return None

    def get_weekly_pool_clips(
        self,
        channel_id: str,
        count: int = 6,
        max_age_days: int = 10,
    ) -> list[dict[str, Any]]:
        """Select unused SHORT clips from this week's pool for weekly compilation.

        Prioritizes clips not yet used in a long-form video (`used_in_long == False`)
        and prefers still-staged (un-published) clips before already-published Shorts
        so the compilation features fresh bonus moments when available.
        """
        queue = self.load_queue()
        cutoff = now_ist() - timedelta(days=max_age_days)
        candidates: list[dict[str, Any]] = []
        for item in queue.get("items", []):
            if item.get("channel_id") != channel_id:
                continue
            if item.get("video_type") != "SHORT":
                continue
            if item.get("used_in_long", False):
                continue
            if item.get("status") == "failed":
                continue
            if not item.get("telegram_file_id"):
                continue
            try:
                created_dt = datetime.fromisoformat(item["created_at_ist"])
                if created_dt.tzinfo is None:
                    created_dt = created_dt.replace(tzinfo=IST)
                if created_dt < cutoff:
                    continue
            except Exception:
                pass
            candidates.append(item)

        # Prefer staged (unused on YT) first, then oldest-to-newest
        candidates.sort(
            key=lambda x: (
                0 if x.get("status") == "staged" else 1,
                x.get("created_at_ist", ""),
            )
        )
        return candidates[:count]

    def mark_used_in_long(self, item_ids: list[str]) -> None:
        id_set = set(item_ids)
        if not id_set:
            return
        queue = self.load_queue()
        changed = False
        for item in queue.get("items", []):
            if item.get("id") in id_set:
                item["used_in_long"] = True
                changed = True
        if changed:
            self.save_queue(queue)

    # ------------------------------------------------------------------
    # Matrix-safe delta export & merge for parallel GitHub Actions jobs
    # ------------------------------------------------------------------
    @staticmethod
    def write_delta(
        delta_path: Path,
        new_items: list[dict[str, Any]],
        new_sources: list[dict[str, Any]],
        used_in_long_ids: Optional[list[str]] = None,
        long_compiled_channel_week: Optional[tuple[str, str]] = None,
    ) -> None:
        delta = {
            "new_items": new_items,
            "new_sources": new_sources,
            "used_in_long_ids": used_in_long_ids or [],
            "long_compiled_channel_week": list(long_compiled_channel_week)
            if long_compiled_channel_week
            else None,
        }
        _atomic_write_json(delta_path, delta)

    def merge_deltas(self, delta_paths: list[Path]) -> tuple[int, int]:
        """Merge parallel job deltas into queue.json and history.json without duplicates."""
        queue = self.load_queue()
        history = self.load_history()

        existing_ids = {item["id"] for item in queue.get("items", []) if "id" in item}
        existing_sources = history.setdefault("processed_sources", {})

        added_items = 0
        added_sources = 0

        for path in delta_paths:
            if not path.exists():
                continue
            with path.open("r", encoding="utf-8") as fh:
                delta = json.load(fh)

            for item in delta.get("new_items", []):
                if item.get("id") not in existing_ids:
                    self._ensure_channel_state(queue, item["channel_id"])
                    queue.setdefault("items", []).append(item)
                    existing_ids.add(item["id"])
                    added_items += 1

            for src in delta.get("new_sources", []):
                sid = src.get("source_video_id")
                if sid and sid not in existing_sources:
                    existing_sources[sid] = src
                    added_sources += 1

            used_ids = set(delta.get("used_in_long_ids", []))
            if used_ids:
                for item in queue.get("items", []):
                    if item.get("id") in used_ids:
                        item["used_in_long"] = True

            lc = delta.get("long_compiled_channel_week")
            if lc and len(lc) == 2:
                ch_state = self._ensure_channel_state(queue, lc[0])
                ch_state["last_long_compiled_week"] = lc[1]

        self.save_queue(queue)
        self.save_history(history)
        return added_items, added_sources

    def prune_old_items(self, keep_days: int = 30) -> int:
        """Keep state/queue.json lightweight by pruning old published/failed records."""
        queue = self.load_queue()
        cutoff = now_ist() - timedelta(days=keep_days)
        kept: list[dict[str, Any]] = []
        removed = 0
        for item in queue.get("items", []):
            if item.get("status") == "staged":
                kept.append(item)
                continue
            try:
                ts = datetime.fromisoformat(item.get("created_at_ist", ""))
                if ts.tzinfo is None:
                    ts = ts.replace(tzinfo=IST)
                if ts >= cutoff:
                    kept.append(item)
                else:
                    removed += 1
            except Exception:
                kept.append(item)
        if removed:
            queue["items"] = kept
            self.save_queue(queue)
        return removed

    def get_summary(self, channel_ids: list[str]) -> dict[str, dict[str, Any]]:
        queue = self.load_queue()
        items = queue.get("items", [])
        today = today_ist_str()
        summary: dict[str, dict[str, Any]] = {}
        for ch_id in channel_ids:
            ch_state = queue.get("channels", {}).get(ch_id, {})
            ch_items = [i for i in items if i.get("channel_id") == ch_id]
            staged_shorts = sum(
                1 for i in ch_items if i.get("status") == "staged" and i.get("video_type") == "SHORT"
            )
            staged_longs = sum(
                1 for i in ch_items if i.get("status") == "staged" and i.get("video_type") == "LONG"
            )
            published_total = sum(1 for i in ch_items if i.get("status") == "published")
            published_today = (
                int(ch_state.get("published_today_count", 0))
                if ch_state.get("published_today_ist") == today
                else 0
            )
            summary[ch_id] = {
                "paused": bool(ch_state.get("paused", False)),
                "staged_shorts": staged_shorts,
                "staged_longs": staged_longs,
                "published_today": published_today,
                "published_total": published_total,
                "last_long_compiled_week": ch_state.get("last_long_compiled_week") or "never",
            }
        return summary
