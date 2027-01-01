"""Google Sheets Auto-Sync & IST Slot Scheduler for 5-Channel Queue, Status & History.

Supports:
  - GOOGLE_SHEET_ID (or GOOGLE_SHEETS_ID): Accepts either a raw Sheet ID or a full
    https://docs.google.com/spreadsheets/d/<ID>/edit URL.
  - GOOGLE_SERVICE_ACCOUNT_JSON: Google Service Account JSON key (recommended for
    GitHub Actions; share the Sheet as Editor with the service account email).

Automatically creates and syncs 3 tabs:
  1. Queue_Schedule   — Every staged, published, or failed clip with planned IST slot
  2. Channel_Summary  — Live 5-channel dashboard (Enabled/Paused/Staged/Published/Next Slot)
  3. Source_History   — Processed source video IDs & YouTube URLs to prevent duplicates
"""

from __future__ import annotations

import json
import os
import re
from datetime import datetime, timedelta
from typing import Any, Optional

from src.config import SystemConfig
from src.state_manager import StateManager
from src.utils import IST, get_logger, now_ist, now_ist_iso, today_ist_str

logger = get_logger(__name__)

SHEET_SCOPES = ["https://www.googleapis.com/auth/spreadsheets"]

QUEUE_HEADERS = [
    "Job ID",
    "Channel ID",
    "Channel Name",
    "Niche",
    "Video Type",
    "Status",
    "Scheduled Slot (IST)",
    "Title",
    "Style Preset",
    "Duration (s)",
    "Source Video URL",
    "Source Video IDs",
    "Telegram Msg ID",
    "YouTube URL",
    "YouTube Video ID",
    "Used In Long",
    "Created At (IST)",
    "Published At (IST)",
    "Error",
]

CHANNEL_HEADERS = [
    "Channel ID",
    "Channel Name",
    "Niche",
    "Enabled",
    "Paused",
    "Style Preset",
    "Daily Gen Target",
    "Daily Pub Target",
    "Publish Slots (IST)",
    "Staged Shorts",
    "Staged Longs",
    "Published Today",
    "Total Published",
    "Next Upload Slot (IST)",
    "Updated At (IST)",
]

HISTORY_HEADERS = [
    "Source Video ID",
    "Source YouTube URL",
    "Channel ID",
    "Source Title",
    "Clips Generated",
    "Processed At (IST)",
]


def extract_sheet_id(raw_value: Optional[str] = None) -> str:
    """Extract a Google Spreadsheet ID from either a raw ID or full docs.google.com URL."""
    val = (
        raw_value
        if raw_value is not None
        else (os.getenv("GOOGLE_SHEET_ID", "").strip() or os.getenv("GOOGLE_SHEETS_ID", "").strip())
    ).strip()
    if not val:
        return ""
    match = re.search(r"/spreadsheets/d/([a-zA-Z0-9-_]+)", val)
    if match:
        return match.group(1)
    return val


def is_sheets_configured() -> bool:
    sheet_id = extract_sheet_id()
    sa_json = os.getenv("GOOGLE_SERVICE_ACCOUNT_JSON", "").strip()
    return bool(sheet_id and sa_json)


def get_sheet_url() -> str:
    sid = extract_sheet_id()
    return f"https://docs.google.com/spreadsheets/d/{sid}/edit" if sid else ""


def assign_ist_slots(
    cfg: SystemConfig,
    state: StateManager,
    now_dt: Optional[datetime] = None,
) -> dict[str, str]:
    """Map each staged SHORT item ID -> next available IST slot (09:00, 15:00, 18:00 IST)."""
    now = now_dt or now_ist()
    slots = cfg.publish_slots_ist or ["09:00", "15:00", "18:00"]
    slot_hm = []
    for s in slots:
        try:
            hh, mm = s.strip().split(":")
            slot_hm.append((int(hh), int(mm)))
        except Exception:
            continue
    if not slot_hm:
        slot_hm = [(9, 0), (15, 0), (18, 0)]

    queue = state.load_queue()
    today_str = today_ist_str()
    assigned: dict[str, str] = {}

    for ch_id, ch in cfg.channels.items():
        ch_state = queue.get("channels", {}).get(ch_id, {})
        pub_today = (
            int(ch_state.get("published_today_count", 0))
            if ch_state.get("published_today_ist") == today_str
            else 0
        )
        staged_shorts = [
            it
            for it in queue.get("items", [])
            if it.get("channel_id") == ch_id
            and it.get("status") == "staged"
            and it.get("video_type", "SHORT").upper() == "SHORT"
        ]
        staged_shorts.sort(key=lambda x: x.get("created_at_ist", ""))

        # Build candidate future slots starting today (skipping slots already used or >15m past)
        candidates: list[str] = []
        used_today_slots = pub_today
        day_offset = 0
        while len(candidates) < len(staged_shorts):
            day_date = (now + timedelta(days=day_offset)).date()
            for idx, (hh, mm) in enumerate(slot_hm):
                if day_offset == 0 and idx < used_today_slots:
                    continue
                slot_dt = datetime(day_date.year, day_date.month, day_date.day, hh, mm, tzinfo=IST)
                if day_offset == 0 and slot_dt < now - timedelta(minutes=15):
                    continue
                candidates.append(slot_dt.strftime("%Y-%m-%d %H:%M IST"))
            day_offset += 1
            if day_offset > 60:
                break

        for item, slot_str in zip(staged_shorts, candidates):
            assigned[item["id"]] = slot_str

        # Staged LONG items target next Sunday 19:00 IST
        staged_longs = [
            it
            for it in queue.get("items", [])
            if it.get("channel_id") == ch_id
            and it.get("status") == "staged"
            and it.get("video_type", "").upper() == "LONG"
        ]
        if staged_longs:
            days_until_sun = (6 - now.weekday()) % 7
            if days_until_sun == 0 and now.hour >= 19:
                days_until_sun = 7
            sun_date = (now + timedelta(days=days_until_sun)).date()
            sun_str = f"{sun_date.isoformat()} 19:00 IST"
            for item in staged_longs:
                assigned[item["id"]] = sun_str

    return assigned


def _build_sheets_service() -> Any:
    from google.oauth2 import service_account
    from googleapiclient.discovery import build

    sa_raw = os.getenv("GOOGLE_SERVICE_ACCOUNT_JSON", "").strip()
    if not sa_raw:
        raise RuntimeError(
            "GOOGLE_SERVICE_ACCOUNT_JSON is missing. Paste Service Account JSON in GitHub Secrets."
        )
    info = json.loads(sa_raw)
    creds = service_account.Credentials.from_service_account_info(info, scopes=SHEET_SCOPES)
    return build("sheets", "v4", credentials=creds, cache_discovery=False)


def _ensure_tabs(service: Any, spreadsheet_id: str, tab_names: list[str]) -> None:
    meta = service.spreadsheets().get(spreadsheetId=spreadsheet_id).execute()
    existing = {
        s.get("properties", {}).get("title", "") for s in meta.get("sheets", [])
    }
    requests_body = [
        {"addSheet": {"properties": {"title": name}}}
        for name in tab_names
        if name not in existing
    ]
    if requests_body:
        service.spreadsheets().batchUpdate(
            spreadsheetId=spreadsheet_id,
            body={"requests": requests_body},
        ).execute()


def sync_to_google_sheet(
    cfg: SystemConfig,
    state: StateManager,
) -> tuple[bool, str]:
    """Sync Queue_Schedule, Channel_Summary, and Source_History tabs to Google Sheets.

    Returns (ok, message). Non-blocking: returns (False, reason) cleanly if unconfigured.
    """
    sheet_id = extract_sheet_id()
    if not sheet_id:
        return False, "GOOGLE_SHEET_ID not set."
    if not os.getenv("GOOGLE_SERVICE_ACCOUNT_JSON", "").strip():
        return False, "GOOGLE_SERVICE_ACCOUNT_JSON not set."

    try:
        service = _build_sheets_service()
        tabs = ["Queue_Schedule", "Channel_Summary", "Source_History"]
        _ensure_tabs(service, sheet_id, tabs)

        queue = state.load_queue()
        history = state.load_history()
        slot_map = assign_ist_slots(cfg, state)
        summary = state.get_summary(list(cfg.channels.keys()))
        updated_now = now_ist_iso()

        # 1. Queue_Schedule
        q_rows: list[list[Any]] = [QUEUE_HEADERS]
        items = sorted(
            queue.get("items", []),
            key=lambda x: x.get("created_at_ist", ""),
            reverse=True,
        )
        for it in items:
            ch_id = it.get("channel_id", "")
            ch_obj = cfg.channels.get(ch_id)
            src_ids = it.get("source_video_ids") or []
            src_urls = " | ".join(f"https://www.youtube.com/watch?v={sid}" for sid in src_ids)
            q_rows.append(
                [
                    it.get("id", ""),
                    ch_id,
                    ch_obj.name if ch_obj else ch_id,
                    ch_obj.niche if ch_obj else "",
                    it.get("video_type", "SHORT"),
                    it.get("status", "staged"),
                    slot_map.get(it.get("id", ""), "Published" if it.get("status") == "published" else ""),
                    it.get("title", ""),
                    it.get("style_preset", ""),
                    it.get("duration_sec", ""),
                    src_urls,
                    ", ".join(src_ids),
                    str(it.get("telegram_message_id") or ""),
                    it.get("youtube_url") or "",
                    it.get("youtube_video_id") or "",
                    str(bool(it.get("used_in_long", False))),
                    it.get("created_at_ist") or "",
                    it.get("published_at_ist") or "",
                    (it.get("error") or "")[:300],
                ]
            )

        # 2. Channel_Summary
        ch_rows: list[list[Any]] = [CHANNEL_HEADERS]
        slots_str = ", ".join(cfg.publish_slots_ist or ["09:00", "15:00", "18:00"])
        for ch_id, ch in cfg.channels.items():
            st = summary[ch_id]
            next_slot = ""
            for it in sorted(queue.get("items", []), key=lambda x: x.get("created_at_ist", "")):
                if it.get("channel_id") == ch_id and it.get("status") == "staged":
                    next_slot = slot_map.get(it.get("id", ""), "")
                    if next_slot:
                        break
            ch_rows.append(
                [
                    ch.id,
                    ch.name,
                    ch.niche,
                    "YES" if ch.enabled else "NO",
                    "PAUSED" if st["paused"] else "ACTIVE",
                    ch.style_preset,
                    ch.daily_generate_target,
                    ch.daily_publish_target,
                    slots_str,
                    st["staged_shorts"],
                    st["staged_longs"],
                    st["published_today"],
                    st["published_total"],
                    next_slot or "None queued",
                    updated_now,
                ]
            )

        # 3. Source_History
        h_rows: list[list[Any]] = [HISTORY_HEADERS]
        sources = sorted(
            history.get("processed_sources", {}).values(),
            key=lambda x: x.get("processed_at_ist", ""),
            reverse=True,
        )
        for src in sources:
            sid = src.get("source_video_id", "")
            h_rows.append(
                [
                    sid,
                    src.get("url") or (f"https://www.youtube.com/watch?v={sid}" if sid else ""),
                    src.get("channel_id", ""),
                    src.get("title", ""),
                    src.get("clips_generated", 0),
                    src.get("processed_at_ist", ""),
                ]
            )

        tab_payloads = [
            ("Queue_Schedule", "A:S", q_rows),
            ("Channel_Summary", "A:O", ch_rows),
            ("Source_History", "A:F", h_rows),
        ]
        for tab_name, col_range, rows in tab_payloads:
            service.spreadsheets().values().clear(
                spreadsheetId=sheet_id,
                range=f"'{tab_name}'!{col_range}",
                body={},
            ).execute()
            service.spreadsheets().values().update(
                spreadsheetId=sheet_id,
                range=f"'{tab_name}'!A1",
                valueInputOption="RAW",
                body={"values": rows},
            ).execute()

        msg = f"Synced {len(q_rows) - 1} queue items across 5 channels to Google Sheet."
        logger.info(msg)
        return True, msg
    except Exception as exc:
        logger.warning("Google Sheets sync skipped/failed (pipeline unaffected): %s", exc)
        return False, str(exc)
