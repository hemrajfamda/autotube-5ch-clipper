"""Telegram Manager: Staging (Bot API + Telethon fallback), Alerts, and Command Handler."""

from __future__ import annotations

import asyncio
import html
import os
from pathlib import Path
from typing import Any, Callable, Optional

import requests

from src.config import SystemConfig, is_dry_run
from src.state_manager import StateManager
from src.utils import LOG_FILE, get_logger, retry_call

logger = get_logger(__name__)

BOT_API_MAX_UPLOAD_BYTES = 48 * 1024 * 1024  # 48 MB safety margin below 50 MB Bot API limit


class TelegramManager:
    """Handles Telegram video staging, on-demand downloading, alerts, and bot commands."""

    def __init__(self, state_manager: StateManager, config: SystemConfig) -> None:
        self.state = state_manager
        self.config = config
        self.bot_token = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
        self.api_id = int(os.getenv("TELEGRAM_API_ID", "0") or 0)
        self.api_hash = os.getenv("TELEGRAM_API_HASH", "").strip()
        group_raw = os.getenv("TELEGRAM_GROUP_ID", "0").strip()
        self.group_id = int(group_raw) if group_raw else 0
        self.base_url = f"https://api.telegram.org/bot{self.bot_token}"

    def is_configured(self) -> bool:
        return bool(self.bot_token and self.group_id)

    def _api_request(
        self,
        method: str,
        params: Optional[dict[str, Any]] = None,
        files: Optional[dict[str, Any]] = None,
        timeout: int = 120,
    ) -> dict[str, Any]:
        if not self.bot_token:
            raise RuntimeError("TELEGRAM_BOT_TOKEN is not set.")
        url = f"{self.base_url}/{method}"

        def _do() -> dict[str, Any]:
            resp = requests.post(url, data=params, files=files, timeout=timeout)
            data = resp.json()
            if not resp.ok or not data.get("ok"):
                raise RuntimeError(
                    f"Telegram API {method} failed ({resp.status_code}): {data.get('description', resp.text)}"
                )
            return data["result"]

        return retry_call(_do, max_attempts=3, base_delay=2.0, logger=logger)

    # ------------------------------------------------------------------
    # Messaging & Pinned Queue Summary
    # ------------------------------------------------------------------
    def send_message(
        self,
        text: str,
        parse_mode: str = "HTML",
        disable_notification: bool = False,
    ) -> Optional[int]:
        if not self.is_configured():
            logger.info("[Telegram skipped - unconfigured] %s", text)
            return None
        if is_dry_run():
            logger.info("[DRY_RUN Telegram] %s", text)
            return 0
        try:
            res = self._api_request(
                "sendMessage",
                params={
                    "chat_id": self.group_id,
                    "text": text[:4090],
                    "parse_mode": parse_mode,
                    "disable_web_page_preview": "true",
                    "disable_notification": str(disable_notification).lower(),
                },
                timeout=30,
            )
            return int(res["message_id"])
        except Exception as exc:
            logger.warning("Failed to send Telegram message: %s", exc)
            return None

    def update_pinned_status(self) -> None:
        """Post or edit a single pinned queue status dashboard message in Telegram."""
        if not self.is_configured() or is_dry_run():
            return
        lines = ["<b>📊 AutoTube 5-Channel Queue Status</b>", ""]
        summary = self.state.get_summary(list(self.config.channels.keys()))
        for ch_id, ch in self.config.channels.items():
            st = summary[ch_id]
            icon = "⏸️" if st["paused"] else "🟢"
            lines.append(
                f"{icon} <b>{html.escape(ch.id.upper())} — {html.escape(ch.name)}</b>\n"
                f"   • Staged Shorts: <code>{st['staged_shorts']}</code> | "
                f"Long: <code>{st['staged_longs']}</code> | "
                f"Today: <code>{st['published_today']}/{ch.daily_publish_target}</code>"
            )
        text = "\n".join(lines)
        pinned_id = self.state.get_pinned_message_id()
        if pinned_id:
            try:
                self._api_request(
                    "editMessageText",
                    params={
                        "chat_id": self.group_id,
                        "message_id": pinned_id,
                        "text": text[:4090],
                        "parse_mode": "HTML",
                    },
                    timeout=30,
                )
                return
            except Exception:
                pass
        new_id = self.send_message(text, disable_notification=True)
        if new_id:
            try:
                self._api_request(
                    "pinChatMessage",
                    params={
                        "chat_id": self.group_id,
                        "message_id": new_id,
                        "disable_notification": "true",
                    },
                    timeout=20,
                )
                self.state.set_pinned_message_id(new_id)
            except Exception as exc:
                logger.debug("Could not pin status message: %s", exc)

    # ------------------------------------------------------------------
    # Video Staging (Upload to Telegram Group) & On-Demand Download
    # ------------------------------------------------------------------
    def stage_video(
        self,
        video_path: Path,
        channel_id: str,
        video_type: str,
        title: str,
        source_ids: list[str],
    ) -> tuple[str, int]:
        """Upload generated video to TELEGRAM_GROUP_ID and return (file_id, message_id)."""
        if not self.is_configured():
            raise RuntimeError("Telegram credentials (TELEGRAM_BOT_TOKEN, TELEGRAM_GROUP_ID) are required.")
        if is_dry_run():
            return f"dry_run_file_{video_path.stem}", 999999

        caption = (
            f"🎬 <b>[{channel_id.upper()} | {video_type.upper()}]</b>\n"
            f"<b>Title:</b> {html.escape(title)}\n"
            f"<b>Sources:</b> <code>{html.escape(','.join(source_ids))}</code>"
        )[:1020]

        file_size = video_path.stat().st_size
        if file_size <= BOT_API_MAX_UPLOAD_BYTES:
            with video_path.open("rb") as fh:
                res = self._api_request(
                    "sendVideo",
                    params={
                        "chat_id": self.group_id,
                        "caption": caption,
                        "parse_mode": "HTML",
                        "supports_streaming": "true",
                    },
                    files={"video": (video_path.name, fh, "video/mp4")},
                    timeout=300,
                )
            video_obj = res.get("video") or res.get("document") or {}
            file_id = video_obj["file_id"]
            message_id = int(res["message_id"])
            return file_id, message_id

        # >48 MB -> Telethon MTProto fallback (handles up to 2 GB via bot token)
        return asyncio.run(self._telethon_send_video(video_path, caption))

    async def _telethon_send_video(
        self, video_path: Path, caption_html: str
    ) -> tuple[str, int]:
        if not (self.api_id and self.api_hash):
            raise RuntimeError(
                "Video exceeds 48 MB Bot API limit and TELEGRAM_API_ID/TELEGRAM_API_HASH are missing."
            )
        from telethon import TelegramClient
        from telethon.sessions import MemorySession

        client = TelegramClient(MemorySession(), self.api_id, self.api_hash)
        await client.start(bot_token=self.bot_token)
        try:
            msg = await client.send_file(
                self.group_id,
                str(video_path),
                caption=caption_html,
                parse_mode="html",
                supports_streaming=True,
            )
            return f"msg:{msg.id}", int(msg.id)
        finally:
            await client.disconnect()

    def download_video(
        self,
        telegram_file_id: str,
        telegram_message_id: int,
        dest_path: Path,
    ) -> Path:
        """Download video on demand using Bot API (<=20MB) with Telethon fallback."""
        dest_path.parent.mkdir(parents=True, exist_ok=True)
        if is_dry_run():
            dest_path.write_bytes(b"DRY_RUN_VIDEO")
            return dest_path

        if telegram_file_id and not telegram_file_id.startswith("msg:"):
            try:
                file_info = self._api_request(
                    "getFile", params={"file_id": telegram_file_id}, timeout=30
                )
                file_path = file_info["file_path"]
                dl_url = f"https://api.telegram.org/file/bot{self.bot_token}/{file_path}"
                with requests.get(dl_url, stream=True, timeout=300) as resp:
                    resp.raise_for_status()
                    with dest_path.open("wb") as out:
                        for chunk in resp.iter_content(chunk_size=1024 * 256):
                            if chunk:
                                out.write(chunk)
                return dest_path
            except Exception as exc:
                logger.info(
                    "Bot API download skipped/failed (%s); trying Telethon fallback...",
                    exc,
                )

        return asyncio.run(self._telethon_download_video(telegram_message_id, dest_path))

    async def _telethon_download_video(
        self, message_id: int, dest_path: Path
    ) -> Path:
        if not (self.api_id and self.api_hash):
            raise RuntimeError(
                "Telethon fallback requires TELEGRAM_API_ID and TELEGRAM_API_HASH."
            )
        from telethon import TelegramClient
        from telethon.sessions import MemorySession

        client = TelegramClient(MemorySession(), self.api_id, self.api_hash)
        await client.start(bot_token=self.bot_token)
        try:
            msg = await client.get_messages(self.group_id, ids=int(message_id))
            if not msg or not msg.media:
                raise RuntimeError(
                    f"Telegram message {message_id} not found or contains no media."
                )
            downloaded = await client.download_media(msg, file=str(dest_path))
            if not downloaded:
                raise RuntimeError(f"Telethon failed downloading message {message_id}.")
            return Path(downloaded)
        finally:
            await client.disconnect()

    # ------------------------------------------------------------------
    # Bot Commands Polling & Execution
    # ------------------------------------------------------------------
    def _trigger_github_workflow(
        self, workflow_file: str, inputs: dict[str, str]
    ) -> tuple[bool, str]:
        gh_token = os.getenv("GITHUB_TOKEN", "").strip()
        gh_repo = os.getenv("GITHUB_REPOSITORY", "").strip()
        if not (gh_token and gh_repo):
            return False, "GITHUB_TOKEN/GITHUB_REPOSITORY not set for workflow_dispatch."
        url = f"https://api.github.com/repos/{gh_repo}/actions/workflows/{workflow_file}/dispatches"
        resp = requests.post(
            url,
            headers={
                "Authorization": f"Bearer {gh_token}",
                "Accept": "application/vnd.github+json",
            },
            json={"ref": os.getenv("GITHUB_REF_NAME", "main"), "inputs": inputs},
            timeout=20,
        )
        if resp.status_code in (201, 204):
            return True, f"Dispatched {workflow_file} with {inputs}."
        return False, f"GitHub API error {resp.status_code}: {resp.text[:200]}"

    def poll_and_handle_commands(
        self,
        local_action_callback: Optional[Callable[[str, str], str]] = None,
    ) -> int:
        """Fetch new updates from TELEGRAM_GROUP_ID and execute bot commands."""
        if not self.is_configured():
            logger.warning("Telegram not configured; skipping bot poll.")
            return 0

        last_id = self.state.get_last_telegram_update_id()
        updates = self._api_request(
            "getUpdates",
            params={
                "offset": last_id + 1,
                "limit": 50,
                "timeout": 2,
                "allowed_updates": '["message"]',
            },
            timeout=20,
        )

        handled = 0
        max_update_id = last_id
        for upd in updates:
            uid = int(upd["update_id"])
            if uid > max_update_id:
                max_update_id = uid

            msg = upd.get("message") or {}
            chat_id = msg.get("chat", {}).get("id")
            text = (msg.get("text") or "").strip()
            if chat_id != self.group_id or not text.startswith("/"):
                continue

            parts = text.split()
            raw_cmd = parts[0].split("@")[0].lower()
            arg = parts[1] if len(parts) > 1 else ""
            reply = self._execute_command(raw_cmd, arg, local_action_callback)
            self.send_message(reply)
            handled += 1

        if max_update_id > last_id:
            self.state.set_last_telegram_update_id(max_update_id)
        return handled

    def _execute_command(
        self,
        cmd: str,
        arg: str,
        local_action_callback: Optional[Callable[[str, str], str]],
    ) -> str:
        if cmd in ("/help", "/start"):
            return (
                "<b>🤖 AutoTube 5-Channel Bot Commands</b>\n\n"
                "• <code>/status</code> — System health & channel counters\n"
                "• <code>/queue</code> — Upcoming staged Shorts & Longs\n"
                "• <code>/pause &lt;ch1..ch5|all&gt;</code> — Pause channel\n"
                "• <code>/resume &lt;ch1..ch5|all&gt;</code> — Resume channel\n"
                "• <code>/generate &lt;ch1..ch5|all&gt;</code> — Trigger clip discovery & editing\n"
                "• <code>/compile_long &lt;ch1..ch5|all&gt;</code> — Trigger weekly 16:9 compilation\n"
                "• <code>/upload_now &lt;ch1..ch5|all&gt;</code> — Publish next staged clip now\n"
                "• <code>/logs</code> — Show recent pipeline logs"
            )

        if cmd == "/status":
            summary = self.state.get_summary(list(self.config.channels.keys()))
            lines = ["<b>📡 System Status</b>"]
            for ch_id, ch in self.config.channels.items():
                st = summary[ch_id]
                state_badge = "⏸ PAUSED" if st["paused"] else "✅ ACTIVE"
                lines.append(
                    f"\n<b>{ch.id.upper()} ({html.escape(ch.name)})</b> — {state_badge}\n"
                    f"Style: <code>{ch.style_preset}</code> | "
                    f"Shorts Q: <code>{st['staged_shorts']}</code> | "
                    f"Long Q: <code>{st['staged_longs']}</code> | "
                    f"Today: <code>{st['published_today']}/{ch.daily_publish_target}</code>"
                )
            return "\n".join(lines)

        if cmd == "/queue":
            staged = self.state.get_staged_items()
            if not staged:
                return "📭 Queue is currently empty. Run <code>/generate all</code> to create clips."
            lines = [f"<b>📦 Staged Queue ({len(staged)} items)</b>"]
            for item in staged[:15]:
                lines.append(
                    f"• <code>[{item['channel_id'].upper()}][{item['video_type']}]</code> "
                    f"{html.escape(item['title'][:55])}"
                )
            if len(staged) > 15:
                lines.append(f"...and {len(staged) - 15} more items.")
            return "\n".join(lines)

        if cmd in ("/pause", "/resume"):
            if not arg:
                return f"⚠️ Usage: <code>{cmd} &lt;ch1..ch5|all&gt;</code>"
            try:
                ch_ids = self.config.resolve_channel_ids(arg)
            except KeyError as exc:
                return f"❌ {html.escape(str(exc))}"
            paused = cmd == "/pause"
            for ch_id in ch_ids:
                self.state.set_channel_paused(ch_id, paused)
            verb = "Paused ⏸" if paused else "Resumed ▶️"
            return f"✅ {verb}: <code>{', '.join(ch_ids)}</code>"

        if cmd in ("/generate", "/compile_long", "/upload_now"):
            target = arg or "all"
            try:
                self.config.resolve_channel_ids(target)
            except KeyError as exc:
                return f"❌ {html.escape(str(exc))}"

            wf_map = {
                "/generate": ("discover_and_clip.yml", {"channel": target}),
                "/compile_long": ("weekly_long_compile.yml", {"channel": target}),
                "/upload_now": ("publish_slots.yml", {"channel": target, "video_type": "SHORT"}),
            }
            wf_file, wf_inputs = wf_map[cmd]
            ok, msg = self._trigger_github_workflow(wf_file, wf_inputs)
            if ok:
                return f"🚀 Triggered <b>{wf_file}</b> for <code>{html.escape(target)}</code>."
            if local_action_callback is not None:
                return local_action_callback(cmd, target)
            return f"⚠️ Could not dispatch workflow: {html.escape(msg)}"

        if cmd == "/logs":
            if LOG_FILE.exists():
                lines = LOG_FILE.read_text(encoding="utf-8", errors="ignore").splitlines()[-25:]
                body = html.escape("\n".join(lines))
                return f"<b>🧾 Recent Logs</b>\n<pre>{body[:3500]}</pre>"
            return "ℹ️ No local log file written yet in this runner."

        return "❓ Unknown command. Send <code>/help</code> to see available commands."
