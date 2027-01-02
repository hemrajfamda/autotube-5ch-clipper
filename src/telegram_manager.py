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
                desc = str(data.get("description", resp.text))
                if method == "editMessageText" and "message is not modified" in desc.lower():
                    return {}
                raise RuntimeError(
                    f"Telegram API {method} failed ({resp.status_code}): {desc}"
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
            icon = "⛔" if not ch.enabled else ("⏸️" if st["paused"] else "🟢")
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
        creator_handle: str = "",
        hook_banner: str = "",
    ) -> tuple[str, int]:
        """Upload generated video to TELEGRAM_GROUP_ID and return (file_id, message_id)."""
        if not self.is_configured():
            raise RuntimeError("Telegram credentials (TELEGRAM_BOT_TOKEN, TELEGRAM_GROUP_ID) are required.")
        if is_dry_run():
            return f"dry_run_file_{video_path.stem}", 999999

        src_links = "\n".join(
            f"🔗 <a href=\"https://www.youtube.com/watch?v={html.escape(sid)}\">Source Video ({html.escape(sid)})</a>"
            for sid in source_ids[:3]
        )
        credit_line = f"\n<b>Credit:</b> <code>{html.escape(creator_handle)}</code>" if creator_handle else ""
        hook_line = f"\n<b>Hook:</b> {html.escape(hook_banner)}" if hook_banner else ""
        caption = (
            f"🎬 <b>[{channel_id.upper()} | {video_type.upper()}]</b>\n"
            f"<b>Title:</b> {html.escape(title)}{hook_line}{credit_line}\n"
            f"{src_links}\n"
            f"<b>Source ID:</b> <code>{html.escape(','.join(source_ids))}</code>"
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
        from src.sheets_sync import (
            assign_ist_slots,
            extract_sheet_id,
            get_sheet_url,
            is_sheets_configured,
            sync_to_google_sheet,
        )

        if cmd in ("/help", "/start"):
            return (
                "<b>🤖 AutoTube 5-Channel Bot Commands</b>\n\n"
                "• <code>/status</code> — 5-channel health, enabled/paused &amp; counters\n"
                "• <code>/pending [ch1..ch5|all]</code> — Pending queue + IST slots &amp; source links\n"
                "• <code>/uploaded [ch1..ch5|all]</code> — Recent YouTube uploads &amp; URLs\n"
                "• <code>/schedule</code> — Daily IST schedule (08:00 Gen → 09:00 / 15:00 / 18:00 Pub)\n"
                "• <code>/verify</code> — Check Telegram, YouTube, Sheets &amp; Cookies setup\n"
                "• <code>/sheet</code> — Sync Queue/Summary/History to Google Sheet now\n"
                "• <code>/queue</code> — Upcoming staged Shorts &amp; Longs\n"
                "• <code>/pause &lt;ch1..ch5|all&gt;</code> — Pause channel\n"
                "• <code>/resume &lt;ch1..ch5|all&gt;</code> — Resume channel\n"
                "• <code>/generate &lt;ch1..ch5|all&gt;</code> — Trigger clip discovery &amp; editing\n"
                "• <code>/compile_long &lt;ch1..ch5|all&gt;</code> — Trigger weekly 16:9 compilation\n"
                "• <code>/upload_now &lt;ch1..ch5|all&gt;</code> — Publish next staged clip now\n"
                "• <code>/logs</code> — Show recent pipeline logs"
            )

        if cmd == "/status":
            summary = self.state.get_summary(list(self.config.channels.keys()))
            slot_map = assign_ist_slots(self.config, self.state)
            queue_items = self.state.load_queue().get("items", [])
            lines = ["<b>📡 System Status (5 Channels)</b>"]
            for ch_id, ch in self.config.channels.items():
                st = summary[ch_id]
                if not ch.enabled:
                    state_badge = "⛔ DISABLED (config)"
                elif st["paused"]:
                    state_badge = "⏸ PAUSED"
                else:
                    state_badge = "✅ ACTIVE"
                next_slot = next(
                    (
                        slot_map.get(i["id"], "")
                        for i in sorted(queue_items, key=lambda x: x.get("created_at_ist", ""))
                        if i.get("channel_id") == ch_id and i.get("status") == "staged"
                    ),
                    "None",
                )
                lines.append(
                    f"\n<b>{ch.id.upper()} ({html.escape(ch.name)})</b> — {state_badge}\n"
                    f"Style: <code>{ch.style_preset}</code> | "
                    f"Pending Shorts: <code>{st['staged_shorts']}</code> | "
                    f"Long: <code>{st['staged_longs']}</code> | "
                    f"Today: <code>{st['published_today']}/{ch.daily_publish_target}</code> | "
                    f"Next: <code>{html.escape(next_slot or 'None')}</code>"
                )
            return "\n".join(lines)

        if cmd in ("/queue", "/pending"):
            ch_filter: Optional[str] = None
            if arg and arg.lower() != "all":
                try:
                    ch_filter = self.config.get_channel(arg).id
                except KeyError as exc:
                    return f"❌ {html.escape(str(exc))}"
            staged = self.state.get_staged_items(channel_id=ch_filter)
            if not staged:
                return "📭 Pending queue is empty. Run <code>/generate ch2</code> to create clips."
            slot_map = assign_ist_slots(self.config, self.state)
            staged.sort(key=lambda x: x.get("created_at_ist", ""))
            lines = [f"<b>📦 Pending Scheduled Queue ({len(staged)} items)</b>"]
            for item in staged[:12]:
                slot_txt = slot_map.get(item.get("id", ""), "Queued")
                src_id = (item.get("source_video_ids") or [""])[0]
                src_part = (
                    f" | <a href=\"https://www.youtube.com/watch?v={html.escape(src_id)}\">Source</a>"
                    if src_id
                    else ""
                )
                lines.append(
                    f"• <code>[{item['channel_id'].upper()}][{item['video_type']}]</code> "
                    f"<code>{html.escape(slot_txt)}</code>{src_part}\n"
                    f"  {html.escape(item['title'][:65])}"
                )
            if len(staged) > 12:
                lines.append(f"...and {len(staged) - 12} more pending items.")
            return "\n".join(lines)

        if cmd == "/uploaded":
            ch_filter = None
            if arg and arg.lower() != "all":
                try:
                    ch_filter = self.config.get_channel(arg).id
                except KeyError as exc:
                    return f"❌ {html.escape(str(exc))}"
            items = self.state.load_queue().get("items", [])
            pub = [
                i
                for i in items
                if i.get("status") == "published"
                and (not ch_filter or i.get("channel_id") == ch_filter)
            ]
            pub.sort(key=lambda x: x.get("published_at_ist") or "", reverse=True)
            if not pub:
                return "ℹ️ No published YouTube videos recorded yet."
            lines = [f"<b>🚀 Recent YouTube Uploads ({len(pub)} total)</b>"]
            for it in pub[:10]:
                url = html.escape(it.get("youtube_url") or "")
                lines.append(
                    f"• <code>[{it['channel_id'].upper()}][{it['video_type']}]</code> "
                    f"{html.escape(it.get('title', '')[:48])}\n"
                    f"  🔗 {url} (<code>{html.escape((it.get('published_at_ist') or '')[:16])}</code>)"
                )
            return "\n".join(lines)

        if cmd == "/schedule":
            slots = ", ".join(self.config.publish_slots_ist or ["09:00", "15:00", "18:00"])
            lines = [
                "<b>🗓️ Automated Daily IST Schedule</b>",
                "• <b>08:00 AM IST</b> (<code>25 2 * * * UTC</code> + trigger) — Generate <b>10 clips/channel</b> &amp; stage in Telegram",
                f"• <b>Publish Slots (IST):</b> <code>{html.escape(slots)}</code> (<b>3 Shorts/day</b> + auto catch-up if slot missed)",
                "• <b>Sunday 05:00 PM IST</b> — Compile weekly 16:9 Long-Form (~3m)",
                "• <b>Sunday 07:00 PM IST</b> — Publish weekly Long-Form to YouTube",
                "",
                "<b>Channel Readiness:</b>",
            ]
            summary = self.state.get_summary(list(self.config.channels.keys()))
            for ch_id, ch in self.config.channels.items():
                st = summary[ch_id]
                status_str = "🟢 Active" if (ch.enabled and not st["paused"]) else ("⏸ Paused" if ch.enabled else "⛔ Disabled")
                lines.append(
                    f"• <code>{ch.id.upper()}</code> ({html.escape(ch.name)}): {status_str} | "
                    f"Pending <code>{st['staged_shorts']}</code>"
                )
            return "\n".join(lines)

        if cmd == "/verify":
            tg_ok = self.is_configured()
            yt_client_ok = bool(os.getenv("YT_CLIENT_ID", "").strip() and os.getenv("YT_CLIENT_SECRET", "").strip())
            cookies_ok = bool(os.getenv("SOURCE_COOKIES_TXT", "").strip())
            sheet_id = extract_sheet_id()
            sa_ok = bool(os.getenv("GOOGLE_SERVICE_ACCOUNT_JSON", "").strip())
            lines = [
                "<b>🔍 System Credentials &amp; Readiness Verification</b>",
                f"• Telegram Bot + Group: {'✅ Set' if tg_ok else '❌ Missing'}",
                f"• Source Cookies (yt-dlp): {'✅ Set' if cookies_ok else '⚠️ Optional / Empty'}",
                f"• YouTube OAuth Client (<code>YT_CLIENT_ID</code>/<code>SECRET</code>): {'✅ Set' if yt_client_ok else '❌ Missing'}",
                f"• Google Sheet ID (<code>GOOGLE_SHEET_ID</code>): {'✅ Set' if sheet_id else '❌ Missing'}",
                f"• Google Sheet SA JSON (<code>GOOGLE_SERVICE_ACCOUNT_JSON</code>): {'✅ Set' if sa_ok else '❌ Missing'}",
                "",
                "<b>Per-Channel YouTube Refresh Tokens:</b>",
            ]
            for ch_id, ch in self.config.channels.items():
                tok_ok = bool(os.getenv(ch.refresh_token_env, "").strip())
                en_txt = "Enabled" if ch.enabled else "Disabled"
                lines.append(
                    f"• <code>{ch.id.upper()}</code> ({html.escape(ch.name)}, {en_txt}): "
                    f"<code>{ch.refresh_token_env}</code> → {'✅ Set' if tok_ok else '❌ Missing'}"
                )
            if is_sheets_configured():
                lines.append(f"\n📊 <a href=\"{html.escape(get_sheet_url())}\">Open Connected Google Sheet</a>")
            return "\n".join(lines)

        if cmd == "/sheet":
            ok, msg = sync_to_google_sheet(self.config, self.state)
            sheet_url = get_sheet_url()
            if ok:
                link_line = f"\n🔗 <a href=\"{html.escape(sheet_url)}\">Open Google Sheet</a>" if sheet_url else ""
                return f"✅ <b>Google Sheet Synced</b>\n{html.escape(msg)}{link_line}"
            return (
                f"⚠️ <b>Google Sheet Sync Not Active</b>\n"
                f"<code>{html.escape(msg)}</code>\n"
                f"Add GitHub Secrets: <code>GOOGLE_SHEET_ID</code> and <code>GOOGLE_SERVICE_ACCOUNT_JSON</code>."
            )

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
            sync_to_google_sheet(self.config, self.state)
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
