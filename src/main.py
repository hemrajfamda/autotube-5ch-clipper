"""CLI Orchestrator for AutoTube 5-Channel Automation.

Modes:
  --mode generate      Discover source videos, clip 9:16 Shorts, burn HUD/captions, stage in Telegram
  --mode compile_long  Pick 5-6 unused weekly clips, compile 16:9 ~3-min video, stage in Telegram
  --mode publish       Download 1 queued clip per channel from Telegram, publish to YouTube, delete temp
  --mode bot           Poll Telegram group commands (/status, /pause, /resume, /queue, etc.)
  --mode merge_state   Merge parallel GitHub Actions matrix delta JSONs into state/queue.json & history.json
"""

from __future__ import annotations

import argparse
import glob
import html
import sys
from pathlib import Path
from typing import Any

from src.config import ChannelConfig, SystemConfig, get_work_dir
from src.state_manager import StateManager
from src.telegram_manager import TelegramManager
from src.utils import get_logger, iso_week_ist_str, now_ist_iso, today_ist_str

logger = get_logger(__name__)


def _resolve_target_channels(cfg: SystemConfig, channel_arg: str) -> list[ChannelConfig]:
    ch_ids = cfg.resolve_channel_ids(channel_arg)
    return [cfg.get_channel(cid) for cid in ch_ids]


SHOWCASE_STYLES = ["dark_focus_hud", "depth_node_hud", "cinema_blur_split"]
CINEMATIC_5_PRESETS = [
    "neon_two_tier",
    "warm_serif_glow",
    "recap_bold_caps",
    "moody_attitude_cut",
    "clean_dialogue_cut",
]


def run_generate(
    cfg: SystemConfig,
    state: StateManager,
    tg: TelegramManager,
    channel_arg: str,
    limit_override: int | None,
    delta_out: Path | None,
    skip_transcribe: bool,
    showcase_styles: bool = False,
    preset_group: str = "",
    aspect_ratio: str = "9:16",
    fps_target: int = 30,
) -> None:
    from src.metadata_generator import generate_short_metadata
    from src.source_fetcher import SourceFetcher, temporary_cookies_file
    from src.video_editor import VideoEditor, select_highlight_segments

    work_dir = get_work_dir()
    fetcher = SourceFetcher(state, work_dir)
    editor = VideoEditor()
    new_items: list[dict[str, Any]] = []
    new_sources: list[dict[str, Any]] = []

    preset_cycle: list[str] | None = None
    pg = (preset_group or "").strip().lower()
    if pg == "cinematic_5":
        preset_cycle = list(CINEMATIC_5_PRESETS)
    elif pg == "hud_3" or showcase_styles:
        preset_cycle = list(SHOWCASE_STYLES)
    elif pg:
        preset_cycle = [pg]

    try:
        with temporary_cookies_file(work_dir) as cookie_file:
            for ch in _resolve_target_channels(cfg, channel_arg):
                if not ch.enabled or state.is_channel_paused(ch.id):
                    logger.info("[%s] Channel disabled or paused; skipping generation.", ch.id)
                    continue

                target_clips = limit_override or ch.daily_generate_target
                staged_now = len(state.get_staged_items(channel_id=ch.id, video_type="SHORT"))
                if staged_now >= target_clips * 2 and not limit_override:
                    logger.info(
                        "[%s] Already %d staged Shorts in queue; skipping extra generation.",
                        ch.id,
                        staged_now,
                    )
                    continue

                bgm_path = fetcher.fetch_background_music(ch, cookie_file=cookie_file)
                candidates = fetcher.discover_candidates(ch, cookie_file=cookie_file, max_candidates=10)
                generated_for_ch = 0

                for cand in candidates:
                    if generated_for_ch >= target_clips:
                        break
                    dl = fetcher.download_video(ch, cand, cookie_file=cookie_file)
                    if not dl:
                        continue

                    src_path = Path(dl["local_path"])
                    src_id = dl["source_video_id"]
                    src_title = dl["title"]
                    remaining = target_clips - generated_for_ch
                    clips_wanted = (
                        1
                        if (preset_cycle is not None and len(candidates) >= target_clips)
                        else min(remaining, 4)
                    )

                    try:
                        segments = select_highlight_segments(
                            src_path,
                            ch,
                            work_dir,
                            max_clips=clips_wanted,
                            skip_transcribe=skip_transcribe,
                        )
                        clips_ok = 0
                        for idx, seg in enumerate(segments):
                            if generated_for_ch >= target_clips:
                                break
                            active_style = (
                                preset_cycle[generated_for_ch % len(preset_cycle)]
                                if preset_cycle is not None
                                else ch.style_preset
                            )
                            creator_handle = (
                                dl.get("uploader_handle")
                                or dl.get("uploader")
                                or ch.name
                            )
                            meta = generate_short_metadata(
                                channel=ch,
                                source_title=src_title,
                                source_video_id=src_id,
                                transcript_text=seg.transcript_text,
                                clip_index=generated_for_ch,
                                creator_handle=creator_handle,
                            )
                            out_clip = (
                                work_dir
                                / "outputs"
                                / ch.id
                                / f"{src_id}_clip{idx + 1}_{active_style}.mp4"
                            )
                            editor.render_short_clip(
                                source_video_path=src_path,
                                segment=seg,
                                output_path=out_clip,
                                style_preset=active_style,
                                channel_label=meta.get("creator_handle") or ch.name,
                                bgm_path=bgm_path,
                                aspect_ratio=aspect_ratio,
                                fps_target=fps_target,
                                hook_banner_text=meta.get("hook_banner", ""),
                            )
                            tg_title = (
                                f"[{active_style}] {meta['title']}"
                                if preset_cycle is not None
                                else meta["title"]
                            )
                            file_id, msg_id = tg.stage_video(
                                video_path=out_clip,
                                channel_id=ch.id,
                                video_type="SHORT",
                                title=tg_title,
                                source_ids=[src_id],
                                creator_handle=meta.get("creator_handle", ""),
                                hook_banner=meta.get("hook_banner", ""),
                            )
                            item = state.enqueue_item(
                                channel_id=ch.id,
                                video_type="SHORT",
                                telegram_file_id=file_id,
                                telegram_message_id=msg_id,
                                source_video_ids=[src_id],
                                title=meta["title"],
                                description=meta["description"],
                                tags=meta["tags"],
                                duration_sec=seg.duration_sec,
                                style_preset=active_style,
                                transcript_excerpt=seg.transcript_text,
                                aspect_ratio=aspect_ratio,
                            )
                            new_items.append(item)
                            generated_for_ch += 1
                            clips_ok += 1
                            out_clip.unlink(missing_ok=True)

                        src_entry = state.mark_source_processed(
                            source_video_id=src_id,
                            channel_id=ch.id,
                            title=src_title,
                            url=dl["url"],
                            clips_generated=clips_ok,
                        )
                        new_sources.append(src_entry)
                    except Exception as exc:
                        logger.exception("[%s] Error processing %s: %s", ch.id, src_id, exc)
                        tg.send_message(
                            f"⚠️ <b>[{ch.id.upper()}] Clipping Error</b> on <code>{src_id}</code>:\n"
                            f"<code>{html.escape(str(exc)[:300])}</code>"
                        )
                    finally:
                        src_path.unlink(missing_ok=True)

                if generated_for_ch > 0:
                    tg.send_message(
                        f"✅ <b>[{ch.id.upper()} — {html.escape(ch.name)}]</b> "
                        f"Generated & staged <b>{generated_for_ch}</b> Shorts in Telegram."
                    )
                else:
                    err_txt = (
                        f"⚠️ <b>[{ch.id.upper()} — {html.escape(ch.name)}]</b> "
                        f"0 clips generated (found {len(candidates)} candidate(s) — check YouTube/yt-dlp/cookies logs)."
                    )
                    logger.error(err_txt)
                    tg.send_message(err_txt)
                    if limit_override:
                        raise RuntimeError(f"[{ch.id}] 0 clips generated despite explicit --limit {limit_override}")

        if delta_out:
            StateManager.write_delta(delta_out, new_items=new_items, new_sources=new_sources)
        else:
            from src.sheets_sync import sync_to_google_sheet

            tg.update_pinned_status()
            sync_to_google_sheet(cfg, state)
    finally:
        editor.close()


def run_compile_long(
    cfg: SystemConfig,
    state: StateManager,
    tg: TelegramManager,
    channel_arg: str,
    delta_out: Path | None,
) -> None:
    from src.long_video_compiler import LongVideoCompiler
    from src.metadata_generator import generate_long_compilation_metadata

    work_dir = get_work_dir()
    compiler = LongVideoCompiler()
    week_label = iso_week_ist_str()
    new_items: list[dict[str, Any]] = []
    used_ids: list[str] = []
    compiled_marker: tuple[str, str] | None = None

    for ch in _resolve_target_channels(cfg, channel_arg):
        if not ch.enabled or state.is_channel_paused(ch.id):
            logger.info("[%s] Channel disabled or paused; skipping weekly compilation.", ch.id)
            continue

        pool_clips = state.get_weekly_pool_clips(
            ch.id, count=ch.weekly_long_target_clips, max_age_days=14
        )
        if len(pool_clips) < 2:
            msg = (
                f"ℹ️ <b>[{ch.id.upper()}]</b> Skipping weekly compilation: "
                f"only {len(pool_clips)} unused clips available (need >= 2)."
            )
            logger.warning(msg)
            tg.send_message(msg)
            continue

        downloaded_paths: list[Path] = []
        compile_inputs: list[dict[str, Any]] = []
        try:
            for item in pool_clips:
                dl_path = work_dir / "compile_dl" / ch.id / f"{item['id']}.mp4"
                tg.download_video(
                    item["telegram_file_id"],
                    item["telegram_message_id"],
                    dl_path,
                )
                downloaded_paths.append(dl_path)
                compile_inputs.append({**item, "local_path": str(dl_path)})

            out_long = work_dir / "outputs" / ch.id / f"weekly_{ch.id}_{week_label}.mp4"
            compiled_path, chapter_segments = compiler.compile_weekly_video(
                channel=ch,
                clips=compile_inputs,
                output_path=out_long,
                work_dir=work_dir,
            )

            meta = generate_long_compilation_metadata(
                channel=ch,
                segments=chapter_segments,
                week_label=week_label,
            )
            source_ids = sorted(
                {sid for c in pool_clips for sid in c.get("source_video_ids", [])}
            )
            file_id, msg_id = tg.stage_video(
                video_path=compiled_path,
                channel_id=ch.id,
                video_type="LONG",
                title=meta["title"],
                source_ids=source_ids,
            )
            total_dur = sum(s["duration_sec"] for s in chapter_segments)
            long_item = state.enqueue_item(
                channel_id=ch.id,
                video_type="LONG",
                telegram_file_id=file_id,
                telegram_message_id=msg_id,
                source_video_ids=source_ids,
                title=meta["title"],
                description=meta["description"],
                tags=meta["tags"],
                duration_sec=total_dur,
                style_preset=ch.style_preset,
                transcript_excerpt="; ".join(meta["chapters"][:6]),
                aspect_ratio="16:9",
            )
            new_items.append(long_item)
            seg_ids = [c["id"] for c in pool_clips]
            state.mark_used_in_long(seg_ids)
            used_ids.extend(seg_ids)
            state.set_last_long_compiled_week(ch.id, week_label)
            compiled_marker = (ch.id, week_label)

            tg.send_message(
                f"🎞️ <b>[{ch.id.upper()} — {html.escape(ch.name)}]</b> Weekly 16:9 compilation staged!\n"
                f"<b>Title:</b> {html.escape(meta['title'])}\n"
                f"<b>Clips stitched:</b> {len(pool_clips)}"
            )
            compiled_path.unlink(missing_ok=True)
        except Exception as exc:
            logger.exception("[%s] Weekly compilation failed: %s", ch.id, exc)
            tg.send_message(
                f"❌ <b>[{ch.id.upper()}] Weekly Compilation Failed:</b>\n"
                f"<code>{html.escape(str(exc)[:350])}</code>"
            )
        finally:
            for p in downloaded_paths:
                p.unlink(missing_ok=True)

    if delta_out:
        StateManager.write_delta(
            delta_out,
            new_items=new_items,
            new_sources=[],
            used_in_long_ids=used_ids,
            long_compiled_channel_week=compiled_marker,
        )
    else:
        from src.sheets_sync import sync_to_google_sheet

        tg.update_pinned_status()
        sync_to_google_sheet(cfg, state)


def count_due_slots_today(
    slots_ist: list[str],
    now_dt: Any | None = None,
    grace_minutes: int = 15,
) -> int:
    """Count how many daily IST publish slots have arrived (within grace_minutes) today."""
    from datetime import datetime, timedelta
    from src.utils import IST, now_ist

    now = now_dt or now_ist()
    due = 0
    for slot_str in slots_ist or ["09:00", "15:00", "18:00"]:
        try:
            hh, mm = str(slot_str).strip().split(":")
            slot_dt = datetime(
                now.year, now.month, now.day, int(hh), int(mm), tzinfo=IST
            )
            if now >= slot_dt - timedelta(minutes=grace_minutes):
                due += 1
        except Exception:
            continue
    return due


def run_publish(
    cfg: SystemConfig,
    state: StateManager,
    tg: TelegramManager,
    channel_arg: str,
    video_type: str = "SHORT",
    force: bool = False,
    count: int = 1,
    slot_catchup: bool = False,
) -> None:
    from src.config import is_dry_run
    from src.sheets_sync import sync_to_google_sheet
    from src.youtube_uploader import YouTubeUploader

    work_dir = get_work_dir()
    uploader = YouTubeUploader()
    vtype = video_type.upper()
    batch_count = max(1, int(count or 1))

    for ch in _resolve_target_channels(cfg, channel_arg):
        if not ch.enabled or state.is_channel_paused(ch.id):
            logger.info("[%s] Channel disabled or paused; skipping publish.", ch.id)
            continue

        if not is_dry_run() and not uploader.has_credentials(ch):
            logger.info(
                "[%s] YouTube credentials (%s / YT_CLIENT_ID / YT_CLIENT_SECRET) not configured yet; keeping queue staged.",
                ch.id,
                ch.refresh_token_env,
            )
            continue

        target_for_run = batch_count
        if slot_catchup and vtype == "SHORT" and not force:
            slots_due = count_due_slots_today(cfg.publish_slots_ist)
            allowed_today = min(slots_due, ch.daily_publish_target)
            pub_today = state.get_daily_publish_count(ch.id)
            target_for_run = max(0, allowed_today - pub_today)
            if target_for_run <= 0:
                logger.info(
                    "[%s] Up to date for IST slots (%d/%d published, %d slot(s) due for %s).",
                    ch.id,
                    pub_today,
                    ch.daily_publish_target,
                    slots_due,
                    today_ist_str(),
                )
                continue

        for _ in range(target_for_run):
            if vtype == "SHORT" and not force:
                pub_today = state.get_daily_publish_count(ch.id)
                if pub_today >= ch.daily_publish_target:
                    logger.info(
                        "[%s] Daily Short limit reached (%d/%d) for %s.",
                        ch.id,
                        pub_today,
                        ch.daily_publish_target,
                        today_ist_str(),
                    )
                    break

            item = state.get_next_publishable(ch.id, video_type=vtype)
            if not item:
                logger.info("[%s] No staged %s video available to publish.", ch.id, vtype)
                break

            temp_video = work_dir / "publish_tmp" / f"{item['id']}.mp4"
            try:
                tg.download_video(
                    item["telegram_file_id"],
                    item["telegram_message_id"],
                    temp_video,
                )
                res = uploader.upload_video(
                    channel=ch,
                    video_path=temp_video,
                    title=item["title"],
                    description=item["description"],
                    tags=item.get("tags", []),
                    video_type=vtype,
                )
                state.mark_published(item["id"], res["youtube_video_id"], res["youtube_url"])
                if vtype == "SHORT":
                    state.increment_daily_publish_count(ch.id)

                src_id = (item.get("source_video_ids") or [""])[0]
                src_line = (
                    f"\n<b>Source:</b> https://www.youtube.com/watch?v={html.escape(src_id)}"
                    if src_id
                    else ""
                )
                tg.send_message(
                    f"🚀 <b>Published [{ch.id.upper()} | {vtype}]</b>\n"
                    f"<b>Title:</b> {html.escape(item['title'])}\n"
                    f"<b>Live YouTube URL:</b> {res['youtube_url']}{src_line}\n"
                    f"<b>Time (IST):</b> <code>{now_ist_iso()}</code>"
                )
            except Exception as exc:
                logger.exception("[%s] Publish failed for %s: %s", ch.id, item["id"], exc)
                state.mark_failed(item["id"], str(exc))
                tg.send_message(
                    f"❌ <b>Publish Failed [{ch.id.upper()} | {vtype}]</b>\n"
                    f"<b>Item:</b> <code>{item['id']}</code>\n"
                    f"<b>Error:</b> <code>{html.escape(str(exc)[:350])}</code>"
                )
                break
            finally:
                temp_video.unlink(missing_ok=True)

    tg.update_pinned_status()
    sync_to_google_sheet(cfg, state)


def run_bot(cfg: SystemConfig, state: StateManager, tg: TelegramManager) -> None:
    def local_cb(cmd: str, target: str) -> str:
        if cmd == "/upload_now":
            run_publish(cfg, state, tg, target, video_type="SHORT", force=True)
            return f"✅ Executed local upload_now for <code>{html.escape(target)}</code>."
        if cmd == "/compile_long":
            run_compile_long(cfg, state, tg, target, delta_out=None)
            return f"✅ Executed local compile_long for <code>{html.escape(target)}</code>."
        if cmd == "/generate":
            run_generate(cfg, state, tg, target, limit_override=2, delta_out=None, skip_transcribe=False)
            return f"✅ Executed local generate (2 clips) for <code>{html.escape(target)}</code>."
        return "Done."

    handled = tg.poll_and_handle_commands(local_action_callback=local_cb)
    logger.info("Bot polling cycle complete. Handled %d command(s).", handled)


def run_merge_state(
    cfg: SystemConfig, state: StateManager, tg: TelegramManager, pattern: str
) -> None:
    from src.sheets_sync import sync_to_google_sheet

    paths = [Path(p) for p in sorted(glob.glob(pattern, recursive=True))]
    added_items, added_sources = state.merge_deltas(paths)
    pruned = state.prune_old_items(keep_days=30)
    logger.info(
        "Merged %d delta file(s): +%d items, +%d sources, pruned %d old items.",
        len(paths),
        added_items,
        added_sources,
        pruned,
    )
    tg.update_pinned_status()
    sync_to_google_sheet(cfg, state)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="AutoTube 5-Channel Automation CLI")
    parser.add_argument(
        "--mode",
        required=True,
        choices=["generate", "compile_long", "publish", "bot", "merge_state"],
        help="Pipeline mode to execute",
    )
    parser.add_argument("--channel", default="all", help="Channel ID (ch1..ch5) or 'all'")
    parser.add_argument(
        "--video-type",
        default="SHORT",
        choices=["SHORT", "LONG"],
        help="Video type for --mode publish",
    )
    parser.add_argument("--limit", type=int, default=None, help="Override clips target for --mode generate")
    parser.add_argument("--count", type=int, default=1, help="Number of queued items to publish per channel")
    parser.add_argument(
        "--slot-catchup",
        action="store_true",
        help="Auto-catchup missed IST publish slots up to slots due so far today",
    )
    parser.add_argument("--force", action="store_true", help="Ignore daily cap on --mode publish")
    parser.add_argument("--skip-transcribe", action="store_true", help="Skip Whisper during --mode generate")
    parser.add_argument(
        "--showcase-styles",
        action="store_true",
        help="Cycle through all 3 HUD styles (dark_focus_hud, depth_node_hud, cinema_blur_split)",
    )
    parser.add_argument(
        "--preset-group",
        default="",
        help="Preset group or single preset: wishness_viral, cinema_clean_letterbox, cinematic_5, hud_3, neon_two_tier, warm_serif_glow, recap_bold_caps, moody_attitude_cut, clean_dialogue_cut",
    )
    parser.add_argument(
        "--aspect-ratio",
        default="9:16",
        choices=["9:16", "4:5"],
        help="Output vertical framing aspect ratio (9:16 or 4:5)",
    )
    parser.add_argument(
        "--fps",
        type=int,
        default=30,
        choices=[30, 60],
        help="Output video frame rate (30 or 60)",
    )
    parser.add_argument("--delta-out", type=Path, default=None, help="Write matrix state delta JSON")
    parser.add_argument(
        "--deltas",
        default="deltas/**/*.json",
        help="Glob pattern of delta files for --mode merge_state",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    cfg = SystemConfig()
    state = StateManager()
    tg = TelegramManager(state, cfg)

    if args.mode == "generate":
        run_generate(
            cfg,
            state,
            tg,
            channel_arg=args.channel,
            limit_override=args.limit,
            delta_out=args.delta_out,
            skip_transcribe=args.skip_transcribe,
            showcase_styles=args.showcase_styles,
            preset_group=args.preset_group,
            aspect_ratio=args.aspect_ratio,
            fps_target=args.fps,
        )
    elif args.mode == "compile_long":
        run_compile_long(
            cfg,
            state,
            tg,
            channel_arg=args.channel,
            delta_out=args.delta_out,
        )
    elif args.mode == "publish":
        run_publish(
            cfg,
            state,
            tg,
            channel_arg=args.channel,
            video_type=args.video_type,
            force=args.force,
            count=args.count,
            slot_catchup=args.slot_catchup,
        )
    elif args.mode == "bot":
        run_bot(cfg, state, tg)
    elif args.mode == "merge_state":
        run_merge_state(cfg, state, tg, args.deltas)

    return 0


if __name__ == "__main__":
    sys.exit(main())
