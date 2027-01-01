"""Unit and integration tests for AutoTube 5-Channel Automation."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest

from src.config import SystemConfig
from src.metadata_generator import (
    clean_source_title,
    generate_long_compilation_metadata,
    generate_short_metadata,
)
from src.state_manager import StateManager
from src.utils import run_ffmpeg


def test_channels_config_loads_all_five_channels() -> None:
    cfg = SystemConfig()
    assert len(cfg.channels) == 5
    assert cfg.get_channel("ch1").name == "MrBeast Clips"
    assert cfg.get_channel("2").name == "Indian Movies Clips"
    assert cfg.get_channel("hollywood").id == "ch3"
    assert cfg.get_channel("ch4").style_preset == "dark_focus_hud"
    assert cfg.get_channel("ch5").daily_publish_target == 3


def test_state_manager_crud_and_delta_merge(tmp_path: Path) -> None:
    q_path = tmp_path / "queue.json"
    h_path = tmp_path / "history.json"
    sm = StateManager(queue_path=q_path, history_path=h_path)

    assert not sm.is_source_processed("abc123")
    sm.mark_source_processed("abc123", "ch1", "Test Video", "https://youtu.be/abc123", 2)
    assert sm.is_source_processed("abc123")

    item1 = sm.enqueue_item(
        channel_id="ch1",
        video_type="SHORT",
        telegram_file_id="file_1",
        telegram_message_id=101,
        source_video_ids=["abc123"],
        title="Hook Title #Shorts",
        description="Desc",
        tags=["MrBeast", "Shorts"],
        duration_sec=35.0,
        style_preset="dark_focus_hud",
        transcript_excerpt="Wait until the final second!",
    )
    assert item1["status"] == "staged"
    nxt = sm.get_next_publishable("ch1", "SHORT")
    assert nxt is not None and nxt["id"] == item1["id"]

    sm.set_channel_paused("ch1", True)
    assert sm.is_channel_paused("ch1") is True
    sm.set_channel_paused("ch1", False)
    assert sm.is_channel_paused("ch1") is False

    # Test parallel matrix delta merge
    delta_file = tmp_path / "delta_ch2.json"
    delta_item = {
        "id": "ch2_short_deadbeef01",
        "channel_id": "ch2",
        "video_type": "SHORT",
        "status": "staged",
        "telegram_file_id": "file_2",
        "telegram_message_id": 202,
        "source_video_ids": ["xyz789"],
        "title": "Mass Scene #Shorts",
        "description": "Desc",
        "tags": ["IndianMovies"],
        "duration_sec": 32.0,
        "style_preset": "depth_node_hud",
        "aspect_ratio": "9:16",
        "transcript_excerpt": "Dialogue line",
        "used_in_long": False,
        "created_at_ist": "2026-12-31T10:00:00+05:30",
        "published_at_ist": None,
        "youtube_video_id": None,
        "youtube_url": None,
        "error": None,
    }
    StateManager.write_delta(
        delta_file,
        new_items=[delta_item],
        new_sources=[
            {
                "source_video_id": "xyz789",
                "channel_id": "ch2",
                "title": "Movie Scene",
                "url": "https://youtu.be/xyz789",
                "clips_generated": 1,
                "processed_at_ist": "2026-12-31T10:00:00+05:30",
            }
        ],
    )
    added_items, added_sources = sm.merge_deltas([delta_file])
    assert added_items == 1
    assert added_sources == 1
    assert sm.is_source_processed("xyz789")
    assert len(sm.get_staged_items("ch2", "SHORT")) == 1


def test_metadata_generator_short_and_long() -> None:
    cfg = SystemConfig()
    ch = cfg.get_channel("ch1")

    cleaned = clean_source_title("Surviving 100 Hours In A Bunker! [Official 4K] | Full Video")
    assert "Official" not in cleaned
    assert "Surviving 100 Hours" in cleaned

    short_meta = generate_short_metadata(
        channel=ch,
        source_title="Surviving 100 Hours In A Bunker! [Official 4K]",
        source_video_id="vid_01",
        transcript_text="Nobody expected the door to lock from the outside when the timer hit zero!",
        clip_index=0,
    )
    assert "#Shorts" in short_meta["title"]
    assert len(short_meta["title"]) <= 100
    assert "MrBeast" in short_meta["tags"]

    long_meta = generate_long_compilation_metadata(
        channel=ch,
        segments=[
            {"title": "Bunker Lockout #Shorts", "chapter_start_sec": 0, "duration_sec": 30},
            {"title": "Laser Maze Escape #Shorts", "chapter_start_sec": 32, "duration_sec": 30},
            {"title": "Final Million Prize #Shorts", "chapter_start_sec": 64, "duration_sec": 30},
        ],
        week_label="2026-W53",
    )
    assert len(long_meta["title"]) <= 100
    assert "00:00 Intro" in long_meta["description"]
    assert "00:32 #2 - Laser Maze Escape" in long_meta["description"]


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed in test env")
def test_video_editor_and_long_compiler_synthetic(tmp_path: Path) -> None:
    from src.long_video_compiler import LongVideoCompiler
    from src.video_editor import CaptionChunk, HighlightSegment, VideoEditor

    cfg = SystemConfig()
    src_mp4 = tmp_path / "synthetic_source.mp4"
    run_ffmpeg(
        [
            "-f",
            "lavfi",
            "-i",
            "testsrc=duration=6:size=1280x720:rate=30",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:duration=6",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            str(src_mp4),
        ]
    )

    seg = HighlightSegment(
        start_sec=0.0,
        end_sec=4.0,
        duration_sec=4.0,
        transcript_text="Look at this insane test highlight right now",
        captions=[CaptionChunk(0.2, 3.8, "LOOK AT THIS", "insane test highlight")],
        energy_score=0.9,
    )

    bgm_wav = tmp_path / "bgm.wav"
    run_ffmpeg(
        [
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=220:duration=4",
            "-c:a",
            "pcm_s16le",
            str(bgm_wav),
        ]
    )

    editor = VideoEditor()
    try:
        out_a = tmp_path / "short_a.mp4"
        out_b = tmp_path / "short_b.mp4"
        out_c = tmp_path / "short_c.mp4"
        editor.render_short_clip(
            src_mp4, seg, out_a, style_preset="dark_focus_hud", channel_label="CH1", bgm_path=bgm_wav
        )
        editor.render_short_clip(
            src_mp4, seg, out_b, style_preset="depth_node_hud", channel_label="CH2", bgm_path=bgm_wav
        )
        editor.render_short_clip(
            src_mp4, seg, out_c, style_preset="cinema_blur_split", channel_label="CH2", bgm_path=bgm_wav
        )
        assert out_a.exists() and out_a.stat().st_size > 10_000
        assert out_b.exists() and out_b.stat().st_size > 10_000
        assert out_c.exists() and out_c.stat().st_size > 10_000
    finally:
        editor.close()

    compiler = LongVideoCompiler()
    out_long = tmp_path / "weekly_long.mp4"
    _, chapters = compiler.compile_weekly_video(
        channel=cfg.get_channel("ch2"),
        clips=[
            {
                "local_path": str(out_a),
                "title": "Clip One #Shorts",
                "style_preset": "dark_focus_hud",
                "transcript_excerpt": "First highlight",
            },
            {
                "local_path": str(out_b),
                "title": "Clip Two #Shorts",
                "style_preset": "depth_node_hud",
                "transcript_excerpt": "Second highlight",
            },
        ],
        output_path=out_long,
        work_dir=tmp_path,
    )
    assert out_long.exists() and out_long.stat().st_size > 10_000
    assert len(chapters) == 2


def test_telegram_commands_and_dry_run_uploader(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from src.telegram_manager import TelegramManager
    from src.youtube_uploader import YouTubeUploader

    monkeypatch.setenv("DRY_RUN", "true")
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "dummy:token")
    monkeypatch.setenv("TELEGRAM_GROUP_ID", "-1001234567890")

    cfg = SystemConfig()
    sm = StateManager(tmp_path / "q.json", tmp_path / "h.json")
    tg = TelegramManager(sm, cfg)

    status_reply = tg._execute_command("/status", "", None)
    assert "CH1 (MrBeast Clips)" in status_reply

    pause_reply = tg._execute_command("/pause", "ch3", None)
    assert "Paused" in pause_reply
    assert sm.is_channel_paused("ch3") is True

    resume_reply = tg._execute_command("/resume", "ch3", None)
    assert "Resumed" in resume_reply
    assert sm.is_channel_paused("ch3") is False

    dummy_mp4 = tmp_path / "dummy.mp4"
    dummy_mp4.write_bytes(b"fake-mp4")
    uploader = YouTubeUploader()
    res = uploader.upload_video(
        channel=cfg.get_channel("ch1"),
        video_path=dummy_mp4,
        title="Dry Run Test #Shorts",
        description="Test",
        tags=["Shorts"],
        video_type="SHORT",
    )
    assert res["youtube_video_id"].startswith("DRYRUN_ch1")
    assert "youtube.com/shorts/" in res["youtube_url"]


def test_cookie_normalization_and_fallback(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from src.source_fetcher import temporary_cookies_file

    # 1. Valid Cookie-Editor JSON auto-converts cleanly
    json_cookies = json.dumps(
        [
            {
                "domain": ".youtube.com",
                "name": "PREF",
                "value": "tz=Asia.Kolkata",
                "path": "/",
                "expirationDate": 1893456000,
                "secure": True,
            }
        ]
    )
    monkeypatch.setenv("SOURCE_COOKIES_TXT", json_cookies)
    with temporary_cookies_file(tmp_path) as cpath:
        assert cpath is not None and cpath.exists()
        content = cpath.read_text(encoding="utf-8")
        assert "# Netscape HTTP Cookie File" in content
        assert ".youtube.com\tTRUE\t/\tTRUE" in content

    # 2. Invalid/garbage cookie string safely yields None instead of crashing
    monkeypatch.setenv("SOURCE_COOKIES_TXT", "not valid cookie data at all")
    with temporary_cookies_file(tmp_path) as cpath:
        assert cpath is None


