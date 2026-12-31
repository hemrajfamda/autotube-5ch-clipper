"""Weekly 16:9 (~3 min) Long-Form Compilation Engine.

Selects 5-6 unused clips from the channel's weekly pool, builds #1..#N intro cards,
normalizes/reframes clips to 1920x1080 16:9, generates local FFmpeg whoosh transitions,
stitches seamlessly with xfade + acrossfade, applies loudnorm, and burns in captions.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageFont

from src.config import ChannelConfig
from src.utils import find_font_path, get_logger, probe_media_info, run_ffmpeg

logger = get_logger(__name__)

LONG_W = 1920
LONG_H = 1080
LONG_FPS = 30
INTRO_CARD_SEC = 2.0
XFADE_SEC = 0.45


def _generate_intro_card(
    index_num: int,
    segment_title: str,
    channel_name: str,
    out_mp4: Path,
    duration_sec: float = INTRO_CARD_SEC,
) -> Path:
    """Create a sleek 1920x1080 #N segment intro card video with silent 48kHz stereo audio."""
    img_path = out_mp4.with_suffix(".png")
    img = Image.new("RGB", (LONG_W, LONG_H), (10, 10, 14))
    draw = ImageDraw.Draw(img)

    # Subtle geometric accent bars
    draw.rectangle([(120, 440), (140, 660)], fill=(235, 38, 38))
    draw.rectangle([(120, 720), (1800, 724)], fill=(45, 45, 58))

    bold_font = find_font_path(bold=True)
    reg_font = find_font_path(bold=False) or bold_font
    if bold_font:
        f_num = ImageFont.truetype(bold_font, 150)
        f_title = ImageFont.truetype(bold_font, 54)
        f_sub = ImageFont.truetype(reg_font or bold_font, 32)
    else:
        f_num = f_title = f_sub = ImageFont.load_default()

    draw.text((175, 425), f"#{index_num}", font=f_num, fill=(255, 255, 255))
    clean_t = segment_title.replace("#Shorts", "").strip()[:58]
    draw.text((430, 495), clean_t, font=f_title, fill=(240, 240, 245))
    draw.text(
        (175, 760),
        f"{channel_name.upper()}  //  WEEKLY TOP MOMENTS",
        font=f_sub,
        fill=(180, 180, 195),
    )
    img.save(img_path)

    run_ffmpeg(
        [
            "-loop",
            "1",
            "-t",
            f"{duration_sec:.2f}",
            "-i",
            str(img_path),
            "-f",
            "lavfi",
            "-t",
            f"{duration_sec:.2f}",
            "-i",
            "anullsrc=channel_layout=stereo:sample_rate=48000",
            "-vf",
            f"fps={LONG_FPS},format=yuv420p",
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-crf",
            "20",
            "-c:a",
            "aac",
            "-b:a",
            "192k",
            "-shortest",
            str(out_mp4),
        ]
    )
    img_path.unlink(missing_ok=True)
    return out_mp4


def _generate_whoosh_audio(out_wav: Path, duration_sec: float = 0.6) -> Path:
    """Synthesize a clean whoosh transition SFX locally using FFmpeg filters (zero external assets)."""
    run_ffmpeg(
        [
            "-f",
            "lavfi",
            "-i",
            f"anoisesrc=d={duration_sec:.2f}:c=pink:r=48000:a=0.4",
            "-af",
            (
                "bandpass=f=900:width_type=h:w=700,"
                f"afade=t=in:st=0:d={duration_sec * 0.4:.2f},"
                f"afade=t=out:st={duration_sec * 0.4:.2f}:d={duration_sec * 0.6:.2f},"
                "volume=0.8"
            ),
            "-ac",
            "2",
            str(out_wav),
        ]
    )
    return out_wav


def _escape_drawtext(text: str) -> str:
    return (
        text.replace("\\", "\\\\")
        .replace(":", "\\:")
        .replace("'", "\\'")
        .replace("%", "\\%")
    )


def _prepare_segment_16x9(
    src_clip: Path,
    out_mp4: Path,
    index_num: int,
    style_preset: str,
    target_duration_sec: float,
    caption_excerpt: str,
) -> float:
    """Normalize a staged clip into a crisp 1920x1080 16:9 segment with #N badge and caption."""
    info = probe_media_info(src_clip)
    clip_dur = min(float(target_duration_sec), max(5.0, float(info["duration"])))

    font_path = find_font_path(bold=True)
    font_opt = f":fontfile='{font_path}'" if font_path else ""
    badge_text = _escape_drawtext(f"#{index_num}")
    excerpt_line = _escape_drawtext((caption_excerpt or "")[:64])

    badge_filter = (
        f"drawbox=x=48:y=42:w=110:h=64:color=red@0.88:t=fill,"
        f"drawtext=text='{badge_text}'{font_opt}:fontcolor=white:fontsize=38:x=76:y=56"
    )
    caption_filter = ""
    if excerpt_line:
        caption_filter = (
            f",drawbox=x=260:y=950:w=1400:h=86:color=black@0.65:t=fill,"
            f"drawtext=text='{excerpt_line}'{font_opt}:fontcolor=white:fontsize=34:"
            "x=(w-text_w)/2:y=976"
        )

    # If the clip was Depth Node HUD (16:9 embedded inside 1080x1920 at y=656, h=608),
    # extract the clean 16:9 frame directly and scale to 1920x1080!
    if (
        style_preset == "depth_node_hud"
        and info["width"] == 1080
        and info["height"] == 1920
    ):
        vf = (
            f"crop=1080:608:0:656,scale={LONG_W}:{LONG_H}:flags=lanczos,"
            f"{badge_filter}{caption_filter},fps={LONG_FPS},format=yuv420p"
        )
    elif info["height"] > info["width"]:
        # Vertical 9:16 clip -> blurred cinematic 16:9 backdrop + sharp centered foreground
        vf = (
            f"split[bg][fg];"
            f"[bg]scale={LONG_W}:{LONG_H}:force_original_aspect_ratio=increase,"
            f"crop={LONG_W}:{LONG_H},boxblur=24:6,eq=brightness=-0.18[bgb];"
            f"[fg]scale=-2:{LONG_H}:force_original_aspect_ratio=decrease[fgs];"
            f"[bgb][fgs]overlay=(W-w)/2:(H-h)/2,"
            f"{badge_filter}{caption_filter},fps={LONG_FPS},format=yuv420p"
        )
    else:
        vf = (
            f"scale={LONG_W}:{LONG_H}:force_original_aspect_ratio=decrease,"
            f"pad={LONG_W}:{LONG_H}:(ow-iw)/2:(oh-ih)/2:black,"
            f"{badge_filter}{caption_filter},fps={LONG_FPS},format=yuv420p"
        )

    args = ["-t", f"{clip_dur:.2f}", "-i", str(src_clip)]
    if info["has_audio"]:
        args.extend(
            [
                "-filter_complex",
                f"[0:v]{vf}[vout]",
                "-map",
                "[vout]",
                "-map",
                "0:a:0",
                "-af",
                "aresample=48000,aformat=channel_layouts=stereo,loudnorm=I=-14:TP=-1.5:LRA=11",
            ]
        )
    else:
        args.extend(
            [
                "-f",
                "lavfi",
                "-t",
                f"{clip_dur:.2f}",
                "-i",
                "anullsrc=channel_layout=stereo:sample_rate=48000",
                "-filter_complex",
                f"[0:v]{vf}[vout]",
                "-map",
                "[vout]",
                "-map",
                "1:a:0",
            ]
        )

    args.extend(
        [
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-crf",
            "20",
            "-c:a",
            "aac",
            "-b:a",
            "192k",
            "-shortest",
            str(out_mp4),
        ]
    )
    run_ffmpeg(args)
    return float(probe_media_info(out_mp4)["duration"])


class LongVideoCompiler:
    """Builds ~2.5-3.5 min 16:9 weekly compilation videos from 5-6 pool clips."""

    def compile_weekly_video(
        self,
        channel: ChannelConfig,
        clips: list[dict[str, Any]],
        output_path: Path,
        work_dir: Path,
    ) -> tuple[Path, list[dict[str, Any]]]:
        """Compile clips into a single 1920x1080 video and return (path, chapter_segments)."""
        if not clips:
            raise ValueError("Cannot compile long-form video with zero clips.")

        output_path.parent.mkdir(parents=True, exist_ok=True)
        comp_dir = work_dir / f"compile_{channel.id}"
        comp_dir.mkdir(parents=True, exist_ok=True)

        whoosh_wav = _generate_whoosh_audio(comp_dir / "whoosh.wav", duration_sec=0.55)

        timeline_parts: list[tuple[Path, float]] = []
        chapter_segments: list[dict[str, Any]] = []
        cursor_sec = 0.0

        for idx, clip_meta in enumerate(clips, start=1):
            local_clip = Path(clip_meta["local_path"])
            intro_mp4 = comp_dir / f"part_{idx:02d}_intro.mp4"
            seg_mp4 = comp_dir / f"part_{idx:02d}_seg.mp4"

            _generate_intro_card(
                index_num=idx,
                segment_title=clip_meta.get("title", f"Highlight #{idx}"),
                channel_name=channel.name,
                out_mp4=intro_mp4,
                duration_sec=INTRO_CARD_SEC,
            )

            # Mix whoosh onto the start of the intro card
            intro_with_sfx = comp_dir / f"part_{idx:02d}_intro_sfx.mp4"
            run_ffmpeg(
                [
                    "-i",
                    str(intro_mp4),
                    "-i",
                    str(whoosh_wav),
                    "-filter_complex",
                    "[0:a][1:a]amix=inputs=2:duration=first:dropout_transition=0[aout]",
                    "-map",
                    "0:v",
                    "-map",
                    "[aout]",
                    "-c:v",
                    "copy",
                    "-c:a",
                    "aac",
                    "-b:a",
                    "192k",
                    str(intro_with_sfx),
                ]
            )

            seg_dur = _prepare_segment_16x9(
                src_clip=local_clip,
                out_mp4=seg_mp4,
                index_num=idx,
                style_preset=clip_meta.get("style_preset", channel.style_preset),
                target_duration_sec=float(channel.weekly_long_clip_sec),
                caption_excerpt=clip_meta.get("transcript_excerpt", ""),
            )

            # Record chapter timestamp (accounting for xfade overlap)
            chapter_segments.append(
                {
                    "title": clip_meta.get("title", f"Highlight #{idx}"),
                    "transcript_excerpt": clip_meta.get("transcript_excerpt", ""),
                    "chapter_start_sec": max(0.0, cursor_sec),
                    "duration_sec": seg_dur,
                }
            )

            timeline_parts.append((intro_with_sfx, INTRO_CARD_SEC))
            cursor_sec += INTRO_CARD_SEC - XFADE_SEC
            timeline_parts.append((seg_mp4, seg_dur))
            cursor_sec += seg_dur - XFADE_SEC

        # Stitch all timeline parts with xfade + acrossfade + final loudnorm
        if len(timeline_parts) == 1:
            run_ffmpeg(["-i", str(timeline_parts[0][0]), "-c", "copy", str(output_path)])
            return output_path, chapter_segments

        cmd_args: list[str] = []
        for part_path, _ in timeline_parts:
            cmd_args.extend(["-i", str(part_path)])

        filter_lines: list[str] = []
        v_cur = "[0:v]"
        a_cur = "[0:a]"
        running_dur = timeline_parts[0][1]

        for i in range(1, len(timeline_parts)):
            offset = max(0.1, running_dur - XFADE_SEC)
            v_next = f"[v{i}]"
            a_next = f"[a{i}]"
            filter_lines.append(
                f"{v_cur}[{i}:v]xfade=transition=fade:duration={XFADE_SEC:.2f}:offset={offset:.2f}{v_next}"
            )
            filter_lines.append(
                f"{a_cur}[{i}:a]acrossfade=d={XFADE_SEC:.2f}:c1=tri:c2=tri{a_next}"
            )
            v_cur = v_next
            a_cur = a_next
            running_dur = offset + timeline_parts[i][1]

        filter_lines.append(f"{a_cur}loudnorm=I=-14:TP=-1.5:LRA=11[afinal]")

        cmd_args.extend(
            [
                "-filter_complex",
                ";".join(filter_lines),
                "-map",
                v_cur,
                "-map",
                "[afinal]",
                "-c:v",
                "libx264",
                "-preset",
                "veryfast",
                "-crf",
                "20",
                "-pix_fmt",
                "yuv420p",
                "-c:a",
                "aac",
                "-b:a",
                "192k",
                "-movflags",
                "+faststart",
                str(output_path),
            ]
        )
        run_ffmpeg(cmd_args, timeout=1200)
        logger.info("Compiled weekly long-form video -> %s (%.1fs)", output_path, running_dur)
        return output_path, chapter_segments
