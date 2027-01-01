"""100% Local Short-Form Editing Engine (FFmpeg + OpenCV + MediaPipe + faster-whisper).

Supports three selectable HUD/caption presets per channel:
- Style A (`dark_focus_hud`): 9:16 face-tracked vertical reframe, dark vignette,
  subtle animated dust particles, white "FOCUS" viewfinder tracking box with
  scanline/glow, and two-tier captions (bold red hero line + white supporting line).
- Style B (`depth_node_hud`): 16:9 clip centered on 9:16 black canvas, thin red
  face/head corner brackets with dashed node lines & live (x, y) coordinates,
  and bold red/white mixed editorial kinetic typography.
- Style C (`cinema_blur_split`): Blurred atmospheric 9:16 cinema backdrop with sharp
  centered 3:2 face-tracked frame, warm gold trim, progress bar, and gold/white captions.
"""

from __future__ import annotations

import math
import os
import re
import subprocess
import wave
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, Optional

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from src.config import ChannelConfig
from src.utils import (
    find_devanagari_font_path,
    find_font_path,
    get_logger,
    probe_media_info,
    run_ffmpeg,
)

logger = get_logger(__name__)

OUT_W = 1080
OUT_H = 1920
OUT_FPS = 30


@dataclass
class CaptionChunk:
    start: float
    end: float
    hero_text: str
    support_text: str


@dataclass
class HighlightSegment:
    start_sec: float
    end_sec: float
    duration_sec: float
    transcript_text: str
    captions: list[CaptionChunk]
    energy_score: float


# ----------------------------------------------------------------------
# Local Whisper Transcription (Cached Model)
# ----------------------------------------------------------------------
@lru_cache(maxsize=2)
def _get_whisper_model(model_size: str) -> Any:
    from faster_whisper import WhisperModel

    logger.info("Loading local faster-whisper model '%s' (CPU int8)...", model_size)
    return WhisperModel(model_size, device="cpu", compute_type="int8")


def transcribe_audio_local(
    wav_path: Path,
    language: str = "en",
    model_size: Optional[str] = None,
) -> list[dict[str, Any]]:
    """Transcribe 16kHz mono WAV locally via faster-whisper using a float32 NumPy buffer."""
    size = model_size or os.getenv("WHISPER_MODEL", "tiny")
    model = _get_whisper_model(size)
    lang_arg = None if language in ("auto", "", None) else language

    with wave.open(str(wav_path), "rb") as wf:
        raw_frames = wf.readframes(wf.getnframes())
    audio_f32 = np.frombuffer(raw_frames, dtype=np.int16).astype(np.float32) / 32768.0
    if audio_f32.size == 0:
        return []

    segments_gen, _ = model.transcribe(
        audio_f32,
        language=lang_arg,
        beam_size=1,
        vad_filter=True,
        word_timestamps=True,
    )
    results: list[dict[str, Any]] = []
    for seg in segments_gen:
        words = []
        if seg.words:
            for w in seg.words:
                words.append(
                    {
                        "start": float(w.start),
                        "end": float(w.end),
                        "word": (w.word or "").strip(),
                    }
                )
        results.append(
            {
                "start": float(seg.start),
                "end": float(seg.end),
                "text": (seg.text or "").strip(),
                "words": words,
            }
        )
    return results


# ----------------------------------------------------------------------
# Audio Energy & Highlight Segment Selection
# ----------------------------------------------------------------------
def extract_wav_16k(video_path: Path, wav_path: Path) -> None:
    """Extract mono 16kHz PCM WAV for fast Whisper + RMS analysis."""
    run_ffmpeg(
        [
            "-i",
            str(video_path),
            "-vn",
            "-ac",
            "1",
            "-ar",
            "16000",
            "-acodec",
            "pcm_s16le",
            str(wav_path),
        ]
    )


def compute_rms_per_second(wav_path: Path) -> np.ndarray:
    """Compute per-second normalized RMS audio energy from a 16kHz mono WAV."""
    with wave.open(str(wav_path), "rb") as wf:
        rate = wf.getframerate()
        n_frames = wf.getnframes()
        raw = wf.readframes(n_frames)
    samples = np.frombuffer(raw, dtype=np.int16).astype(np.float32)
    if samples.size == 0 or rate <= 0:
        return np.zeros(1, dtype=np.float32)
    n_secs = max(1, int(len(samples) // rate))
    trimmed = samples[: n_secs * rate].reshape(n_secs, rate)
    rms = np.sqrt(np.mean(trimmed ** 2, axis=1))
    max_val = float(np.max(rms)) if rms.size else 1.0
    if max_val > 0:
        rms = rms / max_val
    return rms


def _build_caption_chunks(
    whisper_segments: list[dict[str, Any]],
    win_start: float,
    win_end: float,
) -> tuple[str, list[CaptionChunk]]:
    """Build relative-timed two-tier CaptionChunks inside [win_start, win_end]."""
    chunks: list[CaptionChunk] = []
    full_texts: list[str] = []

    for seg in whisper_segments:
        if seg["end"] <= win_start or seg["start"] >= win_end:
            continue
        text = seg["text"].strip()
        if not text:
            continue
        full_texts.append(text)
        words = seg.get("words") or []
        if words:
            # Group into crisp 3-5 word chunks
            group: list[dict[str, Any]] = []
            for w in words:
                if w["end"] <= win_start or w["start"] >= win_end:
                    continue
                if w["word"]:
                    group.append(w)
                if len(group) >= 4:
                    c_start = max(0.0, group[0]["start"] - win_start)
                    c_end = max(c_start + 0.35, min(win_end - win_start, group[-1]["end"] - win_start))
                    tokens = [g["word"] for g in group]
                    hero = " ".join(tokens[:2]).upper()
                    support = " ".join(tokens[2:])
                    chunks.append(CaptionChunk(c_start, c_end, hero, support))
                    group = []
            if group:
                c_start = max(0.0, group[0]["start"] - win_start)
                c_end = max(c_start + 0.35, min(win_end - win_start, group[-1]["end"] - win_start))
                tokens = [g["word"] for g in group]
                hero = " ".join(tokens[:2]).upper()
                support = " ".join(tokens[2:])
                chunks.append(CaptionChunk(c_start, c_end, hero, support))
        else:
            c_start = max(0.0, seg["start"] - win_start)
            c_end = max(c_start + 0.5, min(win_end - win_start, seg["end"] - win_start))
            tokens = text.split()
            split_idx = max(1, min(3, len(tokens) // 2 or 1))
            hero = " ".join(tokens[:split_idx]).upper()
            support = " ".join(tokens[split_idx:])
            chunks.append(CaptionChunk(c_start, c_end, hero, support))

    return " ".join(full_texts).strip(), chunks


def select_highlight_segments(
    video_path: Path,
    channel: ChannelConfig,
    work_dir: Path,
    max_clips: int = 5,
    skip_transcribe: bool = False,
) -> list[HighlightSegment]:
    """Identify top non-overlapping 30-55s high-energy/dialogue segments."""
    info = probe_media_info(video_path)
    total_dur = float(info["duration"])
    target_len = float(min(channel.short_max_sec, max(channel.short_min_sec, 42)))

    if total_dur < channel.short_min_sec:
        logger.warning("Source video %.1fs shorter than min_sec %d.", total_dur, channel.short_min_sec)
        return []

    wav_path = work_dir / f"{video_path.stem}_16k.wav"
    whisper_segments: list[dict[str, Any]] = []

    if info["has_audio"]:
        extract_wav_16k(video_path, wav_path)
        rms = compute_rms_per_second(wav_path)
        if not skip_transcribe:
            try:
                whisper_segments = transcribe_audio_local(wav_path, language=channel.language)
            except Exception as exc:
                logger.warning("Whisper transcription failed (%s); falling back to RMS-only.", exc)
    else:
        rms = np.ones(max(1, int(total_dur)), dtype=np.float32) * 0.5

    n_secs = int(total_dur)
    win_len = int(min(target_len, total_dur))
    step = max(5, win_len // 3)

    # Precompute speech density per second
    speech_density = np.zeros(max(1, n_secs + 1), dtype=np.float32)
    for seg in whisper_segments:
        s_idx = max(0, int(seg["start"]))
        e_idx = min(n_secs, int(math.ceil(seg["end"])))
        speech_density[s_idx:e_idx] = 1.0

    scored_windows: list[tuple[float, float, float]] = []
    # Skip first 5s intro where possible if video is long enough
    start_offset = 5 if total_dur > win_len + 15 else 0
    for s in range(start_offset, max(start_offset + 1, n_secs - win_len + 1), step):
        e = min(total_dur, float(s + win_len))
        rms_slice = rms[s : min(len(rms), int(e))]
        avg_energy = float(np.mean(rms_slice)) if rms_slice.size else 0.3
        peak_energy = float(np.max(rms_slice)) if rms_slice.size else 0.3
        speech_ratio = float(np.mean(speech_density[s : min(len(speech_density), int(e))]))
        score = 0.45 * avg_energy + 0.25 * peak_energy + 0.30 * speech_ratio
        scored_windows.append((score, float(s), float(e)))

    scored_windows.sort(key=lambda x: x[0], reverse=True)

    selected: list[HighlightSegment] = []
    for score, s, e in scored_windows:
        if len(selected) >= max_clips:
            break
        # Avoid overlapping with already picked segments
        overlaps = any(not (e <= ex.start_sec + 3.0 or s >= ex.end_sec - 3.0) for ex in selected)
        if overlaps:
            continue

        transcript_text, chunks = _build_caption_chunks(whisper_segments, s, e)
        selected.append(
            HighlightSegment(
                start_sec=s,
                end_sec=e,
                duration_sec=e - s,
                transcript_text=transcript_text,
                captions=chunks,
                energy_score=score,
            )
        )

    try:
        wav_path.unlink(missing_ok=True)
    except OSError:
        pass

    selected.sort(key=lambda x: x.start_sec)
    return selected


# ----------------------------------------------------------------------
# Resilient Face / Head Tracker (MediaPipe + OpenCV Haar Fallback)
# ----------------------------------------------------------------------
class FaceHeadTracker:
    """Smooth face/head tracker using MediaPipe FaceDetection with OpenCV Haar fallback."""

    def __init__(self) -> None:
        self._mp_detector = None
        self._haar = None
        self._backend = "none"

        try:
            import mediapipe as mp

            if hasattr(mp, "solutions") and hasattr(mp.solutions, "face_detection"):
                self._mp_detector = mp.solutions.face_detection.FaceDetection(
                    model_selection=1, min_detection_confidence=0.45
                )
                self._backend = "mediapipe"
        except Exception as exc:
            logger.debug("MediaPipe solutions unavailable (%s); using OpenCV Haar.", exc)

        if self._mp_detector is None:
            haar_candidates = [
                os.path.join(getattr(cv2.data, "haarcascades", ""), "haarcascade_frontalface_default.xml"),
                "/usr/share/opencv4/haarcascades/haarcascade_frontalface_default.xml",
            ]
            for cascade_path in haar_candidates:
                if cascade_path and os.path.exists(cascade_path):
                    self._haar = cv2.CascadeClassifier(cascade_path)
                    self._backend = "opencv_haar"
                    break

        logger.info("FaceHeadTracker initialized with backend=%s", self._backend)

    def detect_primary_face(
        self, frame_bgr: np.ndarray
    ) -> Optional[tuple[int, int, int, int]]:
        """Return (x, y, w, h) of the most prominent face in pixel coordinates."""
        h, w = frame_bgr.shape[:2]

        if self._mp_detector is not None:
            rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            res = self._mp_detector.process(rgb)
            if res.detections:
                best_box = None
                best_area = 0
                for det in res.detections:
                    bbox = det.location_data.relative_bounding_box
                    bx = max(0, int(bbox.xmin * w))
                    by = max(0, int(bbox.ymin * h))
                    bw = max(1, int(bbox.width * w))
                    bh = max(1, int(bbox.height * h))
                    area = bw * bh
                    if area > best_area:
                        best_area = area
                        best_box = (bx, by, min(w - bx, bw), min(h - by, bh))
                return best_box

        if self._haar is not None:
            scale = 0.5 if w > 800 else 1.0
            small = cv2.resize(frame_bgr, (0, 0), fx=scale, fy=scale) if scale != 1.0 else frame_bgr
            gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
            faces = self._haar.detectMultiScale(
                gray, scaleFactor=1.15, minNeighbors=4, minSize=(28, 28)
            )
            if len(faces) > 0:
                fx, fy, fw, fh = max(faces, key=lambda r: int(r[2]) * int(r[3]))
                inv = 1.0 / scale
                return (
                    int(fx * inv),
                    int(fy * inv),
                    int(fw * inv),
                    int(fh * inv),
                )
        return None

    def close(self) -> None:
        if self._mp_detector is not None:
            try:
                self._mp_detector.close()
            except Exception:
                pass


# ----------------------------------------------------------------------
# Visual Overlay & Typography Renderers
# ----------------------------------------------------------------------
class CaptionRenderer:
    """Cached Pillow RGBA caption rasterizer for crisp burned-in typography."""

    _DEVA_RE = re.compile(r"[\u0900-\u097F]")

    def __init__(self) -> None:
        bold_font = find_font_path(bold=True)
        reg_font = find_font_path(bold=False) or bold_font
        deva_font = find_devanagari_font_path() or bold_font
        if bold_font:
            self.font_hero = ImageFont.truetype(bold_font, 60)
            self.font_support = ImageFont.truetype(reg_font or bold_font, 40)
            self.font_hud = ImageFont.truetype(bold_font, 24)
        else:
            self.font_hero = ImageFont.load_default()
            self.font_support = ImageFont.load_default()
            self.font_hud = ImageFont.load_default()

        if deva_font:
            self.font_deva_hero = ImageFont.truetype(deva_font, 56)
            self.font_deva_support = ImageFont.truetype(deva_font, 40)
        else:
            self.font_deva_hero = self.font_hero
            self.font_deva_support = self.font_support
        self._cache: dict[tuple[str, str, str], np.ndarray] = {}

    def _pick_font(self, text: str, hero: bool) -> Any:
        if self._DEVA_RE.search(text or ""):
            return self.font_deva_hero if hero else self.font_deva_support
        return self.font_hero if hero else self.font_support

    def render_caption_patch(
        self, hero: str, support: str, style: str
    ) -> np.ndarray:
        """Render a (H, 1080, 4) BGRA overlay patch for the caption box."""
        key = (hero, support, style)
        if key in self._cache:
            return self._cache[key]

        patch_w, patch_h = OUT_W, 300
        img = Image.new("RGBA", (patch_w, patch_h), (0, 0, 0, 0))
        draw = ImageDraw.Draw(img)

        def draw_centered_text(
            text: str, y_pos: int, font: Any, fill: tuple[int, int, int, int]
        ) -> None:
            if not text:
                return
            bbox = draw.textbbox((0, 0), text, font=font)
            tw = bbox[2] - bbox[0]
            # Auto-wrap if wider than 940px
            if tw > 940 and " " in text:
                words = text.split()
                mid = len(words) // 2
                lines = [" ".join(words[:mid]), " ".join(words[mid:])]
            else:
                lines = [text]

            cur_y = y_pos
            for line in lines:
                lb = draw.textbbox((0, 0), line, font=font)
                lw = lb[2] - lb[0]
                lh = lb[3] - lb[1]
                x = (patch_w - lw) // 2
                # Crisp stroke + drop shadow
                draw.text((x + 3, cur_y + 4), line, font=font, fill=(0, 0, 0, 215))
                draw.text(
                    (x, cur_y),
                    line,
                    font=font,
                    fill=fill,
                    stroke_width=3,
                    stroke_fill=(0, 0, 0, 245),
                )
                cur_y += lh + 10

        f_hero = self._pick_font(hero, hero=True)
        f_supp = self._pick_font(support, hero=False)

        if style == "dark_focus_hud":
            # Hero: bold RED uppercase; Support: smaller crisp WHITE
            draw_centered_text(hero[:38], 20, f_hero, (255, 42, 42, 255))
            draw_centered_text(support[:52], 120, f_supp, (245, 245, 245, 255))
        elif style == "cinema_blur_split":
            # Hero: warm cinematic GOLD; Support: clean WHITE
            draw_centered_text(hero[:38], 20, f_hero, (255, 216, 77, 255))
            draw_centered_text(support[:52], 120, f_supp, (250, 250, 250, 255))
        else:
            # depth_node_hud: bold RED/WHITE mixed editorial kinetic typography
            draw_centered_text(hero[:38], 20, f_hero, (255, 255, 255, 255))
            draw_centered_text(support[:52], 120, f_supp, (255, 48, 48, 255))

        rgba = np.array(img)
        bgra = cv2.cvtColor(rgba, cv2.COLOR_RGBA2BGRA)
        if len(self._cache) < 256:
            self._cache[key] = bgra
        return bgra


def _alpha_composite_bgra(
    canvas_bgr: np.ndarray, patch_bgra: np.ndarray, y_offset: int
) -> None:
    """In-place fast alpha blend of a full-width BGRA patch onto canvas_bgr."""
    ph, pw = patch_bgra.shape[:2]
    y1 = max(0, y_offset)
    y2 = min(canvas_bgr.shape[0], y_offset + ph)
    if y2 <= y1:
        return
    src = patch_bgra[: y2 - y1, : canvas_bgr.shape[1]]
    alpha = src[:, :, 3:4].astype(np.float32) / 255.0
    dst = canvas_bgr[y1:y2, : pw].astype(np.float32)
    blended = src[:, :, :3].astype(np.float32) * alpha + dst * (1.0 - alpha)
    canvas_bgr[y1:y2, : pw] = blended.astype(np.uint8)


def _create_vignette_mask(w: int, h: int, strength: float = 0.65) -> np.ndarray:
    """Precompute radial vignette multiplier (h, w, 1) float32."""
    xs = np.linspace(-1.0, 1.0, w, dtype=np.float32)
    ys = np.linspace(-1.0, 1.0, h, dtype=np.float32)
    xv, yv = np.meshgrid(xs, ys)
    dist = np.sqrt(xv ** 2 + yv ** 2)
    mask = 1.0 - strength * np.clip((dist - 0.35) / 1.05, 0.0, 1.0) ** 1.6
    return mask[:, :, None]


def _draw_corner_brackets(
    img: np.ndarray,
    x1: int,
    y1: int,
    x2: int,
    y2: int,
    color: tuple[int, int, int],
    thickness: int = 3,
    corner_len: int = 24,
) -> None:
    cl = max(8, min(corner_len, (x2 - x1) // 3, (y2 - y1) // 3))
    # Top-left
    cv2.line(img, (x1, y1), (x1 + cl, y1), color, thickness, cv2.LINE_AA)
    cv2.line(img, (x1, y1), (x1, y1 + cl), color, thickness, cv2.LINE_AA)
    # Top-right
    cv2.line(img, (x2, y1), (x2 - cl, y1), color, thickness, cv2.LINE_AA)
    cv2.line(img, (x2, y1), (x2, y1 + cl), color, thickness, cv2.LINE_AA)
    # Bottom-left
    cv2.line(img, (x1, y2), (x1 + cl, y2), color, thickness, cv2.LINE_AA)
    cv2.line(img, (x1, y2), (x1, y2 - cl), color, thickness, cv2.LINE_AA)
    # Bottom-right
    cv2.line(img, (x2, y2), (x2 - cl, y2), color, thickness, cv2.LINE_AA)
    cv2.line(img, (x2, y2), (x2, y2 - cl), color, thickness, cv2.LINE_AA)


def _draw_dashed_line(
    img: np.ndarray,
    pt1: tuple[int, int],
    pt2: tuple[int, int],
    color: tuple[int, int, int],
    thickness: int = 1,
    dash_len: int = 10,
) -> None:
    x1, y1 = pt1
    x2, y2 = pt2
    dist = math.hypot(x2 - x1, y2 - y1)
    if dist < 2:
        return
    steps = max(1, int(dist // dash_len))
    for i in range(0, steps, 2):
        t1 = i / steps
        t2 = min(1.0, (i + 1) / steps)
        p1 = (int(x1 + (x2 - x1) * t1), int(y1 + (y2 - y1) * t1))
        p2 = (int(x1 + (x2 - x1) * t2), int(y1 + (y2 - y1) * t2))
        cv2.line(img, p1, p2, color, thickness, cv2.LINE_AA)


class VideoEditor:
    """Renders 9:16 stylized short clips from a source video segment."""

    def __init__(self) -> None:
        self.tracker = FaceHeadTracker()
        self.caption_renderer = CaptionRenderer()
        self.vignette = _create_vignette_mask(OUT_W, OUT_H, strength=0.68)

    def close(self) -> None:
        self.tracker.close()

    def _find_active_caption(
        self, captions: list[CaptionChunk], t_rel: float
    ) -> Optional[CaptionChunk]:
        for c in captions:
            if c.start <= t_rel <= c.end:
                return c
        return None

    def render_short_clip(
        self,
        source_video_path: Path,
        segment: HighlightSegment,
        output_path: Path,
        style_preset: str = "dark_focus_hud",
        channel_label: str = "AUTO",
        bgm_path: Optional[Path] = None,
        bgm_volume: float = 0.13,
    ) -> Path:
        """Cut, reframe, track face/head, render HUD & captions, and mux normalized audio (+ optional BGM)."""
        output_path.parent.mkdir(parents=True, exist_ok=True)
        temp_segment = output_path.with_name(f"{output_path.stem}_raw_seg.mp4")
        temp_video_only = output_path.with_name(f"{output_path.stem}_hud.mp4")

        # 1. Fast accurate cut + normalize fps to 30fps via FFmpeg
        run_ffmpeg(
            [
                "-ss",
                f"{segment.start_sec:.2f}",
                "-t",
                f"{segment.duration_sec:.2f}",
                "-i",
                str(source_video_path),
                "-r",
                str(OUT_FPS),
                "-c:v",
                "libx264",
                "-preset",
                "veryfast",
                "-crf",
                "18",
                "-c:a",
                "aac",
                "-ar",
                "48000",
                "-ac",
                "2",
                str(temp_segment),
            ]
        )

        cap = cv2.VideoCapture(str(temp_segment))
        if not cap.isOpened():
            raise RuntimeError(f"Failed to open extracted segment {temp_segment}")

        src_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        src_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = float(cap.get(cv2.CAP_PROP_FPS) or OUT_FPS)
        total_frames = max(1, int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or (segment.duration_sec * fps)))

        # Open FFmpeg rawvideo stdin pipe for crisp H.264 output
        ffmpeg_cmd = [
            "ffmpeg",
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "rawvideo",
            "-vcodec",
            "rawvideo",
            "-pix_fmt",
            "bgr24",
            "-s",
            f"{OUT_W}x{OUT_H}",
            "-r",
            f"{OUT_FPS}",
            "-i",
            "-",
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-crf",
            "21",
            "-pix_fmt",
            "yuv420p",
            str(temp_video_only),
        ]
        writer_proc = subprocess.Popen(
            ffmpeg_cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE
        )

        # Deterministic dust particles for Style A
        rng = np.random.default_rng(42)
        n_dust = 45
        dust_x = rng.uniform(0, OUT_W, size=n_dust)
        dust_y = rng.uniform(0, OUT_H, size=n_dust)
        dust_vy = rng.uniform(-1.6, -0.4, size=n_dust)
        dust_r = rng.integers(1, 4, size=n_dust)

        smooth_cx = src_w / 2.0
        smooth_face: Optional[tuple[float, float, float, float]] = None
        frame_idx = 0

        try:
            while True:
                ok, frame = cap.read()
                if not ok:
                    break

                t_rel = frame_idx / fps
                # Detect face every 3 frames for speed + EMA smooth
                if frame_idx % 3 == 0:
                    det = self.tracker.detect_primary_face(frame)
                    if det is not None:
                        fx, fy, fw, fh = det
                        cx = fx + fw / 2.0
                        smooth_cx = 0.84 * smooth_cx + 0.16 * cx
                        if smooth_face is None:
                            smooth_face = (float(fx), float(fy), float(fw), float(fh))
                        else:
                            smooth_face = (
                                0.78 * smooth_face[0] + 0.22 * fx,
                                0.78 * smooth_face[1] + 0.22 * fy,
                                0.78 * smooth_face[2] + 0.22 * fw,
                                0.78 * smooth_face[3] + 0.22 * fh,
                            )

                if style_preset == "depth_node_hud":
                    canvas = self._render_style_b_frame(
                        frame, src_w, src_h, smooth_face, frame_idx, channel_label
                    )
                    caption_y = 1360
                elif style_preset == "cinema_blur_split":
                    progress = min(1.0, frame_idx / float(total_frames))
                    canvas = self._render_style_c_frame(
                        frame, src_w, src_h, smooth_cx, progress, channel_label
                    )
                    caption_y = 1350
                else:
                    canvas = self._render_style_a_frame(
                        frame,
                        src_w,
                        src_h,
                        smooth_cx,
                        smooth_face,
                        frame_idx,
                        dust_x,
                        dust_y,
                        dust_vy,
                        dust_r,
                    )
                    caption_y = 1390

                active_cap = self._find_active_caption(segment.captions, t_rel)
                if active_cap:
                    patch = self.caption_renderer.render_caption_patch(
                        active_cap.hero_text, active_cap.support_text, style_preset
                    )
                    _alpha_composite_bgra(canvas, patch, caption_y)

                assert writer_proc.stdin is not None
                writer_proc.stdin.write(canvas.tobytes())
                frame_idx += 1

            if writer_proc.stdin:
                writer_proc.stdin.close()
                writer_proc.stdin = None
            stderr_bytes = writer_proc.stderr.read() if writer_proc.stderr else b""
            writer_proc.wait(timeout=300)
            if writer_proc.returncode != 0:
                raise RuntimeError(
                    f"FFmpeg rawvideo encode failed: {stderr_bytes.decode('utf-8', 'ignore')[-800:]}"
                )
        finally:
            cap.release()
            if writer_proc.poll() is None:
                writer_proc.kill()

        # 2. Mux video + loudness-normalized audio (+ subtle trending BGM if provided)
        seg_info = probe_media_info(temp_segment)
        has_bgm = bgm_path is not None and bgm_path.exists()

        if seg_info["has_audio"] and has_bgm:
            run_ffmpeg(
                [
                    "-i",
                    str(temp_video_only),
                    "-i",
                    str(temp_segment),
                    "-stream_loop",
                    "-1",
                    "-i",
                    str(bgm_path),
                    "-filter_complex",
                    (
                        "[1:a]aresample=48000,aformat=channel_layouts=stereo[voice];"
                        "[2:a]aresample=48000,aformat=channel_layouts=stereo,"
                        f"highpass=f=120,lowpass=f=5500,volume={bgm_volume:.2f}[bgm];"
                        "[voice][bgm]amix=inputs=2:duration=first:normalize=0,"
                        "loudnorm=I=-14:TP=-1.5:LRA=11[aout]"
                    ),
                    "-map",
                    "0:v:0",
                    "-map",
                    "[aout]",
                    "-c:v",
                    "copy",
                    "-c:a",
                    "aac",
                    "-b:a",
                    "192k",
                    "-shortest",
                    "-movflags",
                    "+faststart",
                    str(output_path),
                ]
            )
        elif seg_info["has_audio"]:
            run_ffmpeg(
                [
                    "-i",
                    str(temp_video_only),
                    "-i",
                    str(temp_segment),
                    "-map",
                    "0:v:0",
                    "-map",
                    "1:a:0",
                    "-c:v",
                    "copy",
                    "-af",
                    "loudnorm=I=-14:TP=-1.5:LRA=11",
                    "-c:a",
                    "aac",
                    "-b:a",
                    "192k",
                    "-shortest",
                    "-movflags",
                    "+faststart",
                    str(output_path),
                ]
            )
        else:
            run_ffmpeg(
                [
                    "-i",
                    str(temp_video_only),
                    "-f",
                    "lavfi",
                    "-i",
                    "anullsrc=channel_layout=stereo:sample_rate=48000",
                    "-map",
                    "0:v:0",
                    "-map",
                    "1:a:0",
                    "-c:v",
                    "copy",
                    "-c:a",
                    "aac",
                    "-shortest",
                    "-movflags",
                    "+faststart",
                    str(output_path),
                ]
            )

        for tmp in (temp_segment, temp_video_only):
            try:
                tmp.unlink(missing_ok=True)
            except OSError:
                pass

        return output_path

    def _render_style_a_frame(
        self,
        frame: np.ndarray,
        src_w: int,
        src_h: int,
        smooth_cx: float,
        smooth_face: Optional[tuple[float, float, float, float]],
        frame_idx: int,
        dust_x: np.ndarray,
        dust_y: np.ndarray,
        dust_vy: np.ndarray,
        dust_r: np.ndarray,
    ) -> np.ndarray:
        """Style A (dark_focus_hud): 9:16 face-tracked reframe, vignette, dust, FOCUS HUD."""
        target_ratio = OUT_W / OUT_H  # 9 / 16
        crop_h = src_h
        crop_w = int(round(crop_h * target_ratio))
        if crop_w > src_w:
            crop_w = src_w
            crop_h = int(round(crop_w / target_ratio))

        x1 = int(round(smooth_cx - crop_w / 2.0))
        x1 = max(0, min(src_w - crop_w, x1))
        y1 = max(0, (src_h - crop_h) // 2)

        cropped = frame[y1 : y1 + crop_h, x1 : x1 + crop_w]
        canvas = cv2.resize(cropped, (OUT_W, OUT_H), interpolation=cv2.INTER_LINEAR)

        # High-contrast grade + dark vignette
        canvas = cv2.convertScaleAbs(canvas, alpha=1.10, beta=-10)
        canvas = np.clip(canvas.astype(np.float32) * self.vignette, 0, 255).astype(np.uint8)

        # Subtle floating dust particles
        dust_y[:] = (dust_y + dust_vy) % OUT_H
        for idx in range(len(dust_x)):
            px = int(dust_x[idx])
            py = int(dust_y[idx])
            cv2.circle(canvas, (px, py), int(dust_r[idx]), (210, 210, 220), -1, cv2.LINE_AA)

        # Compute FOCUS viewfinder box over eyes/face in output coordinates
        sx = OUT_W / float(crop_w)
        sy = OUT_H / float(crop_h)
        if smooth_face is not None:
            fx, fy, fw, fh = smooth_face
            # Shift slightly upward around eyes
            box_x1 = int((fx - x1) * sx) - 18
            box_y1 = int((fy - y1) * sy) - 10
            box_x2 = int((fx + fw - x1) * sx) + 18
            box_y2 = int((fy + fh * 0.65 - y1) * sy) + 18
        else:
            box_x1, box_y1, box_x2, box_y2 = 380, 520, 700, 720

        box_x1 = max(30, min(OUT_W - 140, box_x1))
        box_y1 = max(80, min(OUT_H - 360, box_y1))
        box_x2 = max(box_x1 + 90, min(OUT_W - 30, box_x2))
        box_y2 = max(box_y1 + 70, min(OUT_H - 260, box_y2))

        # Subtle glitch/glow pulse + white FOCUS brackets
        glow_shift = 1 if (frame_idx % 29 == 0) else 0
        if glow_shift:
            _draw_corner_brackets(
                canvas, box_x1 + 2, box_y1, box_x2 + 2, box_y2, (120, 120, 255), 2, 22
            )
        _draw_corner_brackets(
            canvas, box_x1, box_y1, box_x2, box_y2, (255, 255, 255), 3, 22
        )

        # Animated micro scanline inside FOCUS box
        scan_span = max(1, box_y2 - box_y1 - 8)
        scan_y = box_y1 + 4 + ((frame_idx * 4) % scan_span)
        cv2.line(canvas, (box_x1 + 8, scan_y), (box_x2 - 8, scan_y), (235, 235, 255), 1, cv2.LINE_AA)

        cv2.putText(
            canvas,
            "FOCUS",
            (box_x1, max(35, box_y1 - 12)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )
        return canvas

    def _render_style_b_frame(
        self,
        frame: np.ndarray,
        src_w: int,
        src_h: int,
        smooth_face: Optional[tuple[float, float, float, float]],
        frame_idx: int,
        channel_label: str,
    ) -> np.ndarray:
        """Style B (depth_node_hud): 16:9 centered on 9:16 black canvas + red node tracking."""
        canvas = np.zeros((OUT_H, OUT_W, 3), dtype=np.uint8)

        # Fit 16:9 frame into 1080x608 centered vertically at y=656
        box_w = OUT_W
        box_h = int(round(box_w * 9.0 / 16.0))  # 608
        y_top = (OUT_H - box_h) // 2  # 656

        resized = cv2.resize(frame, (box_w, box_h), interpolation=cv2.INTER_LINEAR)
        canvas[y_top : y_top + box_h, 0:box_w] = resized

        # Subtle editorial frame border lines
        red = (45, 45, 245)  # BGR
        dim_red = (35, 35, 165)
        white = (240, 240, 240)
        cv2.line(canvas, (40, y_top - 12), (OUT_W - 40, y_top - 12), dim_red, 1, cv2.LINE_AA)
        cv2.line(
            canvas,
            (40, y_top + box_h + 12),
            (OUT_W - 40, y_top + box_h + 12),
            dim_red,
            1,
            cv2.LINE_AA,
        )

        # Top editorial HUD telemetry
        cv2.putText(
            canvas,
            f"DEPTH // {channel_label.upper()[:18]}",
            (54, y_top - 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            white,
            2,
            cv2.LINE_AA,
        )

        # Face bounding box & dashed node lines with live (x, y) coordinate label
        sx = box_w / float(src_w)
        sy = box_h / float(src_h)
        if smooth_face is not None:
            fx, fy, fw, fh = smooth_face
            bx1 = max(8, int(fx * sx))
            by1 = y_top + max(8, int(fy * sy))
            bx2 = min(OUT_W - 8, int((fx + fw) * sx))
            by2 = y_top + min(box_h - 8, int((fy + fh) * sy))
        else:
            bx1, by1, bx2, by2 = 430, y_top + 170, 650, y_top + 390

        _draw_corner_brackets(canvas, bx1, by1, bx2, by2, red, thickness=2, corner_len=18)
        cx_px = (bx1 + bx2) // 2
        cy_px = (by1 + by2) // 2
        cv2.circle(canvas, (cx_px, cy_px), 4, red, -1, cv2.LINE_AA)

        anchor = (min(OUT_W - 220, bx2 + 65), max(y_top + 40, by1 - 24))
        _draw_dashed_line(canvas, (bx2, by1), anchor, red, thickness=1, dash_len=8)
        _draw_dashed_line(
            canvas, (cx_px, by2), (cx_px, y_top + box_h + 12), dim_red, thickness=1, dash_len=8
        )
        cv2.circle(canvas, anchor, 4, white, -1, cv2.LINE_AA)

        coord_label = f"NODE_01 ({cx_px}, {cy_px})"
        cv2.putText(
            canvas,
            coord_label,
            (anchor[0] + 8, anchor[1] + 5),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            white,
            1,
            cv2.LINE_AA,
        )

        # Subtle frame counter telemetry
        cv2.putText(
            canvas,
            f"FRM:{frame_idx:04d}  LOCK:ACTIVE",
            (54, y_top + box_h + 44),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            red,
            1,
            cv2.LINE_AA,
        )
        return canvas

    def _render_style_c_frame(
        self,
        frame: np.ndarray,
        src_w: int,
        src_h: int,
        smooth_cx: float,
        progress: float,
        channel_label: str,
    ) -> np.ndarray:
        """Style C (cinema_blur_split): Blurred atmospheric backdrop + sharp 3:2 gold-framed cinema window."""
        # 1. Atmospheric dark blurred 9:16 backdrop (downscale -> blur -> upscale for speed)
        small_bg = cv2.resize(frame, (270, 480), interpolation=cv2.INTER_AREA)
        blurred_bg = cv2.GaussianBlur(small_bg, (31, 31), 0)
        canvas = cv2.resize(blurred_bg, (OUT_W, OUT_H), interpolation=cv2.INTER_LINEAR)
        canvas = cv2.convertScaleAbs(canvas, alpha=0.38, beta=-12)

        # 2. Sharp centered 3:2 cinema window (1000x666) tracked horizontally to active face
        win_w, win_h = 1000, 666
        target_ratio = win_w / float(win_h)
        crop_h = src_h
        crop_w = int(round(crop_h * target_ratio))
        if crop_w > src_w:
            crop_w = src_w
            crop_h = int(round(crop_w / target_ratio))

        x1 = int(round(smooth_cx - crop_w / 2.0))
        x1 = max(0, min(src_w - crop_w, x1))
        y1 = max(0, (src_h - crop_h) // 2)

        cropped = frame[y1 : y1 + crop_h, x1 : x1 + crop_w]
        sharp_win = cv2.resize(cropped, (win_w, win_h), interpolation=cv2.INTER_LINEAR)
        # Warm cinema contrast grade
        sharp_win = cv2.convertScaleAbs(sharp_win, alpha=1.07, beta=-4)

        x_off = (OUT_W - win_w) // 2  # 40
        y_off = 550

        # Drop shadow + warm gold frame border
        cv2.rectangle(
            canvas,
            (x_off + 8, y_off + 10),
            (x_off + win_w + 8, y_off + win_h + 10),
            (8, 8, 10),
            -1,
        )
        canvas[y_off : y_off + win_h, x_off : x_off + win_w] = sharp_win
        gold = (77, 200, 255)  # BGR warm gold
        cv2.rectangle(
            canvas,
            (x_off - 2, y_off - 2),
            (x_off + win_w + 2, y_off + win_h + 2),
            gold,
            2,
            cv2.LINE_AA,
        )

        # Top editorial cinema pill header
        cv2.rectangle(canvas, (x_off, y_off - 64), (x_off + 470, y_off - 16), (18, 18, 24), -1)
        cv2.rectangle(canvas, (x_off, y_off - 64), (x_off + 8, y_off - 16), gold, -1)
        cv2.putText(
            canvas,
            f"CINEMA // {channel_label.upper()[:18]}",
            (x_off + 22, y_off - 31),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.72,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )

        # Subtle gold timeline progress bar along bottom edge of cinema window
        bar_w = int(win_w * max(0.0, min(1.0, progress)))
        cv2.rectangle(
            canvas,
            (x_off, y_off + win_h - 5),
            (x_off + win_w, y_off + win_h),
            (45, 45, 52),
            -1,
        )
        if bar_w > 0:
            cv2.rectangle(
                canvas,
                (x_off, y_off + win_h - 5),
                (x_off + bar_w, y_off + win_h),
                gold,
                -1,
            )

        return canvas
