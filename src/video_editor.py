"""100% Local Cinematic Short-Form Editing Engine (FFmpeg + MediaPipe/OpenCV + faster-whisper).

Supports 4:5 (1080x1350) and 9:16 (1080x1920) vertical cinematic framing, cut-aware
MediaPipe face-centered tracking, aggressive pause trimming, subtle 1.00x->1.06x zoom-ins,
cinematic color grading, unsharp masking (unsharp=5:5:0.7), -16 LUFS 48kHz stereo audio,
and 8 selectable presets (5 flagship cinematic presets + 3 HUD presets):
- Preset A (`neon_two_tier`): Lower-middle two-tier captions (bold condensed uppercase
  with rotating Hot Pink #FF2E93 / Cyan #00E5FF / Neon Green #39FF14 outer glow +
  smaller white italic supporting line).
- Preset B (`warm_serif_glow`): Warm golden bokeh/moody grade + Playfair Display Italic
  white serif captions with soft Gaussian white outer glow.
- Preset C (`recap_bold_caps`): Fast 2-3s story cuts + clean white bold uppercase
  center captions with dark drop shadow.
- Preset D (`moody_attitude_cut`): Dark-teal shadow + warm skin highlight grade,
  beat-synced cuts, minimal corner watermark (no cluttered subtitles).
- Preset E (`clean_dialogue_cut`): Rapid shot-reverse-shot dialogue tracking, warm
  natural tones, tiny bottom-center italic channel watermark.
- Plus HUD presets: `dark_focus_hud`, `depth_node_hud`, `cinema_blur_split`.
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
from PIL import Image, ImageDraw, ImageFilter, ImageFont

from src.config import ChannelConfig
from src.utils import (
    find_devanagari_font_path,
    find_editorial_font,
    find_font_path,
    get_logger,
    probe_media_info,
    run_ffmpeg,
)

logger = get_logger(__name__)

OUT_W = 1080
OUT_H = 1920
OUT_FPS = 30
OUT_DIMS: dict[str, tuple[int, int]] = {
    "9:16": (1080, 1920),
    "4:5": (1080, 1350),
}

NEON_GLOW_PALETTE = (
    (255, 46, 147),   # Hot Pink #FF2E93
    (0, 229, 255),    # Cyan #00E5FF
    (57, 255, 20),    # Neon Green #39FF14
)

CINEMATIC_PRESETS = (
    "neon_two_tier",
    "warm_serif_glow",
    "recap_bold_caps",
    "moody_attitude_cut",
    "clean_dialogue_cut",
    "wishness_viral",
)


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
# Local Whisper Transcription (Cached Model, Wave->NumPy PyAV Bypass)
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
    task: str = "transcribe",
) -> list[dict[str, Any]]:
    """Transcribe (or translate to English) 16kHz mono WAV locally via faster-whisper."""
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
        task=task,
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


def transcribe_wav_window(
    wav_path: Path,
    start_sec: float,
    end_sec: float,
    language: str = "en",
    model_size: Optional[str] = None,
    task: str = "transcribe",
) -> list[dict[str, Any]]:
    """Transcribe only a [start_sec, end_sec] slice of a 16kHz mono WAV, returning absolute timestamps."""
    size = model_size or os.getenv("WHISPER_MODEL", "tiny")
    model = _get_whisper_model(size)
    lang_arg = None if language in ("auto", "", None) else language

    with wave.open(str(wav_path), "rb") as wf:
        rate = wf.getframerate()
        n_frames = wf.getnframes()
        s_frame = max(0, min(n_frames, int(start_sec * rate)))
        e_frame = max(s_frame, min(n_frames, int(end_sec * rate)))
        wf.setpos(s_frame)
        raw_frames = wf.readframes(e_frame - s_frame)

    audio_f32 = np.frombuffer(raw_frames, dtype=np.int16).astype(np.float32) / 32768.0
    if audio_f32.size == 0:
        return []

    segments_gen, _ = model.transcribe(
        audio_f32,
        language=lang_arg,
        task=task,
        beam_size=1,
        vad_filter=True,
        word_timestamps=True,
    )
    offset = s_frame / float(max(1, rate))
    results: list[dict[str, Any]] = []
    for seg in segments_gen:
        words = []
        if seg.words:
            for w in seg.words:
                words.append(
                    {
                        "start": float(w.start) + offset,
                        "end": float(w.end) + offset,
                        "word": (w.word or "").strip(),
                    }
                )
        results.append(
            {
                "start": float(seg.start) + offset,
                "end": float(seg.end) + offset,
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


def _detect_beat_times(wav_path: Path, min_gap_sec: float = 1.6) -> list[float]:
    """Detect local RMS energy peaks (beat/impact moments) from a 16kHz WAV."""
    try:
        with wave.open(str(wav_path), "rb") as wf:
            rate = wf.getframerate()
            raw = wf.readframes(wf.getnframes())
    except Exception:
        return []
    samples = np.frombuffer(raw, dtype=np.int16).astype(np.float32)
    if samples.size == 0 or rate <= 0:
        return []
    hop = max(1, rate // 10)  # 100ms bins
    n_bins = samples.size // hop
    if n_bins < 4:
        return []
    binned = np.sqrt(np.mean(samples[: n_bins * hop].reshape(n_bins, hop) ** 2, axis=1))
    thresh = float(np.percentile(binned, 72))
    beats: list[float] = []
    last_t = -min_gap_sec
    for idx in range(1, n_bins - 1):
        if binned[idx] >= thresh and binned[idx] > binned[idx - 1] and binned[idx] >= binned[idx + 1]:
            t_sec = idx * 0.1
            if t_sec - last_t >= min_gap_sec:
                beats.append(t_sec)
                last_t = t_sec
    return beats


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
    """Identify top non-overlapping high-energy/dialogue segments.

    For long source videos (>180s), computes audio RMS energy first, shortlists the top
    non-overlapping candidate windows, and runs faster-whisper only on those slices so
    20-40 minute videos (like MrBeast uploads) finish in ~30s instead of ~20m.
    """
    info = probe_media_info(video_path)
    total_dur = float(info["duration"])
    target_len = float(min(channel.short_max_sec, max(channel.short_min_sec, 34)))

    if total_dur < channel.short_min_sec:
        logger.warning("Source video %.1fs shorter than min_sec %d.", total_dur, channel.short_min_sec)
        return []

    wav_path = work_dir / f"{video_path.stem}_16k.wav"
    whisper_segments: list[dict[str, Any]] = []
    whisper_task = (
        "translate"
        if (
            getattr(channel, "subtitle_language", "en") == "en"
            and channel.language not in ("en", "auto", "")
        )
        else "transcribe"
    )

    n_secs = int(total_dur)
    win_len = int(min(target_len, total_dur))
    step = max(5, win_len // 3)
    start_offset = 5 if total_dur > win_len + 15 else 0

    if info["has_audio"]:
        extract_wav_16k(video_path, wav_path)
        rms = compute_rms_per_second(wav_path)
    else:
        rms = np.ones(max(1, int(total_dur)), dtype=np.float32) * 0.5

    raw_windows: list[tuple[float, float, float]] = []
    for s in range(start_offset, max(start_offset + 1, n_secs - win_len + 1), step):
        e = min(total_dur, float(s + win_len))
        rms_slice = rms[s : min(len(rms), int(e))]
        avg_energy = float(np.mean(rms_slice)) if rms_slice.size else 0.3
        peak_energy = float(np.max(rms_slice)) if rms_slice.size else 0.3
        rms_score = 0.62 * avg_energy + 0.38 * peak_energy
        raw_windows.append((rms_score, float(s), float(e)))

    if info["has_audio"] and not skip_transcribe:
        try:
            if total_dur <= 180.0:
                whisper_segments = transcribe_audio_local(
                    wav_path, language=channel.language, task=whisper_task
                )
            else:
                sorted_rms = sorted(raw_windows, key=lambda x: x[0], reverse=True)
                shortlist: list[tuple[float, float, float]] = []
                max_shortlist = max(max_clips * 2, 4)
                for r_score, s, e in sorted_rms:
                    if len(shortlist) >= max_shortlist:
                        break
                    if any(not (e <= es + 3.0 or s >= ee - 3.0) for _, es, ee in shortlist):
                        continue
                    shortlist.append((r_score, s, e))
                logger.info(
                    "Long video (%.0fs): transcribing top %d RMS candidate slice(s) instead of full audio.",
                    total_dur,
                    len(shortlist),
                )
                for _, s, e in sorted(shortlist, key=lambda x: x[1]):
                    segs = transcribe_wav_window(
                        wav_path,
                        start_sec=max(0.0, s - 1.0),
                        end_sec=min(total_dur, e + 1.0),
                        language=channel.language,
                        task=whisper_task,
                    )
                    whisper_segments.extend(segs)
        except Exception as exc:
            logger.warning("Whisper transcription failed (%s); falling back to RMS-only.", exc)

    speech_density = np.zeros(max(1, n_secs + 1), dtype=np.float32)
    for seg in whisper_segments:
        s_idx = max(0, int(seg["start"]))
        e_idx = min(n_secs, int(math.ceil(seg["end"])))
        speech_density[s_idx:e_idx] = 1.0

    scored_windows: list[tuple[float, float, float]] = []
    for _, s_f, e_f in raw_windows:
        s_i = int(s_f)
        e_i = int(e_f)
        rms_slice = rms[s_i : min(len(rms), e_i)]
        avg_energy = float(np.mean(rms_slice)) if rms_slice.size else 0.3
        peak_energy = float(np.max(rms_slice)) if rms_slice.size else 0.3
        speech_ratio = float(np.mean(speech_density[s_i : min(len(speech_density), e_i)]))
        score = 0.45 * avg_energy + 0.25 * peak_energy + 0.30 * speech_ratio
        scored_windows.append((score, s_f, e_f))

    scored_windows.sort(key=lambda x: x[0], reverse=True)

    selected: list[HighlightSegment] = []
    for score, s, e in scored_windows:
        if len(selected) >= max_clips:
            break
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
    """Cut-aware smooth face/head tracker using MediaPipe FaceDetection with OpenCV Haar fallback."""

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
# Cinematic Color Grading & Radial Vignette
# ----------------------------------------------------------------------
def _build_contrast_lut(black_lift: float = 0.0, contrast: float = 1.15) -> np.ndarray:
    """Build S-curve uint8 lookup table for deeper blacks and punchier highlights."""
    x = np.linspace(0.0, 1.0, 256, dtype=np.float32)
    centered = np.clip((x - 0.5) * contrast + 0.5, 0.0, 1.0)
    # Subtle S-curve compression in shadows & highlights
    s_curve = centered * centered * (3.0 - 2.0 * centered)
    out = np.clip((0.55 * s_curve + 0.45 * centered) * 255.0 + black_lift, 0.0, 255.0)
    return out.astype(np.uint8)


_LUT_CINEMATIC = _build_contrast_lut(black_lift=-4.0, contrast=1.16)
_LUT_MOODY = _build_contrast_lut(black_lift=-8.0, contrast=1.24)
_LUT_NATURAL = _build_contrast_lut(black_lift=-2.0, contrast=1.08)


def _create_vignette_mask(w: int, h: int, strength: float = 0.65) -> np.ndarray:
    """Precompute radial vignette multiplier (h, w, 1) float32."""
    xs = np.linspace(-1.0, 1.0, w, dtype=np.float32)
    ys = np.linspace(-1.0, 1.0, h, dtype=np.float32)
    xv, yv = np.meshgrid(xs, ys)
    dist = np.sqrt(xv ** 2 + yv ** 2)
    mask = 1.0 - strength * np.clip((dist - 0.35) / 1.05, 0.0, 1.0) ** 1.6
    return mask[:, :, None]


def _apply_cinematic_grade(
    frame_bgr: np.ndarray,
    preset: str,
    vignette: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Apply cinematic color grade: deeper blacks, warm highlights, +saturation, vignette."""
    if preset == "moody_attitude_cut":
        graded = cv2.LUT(frame_bgr, _LUT_MOODY)
        hsv = cv2.cvtColor(graded, cv2.COLOR_BGR2HSV).astype(np.float32)
        hsv[:, :, 1] = np.clip(hsv[:, :, 1] * 1.11, 0, 255)
        graded = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR).astype(np.float32)
        # Dark-teal shadows + warm skin highlights (BGR order)
        lum = np.mean(graded, axis=2, keepdims=True)
        shadow_w = np.clip((115.0 - lum) / 115.0, 0.0, 1.0)
        hi_w = np.clip((lum - 130.0) / 125.0, 0.0, 1.0)
        graded[:, :, 0] += shadow_w[:, :, 0] * 14.0 - hi_w[:, :, 0] * 10.0  # B
        graded[:, :, 1] += shadow_w[:, :, 0] * 7.0 + hi_w[:, :, 0] * 4.0    # G
        graded[:, :, 2] += -shadow_w[:, :, 0] * 9.0 + hi_w[:, :, 0] * 13.0  # R
        if vignette is not None:
            graded *= vignette
        return np.clip(graded, 0, 255).astype(np.uint8)

    if preset == "clean_dialogue_cut":
        graded = cv2.LUT(frame_bgr, _LUT_NATURAL)
        hsv = cv2.cvtColor(graded, cv2.COLOR_BGR2HSV).astype(np.float32)
        hsv[:, :, 1] = np.clip(hsv[:, :, 1] * 1.10, 0, 255)
        graded = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR).astype(np.float32)
        # Warm natural skin tones
        graded[:, :, 0] -= 4.0
        graded[:, :, 2] += 6.0
        if vignette is not None:
            graded *= vignette
        return np.clip(graded, 0, 255).astype(np.uint8)

    # neon_two_tier, warm_serif_glow, recap_bold_caps
    graded = cv2.LUT(frame_bgr, _LUT_CINEMATIC)
    hsv = cv2.cvtColor(graded, cv2.COLOR_BGR2HSV).astype(np.float32)
    sat_boost = 1.14 if preset == "warm_serif_glow" else 1.12
    hsv[:, :, 1] = np.clip(hsv[:, :, 1] * sat_boost, 0, 255)
    graded = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR).astype(np.float32)
    lum = np.mean(graded, axis=2, keepdims=True)
    hi_w = np.clip((lum - 135.0) / 120.0, 0.0, 1.0)
    # Rich warm golden highlights
    graded[:, :, 0] -= hi_w[:, :, 0] * 10.0
    graded[:, :, 1] += hi_w[:, :, 0] * 4.0
    graded[:, :, 2] += hi_w[:, :, 0] * 14.0
    if vignette is not None:
        graded *= vignette
    return np.clip(graded, 0, 255).astype(np.uint8)


WISHNESS_YELLOW_WORDS = frozenset({
    "million", "billion", "dollar", "dollars", "money", "rich", "win", "won",
    "prize", "secret", "shocking", "surprise", "changed", "forever", "everything",
    "impossible", "insane", "crazy", "genius", "finally", "truth", "watch", "wait",
    "unexpected", "moment", "luck", "golden", "dream", "future",
})
WISHNESS_RED_WORDS = frozenset({
    "risk", "risked", "danger", "stop", "never", "lost", "lose", "fail", "failed",
    "cried", "crying", "tears", "broken", "pain", "dead", "die", "wrong", "worst",
    "destroy", "fear", "scared", "savage", "angry", "shock", "exploded", "trap",
    "trapped", "emergency", "critical", "broke", "fire",
})
WISHNESS_GREEN_WORDS = frozenset({
    "saved", "save", "help", "helped", "kind", "kindness", "love", "loved",
    "smile", "happy", "hope", "free", "gift", "gave", "wholesome", "respect",
    "hero", "alive", "safe", "peace", "success", "miracle", "blessed", "pure",
    "heart", "honest", "family", "friend",
})


def _wishness_word_color(word: str, word_index: int) -> tuple[int, int, int, int]:
    """Return RGBA highlight color (Yellow / Red / Green) for emotional/action words, else Crisp White."""
    clean = re.sub(r"[^a-z]", "", word.lower())
    if clean in WISHNESS_RED_WORDS:
        return (255, 52, 52, 255)      # Red
    if clean in WISHNESS_GREEN_WORDS:
        return (56, 255, 110, 255)     # Green
    if clean in WISHNESS_YELLOW_WORDS:
        return (255, 230, 0, 255)      # Yellow
    if word_index % 4 == 1 and len(clean) >= 5:
        return (255, 230, 0, 255)
    return (255, 255, 255, 255)


def synthesize_wishness_sfx_wav(
    duration_sec: float,
    output_wav: Path,
    include_ambient_piano: bool = False,
    sample_rate: int = 48000,
) -> Path:
    """Synthesize crisp local SFX (whooshes, riser, payoff bass-hit/chime + optional soft ambient chord pad)."""
    output_wav.parent.mkdir(parents=True, exist_ok=True)
    n_samples = max(1, int(round(duration_sec * sample_rate)))
    bed = np.zeros(n_samples, dtype=np.float32)

    def _add_whoosh(t_center: float, amp: float = 0.20, dur: float = 0.28) -> None:
        i0 = max(0, int((t_center - dur * 0.5) * sample_rate))
        seg_len = min(int(dur * sample_rate), n_samples - i0)
        if seg_len <= 32:
            return
        rng = np.random.default_rng(int(t_center * 1000) + 19)
        noise = rng.standard_normal(seg_len).astype(np.float32)
        kernel = np.ones(21, dtype=np.float32) / 21.0
        smooth = np.convolve(noise, kernel, mode="same")
        lt = np.linspace(0.0, 1.0, seg_len, endpoint=False, dtype=np.float32)
        env = np.sin(np.pi * lt) ** 1.8
        bed[i0 : i0 + seg_len] += amp * smooth * env

    def _add_sub_hit(t_start: float, amp: float = 0.28, dur: float = 0.55) -> None:
        i0 = max(0, int(t_start * sample_rate))
        seg_len = min(int(dur * sample_rate), n_samples - i0)
        if seg_len <= 32:
            return
        lt = np.linspace(0.0, seg_len / sample_rate, seg_len, endpoint=False, dtype=np.float32)
        freq = (120.0 - 42.0) * np.exp(-lt * 5.0) + 42.0
        env = np.exp(-lt * 5.4)
        chime = 0.08 * np.sin(2.0 * np.pi * 659.25 * lt) * np.exp(-lt * 4.0)
        bed[i0 : i0 + seg_len] += amp * np.sin(2.0 * np.pi * freq * lt) * env + chime

    # Hook pop whoosh + punch-zoom whooshes every 2.5s
    _add_whoosh(0.14, amp=0.22, dur=0.30)
    t_mark = 2.5
    while t_mark < duration_sec - 2.0:
        _add_whoosh(t_mark, amp=0.14, dur=0.24)
        t_mark += 2.5

    # Subtle tension riser right before final payoff + bass hit/chime at payoff
    payoff_t = max(2.8, duration_sec - 3.2)
    riser_dur = min(1.8, max(0.6, payoff_t - 0.5))
    r0 = max(0, int((payoff_t - riser_dur) * sample_rate))
    r_len = min(int(riser_dur * sample_rate), n_samples - r0)
    if r_len > 64:
        lt_r = np.linspace(0.0, 1.0, r_len, endpoint=False, dtype=np.float32)
        rng_r = np.random.default_rng(77)
        swell = np.convolve(rng_r.standard_normal(r_len).astype(np.float32), np.ones(15) / 15.0, mode="same")
        bed[r0 : r0 + r_len] += 0.14 * swell * (lt_r ** 2.0)
    _add_sub_hit(payoff_t, amp=0.26, dur=0.60)

    # Optional soft emotional ambient piano-like pad (-21 dB vibe) when no external BGM track exists
    if include_ambient_piano:
        t_all = np.linspace(0.0, duration_sec, n_samples, endpoint=False, dtype=np.float32)
        pad = (
            0.032 * np.sin(2.0 * np.pi * 220.0 * t_all)
            + 0.022 * np.sin(2.0 * np.pi * 261.63 * t_all)
            + 0.018 * np.sin(2.0 * np.pi * 329.63 * t_all)
        )
        pulse = 0.65 + 0.35 * np.sin(2.0 * np.pi * 0.25 * t_all)
        bed += pad * pulse

    pcm = np.clip(bed * 32767.0, -32767, 32767).astype(np.int16)
    stereo = np.column_stack([pcm, pcm]).tobytes()
    with wave.open(str(output_wav), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(stereo)
    return output_wav


# ----------------------------------------------------------------------
# Visual Overlay, Neon Glow & Editorial Typography Renderers
# ----------------------------------------------------------------------
class CaptionRenderer:
    """Cached Pillow RGBA caption & watermark rasterizer with Gaussian outer glow."""

    _DEVA_RE = re.compile(r"[\u0900-\u097F]")

    def __init__(self, out_w: int = OUT_W) -> None:
        self.out_w = out_w
        anton_font = find_editorial_font(("Anton-Regular", "Anton", "ArchivoBlack", "DejaVuSans-Bold"))
        serif_italic = find_editorial_font(("PlayfairDisplay-Italic", "PlayfairDisplay", "LiberationSerif-Italic"))
        sans_bold = find_editorial_font(("Montserrat-ExtraBold", "Montserrat-Bold", "DejaVuSans-Bold"))
        sans_italic = find_editorial_font(("Montserrat-BoldItalic", "Montserrat-Italic", "PlayfairDisplay-Italic", "DejaVuSans-Oblique"))
        deva_font = find_devanagari_font_path() or sans_bold or find_font_path(bold=True)

        def _load(path: Optional[str], size: int) -> Any:
            return ImageFont.truetype(path, size) if path else ImageFont.load_default()

        self.font_anton = _load(anton_font, 66)
        self.font_serif_italic = _load(serif_italic or sans_italic, 52)
        self.font_sans_bold = _load(sans_bold, 58)
        self.font_sans_italic = _load(sans_italic or serif_italic, 36)
        self.font_watermark = _load(sans_italic or serif_italic, 26)
        self.font_hero = _load(sans_bold, 60)
        self.font_support = _load(find_font_path(bold=False) or sans_bold, 40)

        self.font_deva_hero = _load(deva_font, 56)
        self.font_deva_italic = _load(deva_font, 46)
        self.font_deva_support = _load(deva_font, 38)
        self._cache: dict[tuple[Any, ...], np.ndarray] = {}

    def _pick(self, text: str, latin_font: Any, deva_font: Any) -> Any:
        if self._DEVA_RE.search(text or ""):
            return deva_font
        return latin_font

    def _wrap_lines(self, draw: ImageDraw.ImageDraw, text: str, font: Any, max_w: int) -> list[str]:
        if not text:
            return []
        bbox = draw.textbbox((0, 0), text, font=font)
        if (bbox[2] - bbox[0]) > max_w and " " in text:
            words = text.split()
            mid = len(words) // 2
            return [" ".join(words[:mid]), " ".join(words[mid:])]
        return [text]

    def render_caption_patch(
        self,
        hero: str,
        support: str,
        style: str,
        chunk_index: int = 0,
    ) -> np.ndarray:
        """Render a (patch_h, out_w, 4) BGRA overlay patch for the caption box."""
        key = (hero, support, style, chunk_index % 3 if style == "neon_two_tier" else 0, self.out_w)
        if key in self._cache:
            return self._cache[key]

        patch_w, patch_h = self.out_w, 320
        img = Image.new("RGBA", (patch_w, patch_h), (0, 0, 0, 0))
        draw = ImageDraw.Draw(img)
        max_text_w = patch_w - 130

        def draw_lines(
            text: str,
            y_pos: int,
            font: Any,
            fill: tuple[int, int, int, int],
            glow_rgb: Optional[tuple[int, int, int]] = None,
            glow_radius: int = 9,
            stroke_w: int = 3,
        ) -> int:
            lines = self._wrap_lines(draw, text, font, max_text_w)
            if not lines:
                return y_pos
            # Optional Gaussian outer glow layer
            if glow_rgb is not None:
                glow_layer = Image.new("RGBA", (patch_w, patch_h), (0, 0, 0, 0))
                gdraw = ImageDraw.Draw(glow_layer)
                gy = y_pos
                for line in lines:
                    lb = gdraw.textbbox((0, 0), line, font=font)
                    lw, lh = lb[2] - lb[0], lb[3] - lb[1]
                    gx = (patch_w - lw) // 2
                    gdraw.text(
                        (gx, gy),
                        line,
                        font=font,
                        fill=(glow_rgb[0], glow_rgb[1], glow_rgb[2], 235),
                        stroke_width=stroke_w + 3,
                        stroke_fill=(glow_rgb[0], glow_rgb[1], glow_rgb[2], 220),
                    )
                    gy += lh + 12
                blurred = glow_layer.filter(ImageFilter.GaussianBlur(radius=glow_radius))
                img.alpha_composite(blurred)
                img.alpha_composite(blurred)

            cur_y = y_pos
            top_draw = ImageDraw.Draw(img)
            for line in lines:
                lb = top_draw.textbbox((0, 0), line, font=font)
                lw, lh = lb[2] - lb[0], lb[3] - lb[1]
                x = (patch_w - lw) // 2
                top_draw.text((x + 2, cur_y + 4), line, font=font, fill=(0, 0, 0, 210))
                top_draw.text(
                    (x, cur_y),
                    line,
                    font=font,
                    fill=fill,
                    stroke_width=stroke_w,
                    stroke_fill=(0, 0, 0, 240),
                )
                cur_y += lh + 12
            return cur_y

        if style == "neon_two_tier":
            neon_rgb = NEON_GLOW_PALETTE[chunk_index % len(NEON_GLOW_PALETTE)]
            f1 = self._pick(hero, self.font_anton, self.font_deva_hero)
            f2 = self._pick(support, self.font_sans_italic, self.font_deva_support)
            next_y = draw_lines(
                hero[:36],
                26,
                f1,
                (255, 255, 255, 255),
                glow_rgb=neon_rgb,
                glow_radius=10,
                stroke_w=3,
            )
            draw_lines(support[:54], max(next_y + 4, 128), f2, (248, 248, 252, 245), stroke_w=2)

        elif style == "warm_serif_glow":
            phrase = f"{hero} {support}".strip()[:62]
            f_ser = self._pick(phrase, self.font_serif_italic, self.font_deva_italic)
            draw_lines(
                phrase,
                40,
                f_ser,
                (255, 252, 244, 255),
                glow_rgb=(255, 248, 232),
                glow_radius=8,
                stroke_w=2,
            )

        elif style == "recap_bold_caps":
            phrase = f"{hero} {support}".strip().upper()[:56]
            f_cap = self._pick(phrase, self.font_sans_bold, self.font_deva_hero)
            draw_lines(phrase, 44, f_cap, (255, 255, 255, 255), stroke_w=4)

        elif style == "dark_focus_hud":
            f1 = self._pick(hero, self.font_hero, self.font_deva_hero)
            f2 = self._pick(support, self.font_support, self.font_deva_support)
            draw_lines(hero[:38], 20, f1, (255, 42, 42, 255))
            draw_lines(support[:52], 120, f2, (245, 245, 245, 255))

        elif style == "cinema_blur_split":
            f1 = self._pick(hero, self.font_hero, self.font_deva_hero)
            f2 = self._pick(support, self.font_support, self.font_deva_support)
            draw_lines(hero[:38], 20, f1, (255, 216, 77, 255))
            draw_lines(support[:52], 120, f2, (250, 250, 250, 255))

        elif style == "cinema_clean_letterbox":
            phrase = " ".join(x for x in (hero, support) if x).strip()[:68]
            f_cap = self._pick(phrase, self.font_sans_bold, self.font_deva_hero)
            draw_lines(phrase, 36, f_cap, (255, 255, 255, 255), glow_rgb=(245, 245, 245), glow_radius=5, stroke_w=3)

        elif style == "wishness_viral":
            words = [w for w in f"{hero} {support}".strip().split() if w][:6]
            lines_words = [words[:3], words[3:6]] if len(words) > 3 else [words]
            cur_y = 32
            for row_idx, w_row in enumerate(lines_words):
                if not w_row:
                    continue
                sample_line = " ".join(w_row)
                f_cap = self._pick(sample_line, self.font_sans_bold, self.font_deva_hero)
                space_w = 16
                word_boxes = []
                total_w = 0
                max_h = 0
                for wi, w in enumerate(w_row):
                    wb = draw.textbbox((0, 0), w, font=f_cap)
                    ww, wh = wb[2] - wb[0], wb[3] - wb[1]
                    word_boxes.append((w, ww, wh, _wishness_word_color(w, chunk_index + row_idx * 3 + wi)))
                    total_w += ww + (space_w if wi > 0 else 0)
                    max_h = max(max_h, wh)
                cur_x = max(24, (patch_w - total_w) // 2)
                for w, ww, _, col in word_boxes:
                    draw.text((cur_x + 3, cur_y + 5), w, font=f_cap, fill=(0, 0, 0, 225))
                    draw.text(
                        (cur_x, cur_y),
                        w,
                        font=f_cap,
                        fill=col,
                        stroke_width=5,
                        stroke_fill=(0, 0, 0, 250),
                    )
                    cur_x += ww + space_w
                cur_y += max_h + 18

        else:
            f1 = self._pick(hero, self.font_hero, self.font_deva_hero)
            f2 = self._pick(support, self.font_support, self.font_deva_support)
            draw_lines(hero[:38], 20, f1, (255, 255, 255, 255))
            draw_lines(support[:52], 120, f2, (255, 48, 48, 255))

        rgba = np.array(img)
        bgra = cv2.cvtColor(rgba, cv2.COLOR_RGBA2BGRA)
        if len(self._cache) < 256:
            self._cache[key] = bgra
        return bgra

    def render_watermark_patch(
        self, text: str, position: str = "bottom_center"
    ) -> np.ndarray:
        """Render a minimal subtle channel watermark patch (corner or bottom-center italic)."""
        key = ("wm", text, position, self.out_w)
        if key in self._cache:
            return self._cache[key]

        patch_w, patch_h = self.out_w, 90
        img = Image.new("RGBA", (patch_w, patch_h), (0, 0, 0, 0))
        draw = ImageDraw.Draw(img)
        label = (text or "@IndianMoviesClips").strip()[:36]
        lb = draw.textbbox((0, 0), label, font=self.font_watermark)
        lw = lb[2] - lb[0]
        if position == "corner":
            x = max(24, patch_w - lw - 42)
            y = 26
            fill = (240, 240, 245, 145)
        else:
            x = (patch_w - lw) // 2
            y = 26
            fill = (248, 246, 240, 170)

        draw.text((x + 2, y + 2), label, font=self.font_watermark, fill=(0, 0, 0, 160))
        draw.text((x, y), label, font=self.font_watermark, fill=fill)

        rgba = np.array(img)
        bgra = cv2.cvtColor(rgba, cv2.COLOR_RGBA2BGRA)
        self._cache[key] = bgra
        return bgra

    def render_hook_banner_patch(self, hook_text: str) -> np.ndarray:
        """Render a punchy 3-6 word 0-3s top-center viral hook banner."""
        key = ("hook", hook_text, self.out_w)
        if key in self._cache:
            return self._cache[key]

        patch_w, patch_h = self.out_w, 160
        img = Image.new("RGBA", (patch_w, patch_h), (0, 0, 0, 0))
        draw = ImageDraw.Draw(img)
        clean = " ".join((hook_text or "Wait until the end!").split()[:7])
        f_hook = self._pick(clean, self.font_sans_bold, self.font_deva_hero)
        lines = self._wrap_lines(draw, clean, f_hook, patch_w - 140)
        if lines:
            cur_y = 24
            box_w = min(patch_w - 90, max(360, max((draw.textbbox((0, 0), ln, font=f_hook)[2] - draw.textbbox((0, 0), ln, font=f_hook)[0]) for ln in lines) + 64))
            box_x1 = (patch_w - box_w) // 2
            box_y2 = min(patch_h - 10, 24 + len(lines) * 66 + 24)
            draw.rounded_rectangle(
                (box_x1, 10, box_x1 + box_w, box_y2),
                radius=22,
                fill=(18, 18, 22, 215),
                outline=(255, 230, 0, 235),
                width=4,
            )
            for ln in lines:
                lb = draw.textbbox((0, 0), ln, font=f_hook)
                lw, lh = lb[2] - lb[0], lb[3] - lb[1]
                lx = (patch_w - lw) // 2
                draw.text((lx + 2, cur_y + 3), ln, font=f_hook, fill=(0, 0, 0, 220))
                draw.text((lx, cur_y), ln, font=f_hook, fill=(255, 255, 255, 255))
                cur_y += lh + 12

        rgba = np.array(img)
        bgra = cv2.cvtColor(rgba, cv2.COLOR_RGBA2BGRA)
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
    cv2.line(img, (x1, y1), (x1 + cl, y1), color, thickness, cv2.LINE_AA)
    cv2.line(img, (x1, y1), (x1, y1 + cl), color, thickness, cv2.LINE_AA)
    cv2.line(img, (x2, y1), (x2 - cl, y1), color, thickness, cv2.LINE_AA)
    cv2.line(img, (x2, y1), (x2, y1 + cl), color, thickness, cv2.LINE_AA)
    cv2.line(img, (x1, y2), (x1 + cl, y2), color, thickness, cv2.LINE_AA)
    cv2.line(img, (x1, y2), (x1, y2 - cl), color, thickness, cv2.LINE_AA)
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


# ----------------------------------------------------------------------
# Aggressive Pause Trimmer & Frame-Accurate A/V Prep
# ----------------------------------------------------------------------
def _extract_pause_trimmed_segment(
    source_video_path: Path,
    segment: HighlightSegment,
    out_mp4: Path,
    fps_target: int,
    max_pause_sec: float = 0.65,
) -> list[CaptionChunk]:
    """Extract segment to out_mp4 while aggressively collapsing long silent pauses (>0.65s).

    Returns caption chunks remapped to the compacted timeline so A/V and captions stay locked.
    """
    if not segment.captions:
        run_ffmpeg(
            [
                "-ss",
                f"{segment.start_sec:.3f}",
                "-t",
                f"{segment.duration_sec:.3f}",
                "-i",
                str(source_video_path),
                "-r",
                str(fps_target),
                "-af",
                "aresample=48000:async=1:first_pts=0",
                "-c:v",
                "libx264",
                "-preset",
                "veryfast",
                "-crf",
                "17",
                "-c:a",
                "aac",
                "-b:a",
                "192k",
                "-ar",
                "48000",
                "-ac",
                "2",
                str(out_mp4),
            ]
        )
        return []

    # Merge adjacent speech windows with 0.18s padding, keeping pauses <= max_pause_sec
    pad = 0.18
    raw_spans: list[tuple[float, float]] = []
    for c in segment.captions:
        s = max(0.0, c.start - pad)
        e = min(segment.duration_sec, c.end + pad)
        if raw_spans and s - raw_spans[-1][1] <= max_pause_sec:
            raw_spans[-1] = (raw_spans[-1][0], max(raw_spans[-1][1], e))
        else:
            raw_spans.append((s, e))

    # Avoid tiny micro-cuts if total kept span is almost the whole clip or >12 pieces
    if len(raw_spans) <= 1 or len(raw_spans) > 12:
        run_ffmpeg(
            [
                "-ss",
                f"{segment.start_sec:.3f}",
                "-t",
                f"{segment.duration_sec:.3f}",
                "-i",
                str(source_video_path),
                "-r",
                str(fps_target),
                "-af",
                "aresample=48000:async=1:first_pts=0",
                "-c:v",
                "libx264",
                "-preset",
                "veryfast",
                "-crf",
                "17",
                "-c:a",
                "aac",
                "-b:a",
                "192k",
                "-ar",
                "48000",
                "-ac",
                "2",
                str(out_mp4),
            ]
        )
        return list(segment.captions)

    # Trim & concat active speech sub-spans frame-accurately in FFmpeg
    info = probe_media_info(source_video_path)
    has_audio = bool(info["has_audio"])
    filter_parts: list[str] = []
    concat_inputs: list[str] = []
    remapped_offsets: list[tuple[float, float, float]] = []
    out_cursor = 0.0

    for idx, (rel_s, rel_e) in enumerate(raw_spans):
        abs_s = segment.start_sec + rel_s
        abs_e = segment.start_sec + rel_e
        dur = max(0.25, abs_e - abs_s)
        remapped_offsets.append((rel_s, rel_e, out_cursor))
        out_cursor += dur

        filter_parts.append(
            f"[0:v]trim=start={abs_s:.3f}:end={abs_e:.3f},setpts=PTS-STARTPTS[v{idx}]"
        )
        if has_audio:
            filter_parts.append(
                f"[0:a]atrim=start={abs_s:.3f}:end={abs_e:.3f},asetpts=PTS-STARTPTS,"
                f"aresample=48000:async=1:first_pts=0[a{idx}]"
            )
            concat_inputs.append(f"[v{idx}][a{idx}]")
        else:
            concat_inputs.append(f"[v{idx}]")

    n = len(raw_spans)
    if has_audio:
        filter_parts.append(f"{''.join(concat_inputs)}concat=n={n}:v=1:a=1[vout][aout]")
        map_args = ["-map", "[vout]", "-map", "[aout]"]
    else:
        filter_parts.append(f"{''.join(concat_inputs)}concat=n={n}:v=1:a=0[vout]")
        map_args = ["-map", "[vout]"]

    run_ffmpeg(
        [
            "-i",
            str(source_video_path),
            "-filter_complex",
            ";".join(filter_parts),
            *map_args,
            "-r",
            str(fps_target),
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-crf",
            "17",
            "-c:a",
            "aac",
            "-b:a",
            "192k",
            "-ar",
            "48000",
            "-ac",
            "2",
            str(out_mp4),
        ]
    )

    # Remap CaptionChunk timestamps onto the compacted output timeline
    new_captions: list[CaptionChunk] = []
    for c in segment.captions:
        mid = 0.5 * (c.start + c.end)
        for sp_s, sp_e, new_base in remapped_offsets:
            if sp_s - 0.2 <= mid <= sp_e + 0.2:
                ns = max(0.0, new_base + (c.start - sp_s))
                ne = max(ns + 0.25, new_base + (c.end - sp_s))
                new_captions.append(CaptionChunk(ns, ne, c.hero_text, c.support_text))
                break
    return new_captions


class VideoEditor:
    """Renders 4:5 or 9:16 stylized short clips from a source video segment."""

    def __init__(self) -> None:
        self.tracker = FaceHeadTracker()
        self._caption_renderers: dict[int, CaptionRenderer] = {}
        self._vignettes: dict[tuple[int, int, float], np.ndarray] = {}

    def close(self) -> None:
        self.tracker.close()

    def _get_caption_renderer(self, out_w: int) -> CaptionRenderer:
        if out_w not in self._caption_renderers:
            self._caption_renderers[out_w] = CaptionRenderer(out_w=out_w)
        return self._caption_renderers[out_w]

    def _get_vignette(self, w: int, h: int, strength: float) -> np.ndarray:
        key = (w, h, round(strength, 2))
        if key not in self._vignettes:
            self._vignettes[key] = _create_vignette_mask(w, h, strength=strength)
        return self._vignettes[key]

    def _find_active_caption(
        self, captions: list[CaptionChunk], t_rel: float
    ) -> tuple[int, Optional[CaptionChunk]]:
        for idx, c in enumerate(captions):
            if c.start <= t_rel <= c.end:
                return idx, c
        return 0, None

    def render_short_clip(
        self,
        source_video_path: Path,
        segment: HighlightSegment,
        output_path: Path,
        style_preset: str = "neon_two_tier",
        channel_label: str = "AUTO",
        bgm_path: Optional[Path] = None,
        bgm_volume: float = 0.10,
        aspect_ratio: str = "9:16",
        fps_target: int = 30,
        trim_pauses: bool = True,
        watermark_text: str = "",
        hook_banner_text: str = "",
    ) -> Path:
        """Cut, pause-trim, face-track, grade, zoom, render preset & captions, unsharp, loudnorm -16 LUFS."""
        out_w, out_h = OUT_DIMS.get(aspect_ratio, (OUT_W, OUT_H))
        fps_out = 60 if (fps_target >= 60 or style_preset == "wishness_viral") else 30

        output_path.parent.mkdir(parents=True, exist_ok=True)
        temp_segment = output_path.with_name(f"{output_path.stem}_raw_seg.mp4")
        temp_video_only = output_path.with_name(f"{output_path.stem}_hud.mp4")

        # 1. Cut segment smoothly (keep continuous playback for cinema_clean_letterbox; pause-trim talking-head presets)
        should_trim_pauses = trim_pauses and (style_preset != "cinema_clean_letterbox")
        if should_trim_pauses:
            active_captions = _extract_pause_trimmed_segment(
                source_video_path, segment, temp_segment, fps_target=fps_out
            )
        else:
            run_ffmpeg(
                [
                    "-ss",
                    f"{segment.start_sec:.3f}",
                    "-t",
                    f"{segment.duration_sec:.3f}",
                    "-i",
                    str(source_video_path),
                    "-r",
                    str(fps_out),
                    "-af",
                    "aresample=48000:async=1:first_pts=0",
                    "-c:v",
                    "libx264",
                    "-preset",
                    "veryfast",
                    "-crf",
                    "17",
                    "-c:a",
                    "aac",
                    "-b:a",
                    "192k",
                    "-ar",
                    "48000",
                    "-ac",
                    "2",
                    str(temp_segment),
                ]
            )
            active_captions = list(segment.captions)

        # Beat timestamps for moody_attitude_cut
        beat_times: list[float] = []
        if style_preset == "moody_attitude_cut":
            seg_wav = output_path.with_name(f"{output_path.stem}_beats.wav")
            try:
                seg_info_pre = probe_media_info(temp_segment)
                if seg_info_pre["has_audio"]:
                    extract_wav_16k(temp_segment, seg_wav)
                    beat_times = _detect_beat_times(seg_wav, min_gap_sec=1.8)
            except Exception:
                pass
            finally:
                seg_wav.unlink(missing_ok=True)

        cap = cv2.VideoCapture(str(temp_segment))
        if not cap.isOpened():
            raise RuntimeError(f"Failed to open extracted segment {temp_segment}")

        src_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        src_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = float(cap.get(cv2.CAP_PROP_FPS) or fps_out)
        total_frames = max(1, int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or (segment.duration_sec * fps)))

        # Open FFmpeg rawvideo stdin pipe with unsharp=5:5:0.7 + CRF 19 HD output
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
            f"{out_w}x{out_h}",
            "-r",
            f"{fps_out}",
            "-i",
            "-",
            "-vf",
            "unsharp=5:5:0.7:5:5:0.0,format=yuv420p",
            "-c:v",
            "libx264",
            "-preset",
            "medium",
            "-crf",
            "19",
            "-pix_fmt",
            "yuv420p",
            str(temp_video_only),
        ]
        writer_proc = subprocess.Popen(
            ffmpeg_cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE
        )

        # Deterministic dust particles for dark_focus_hud
        rng = np.random.default_rng(42)
        n_dust = 45
        dust_x = rng.uniform(0, out_w, size=n_dust)
        dust_y = rng.uniform(0, out_h, size=n_dust)
        dust_vy = rng.uniform(-1.6, -0.4, size=n_dust)
        dust_r = rng.integers(1, 4, size=n_dust)

        smooth_cx = src_w / 2.0
        smooth_face: Optional[tuple[float, float, float, float]] = None
        frame_idx = 0
        cap_renderer = self._get_caption_renderer(out_w)
        wm_handle = watermark_text or f"@{re.sub(r'[^A-Za-z0-9_]', '', channel_label) or 'AutoClips'}"

        try:
            while True:
                ok, frame = cap.read()
                if not ok:
                    break

                t_rel = frame_idx / fps
                progress = min(1.0, frame_idx / float(total_frames))

                # Detect face every 2 frames (or every frame on cut-heavy dialogue presets)
                detect_stride = 2 if style_preset in ("clean_dialogue_cut", "recap_bold_caps") else 3
                if frame_idx % detect_stride == 0:
                    det = self.tracker.detect_primary_face(frame)
                    if det is not None:
                        fx, fy, fw, fh = det
                        cx = fx + fw / 2.0
                        # Snap immediately on camera cuts (>20% horizontal jump)
                        if abs(cx - smooth_cx) > (src_w * 0.20):
                            smooth_cx = 0.15 * smooth_cx + 0.85 * cx
                        else:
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

                if style_preset in CINEMATIC_PRESETS:
                    canvas = self._render_cinematic_preset_frame(
                        frame=frame,
                        src_w=src_w,
                        src_h=src_h,
                        out_w=out_w,
                        out_h=out_h,
                        smooth_cx=smooth_cx,
                        preset=style_preset,
                        t_rel=t_rel,
                        progress=progress,
                        beat_times=beat_times,
                    )
                    if style_preset == "neon_two_tier":
                        c_idx, active_cap = self._find_active_caption(active_captions, t_rel)
                        if active_cap:
                            patch = cap_renderer.render_caption_patch(
                                active_cap.hero_text, active_cap.support_text, style_preset, chunk_index=c_idx
                            )
                            _alpha_composite_bgra(canvas, patch, int(out_h * 0.68))
                    elif style_preset == "warm_serif_glow":
                        c_idx, active_cap = self._find_active_caption(active_captions, t_rel)
                        if active_cap:
                            patch = cap_renderer.render_caption_patch(
                                active_cap.hero_text, active_cap.support_text, style_preset
                            )
                            _alpha_composite_bgra(canvas, patch, int(out_h * 0.74))
                    elif style_preset == "recap_bold_caps":
                        c_idx, active_cap = self._find_active_caption(active_captions, t_rel)
                        if active_cap:
                            patch = cap_renderer.render_caption_patch(
                                active_cap.hero_text, active_cap.support_text, style_preset
                            )
                            _alpha_composite_bgra(canvas, patch, int(out_h * 0.62))
                    elif style_preset == "moody_attitude_cut":
                        wm = cap_renderer.render_watermark_patch(wm_handle, position="corner")
                        _alpha_composite_bgra(canvas, wm, out_h - 105)
                    elif style_preset == "clean_dialogue_cut":
                        wm = cap_renderer.render_watermark_patch(wm_handle, position="bottom_center")
                        _alpha_composite_bgra(canvas, wm, out_h - 115)
                    elif style_preset == "wishness_viral":
                        if t_rel <= 3.0:
                            hook_patch = cap_renderer.render_hook_banner_patch(
                                hook_banner_text or "Wait until the end 🤯"
                            )
                            _alpha_composite_bgra(canvas, hook_patch, int(out_h * 0.13))
                        c_idx, active_cap = self._find_active_caption(active_captions, t_rel)
                        if active_cap:
                            patch = cap_renderer.render_caption_patch(
                                active_cap.hero_text, active_cap.support_text, style_preset, chunk_index=c_idx
                            )
                            _alpha_composite_bgra(canvas, patch, int(out_h * 0.67))

                elif style_preset == "depth_node_hud":
                    canvas = self._render_style_b_frame(
                        frame, src_w, src_h, smooth_face, frame_idx, channel_label, out_w, out_h
                    )
                    _, active_cap = self._find_active_caption(active_captions, t_rel)
                    if active_cap:
                        patch = cap_renderer.render_caption_patch(
                            active_cap.hero_text, active_cap.support_text, style_preset
                        )
                        _alpha_composite_bgra(canvas, patch, int(out_h * 0.71))

                elif style_preset == "cinema_blur_split":
                    canvas = self._render_style_c_frame(
                        frame, src_w, src_h, smooth_cx, progress, channel_label, out_w, out_h
                    )
                    _, active_cap = self._find_active_caption(active_captions, t_rel)
                    if active_cap:
                        patch = cap_renderer.render_caption_patch(
                            active_cap.hero_text, active_cap.support_text, style_preset
                        )
                        _alpha_composite_bgra(canvas, patch, int(out_h * 0.70))

                elif style_preset == "cinema_clean_letterbox":
                    canvas, cap_anchor_y = self._render_cinema_clean_letterbox_frame(
                        frame, src_w, src_h, out_w, out_h
                    )
                    _, active_cap = self._find_active_caption(active_captions, t_rel)
                    if active_cap:
                        patch = cap_renderer.render_caption_patch(
                            active_cap.hero_text, active_cap.support_text, style_preset
                        )
                        _alpha_composite_bgra(canvas, patch, cap_anchor_y)
                    wm = cap_renderer.render_watermark_patch(wm_handle, position="bottom_center")
                    _alpha_composite_bgra(canvas, wm, out_h - 115)

                else:
                    # dark_focus_hud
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
                        out_w,
                        out_h,
                    )
                    _, active_cap = self._find_active_caption(active_captions, t_rel)
                    if active_cap:
                        patch = cap_renderer.render_caption_patch(
                            active_cap.hero_text, active_cap.support_text, style_preset
                        )
                        _alpha_composite_bgra(canvas, patch, int(out_h * 0.72))

                assert writer_proc.stdin is not None
                writer_proc.stdin.write(canvas.tobytes())
                frame_idx += 1

            if writer_proc.stdin:
                writer_proc.stdin.close()
                writer_proc.stdin = None
            stderr_bytes = writer_proc.stderr.read() if writer_proc.stderr else b""
            writer_proc.wait(timeout=420)
            if writer_proc.returncode != 0:
                raise RuntimeError(
                    f"FFmpeg rawvideo encode failed: {stderr_bytes.decode('utf-8', 'ignore')[-800:]}"
                )
        finally:
            cap.release()
            if writer_proc.poll() is None:
                writer_proc.kill()

        # 2. Mux video + -16 LUFS 48kHz stereo normalized audio (+ subtle BGM + SFX) with zero truncation
        seg_info = probe_media_info(temp_segment)
        has_bgm = bgm_path is not None and bgm_path.exists()
        sfx_wav: Optional[Path] = None
        if style_preset == "wishness_viral":
            sfx_wav = output_path.with_name(f"{output_path.stem}_sfx.wav")
            synthesize_wishness_sfx_wav(
                duration_sec=max(1.0, float(seg_info.get("duration") or segment.duration_sec)),
                output_wav=sfx_wav,
                include_ambient_piano=not has_bgm,
            )

        if seg_info["has_audio"] and has_bgm and sfx_wav and sfx_wav.exists():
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
                    "-i",
                    str(sfx_wav),
                    "-filter_complex",
                    (
                        "[1:a]aresample=48000:async=1:first_pts=0,aformat=channel_layouts=stereo[voice];"
                        "[2:a]aresample=48000:async=1:first_pts=0,aformat=channel_layouts=stereo,"
                        f"highpass=f=120,lowpass=f=5500,volume={bgm_volume:.2f}[bgm];"
                        "[3:a]aresample=48000:async=1:first_pts=0,aformat=channel_layouts=stereo,volume=0.32[sfx];"
                        "[voice][bgm][sfx]amix=inputs=3:duration=first:normalize=0,"
                        "loudnorm=I=-16:TP=-1.5:LRA=11[aout]"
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
        elif seg_info["has_audio"] and has_bgm:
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
                        "[1:a]aresample=48000:async=1:first_pts=0,aformat=channel_layouts=stereo[voice];"
                        "[2:a]aresample=48000:async=1:first_pts=0,aformat=channel_layouts=stereo,"
                        f"highpass=f=120,lowpass=f=5500,volume={bgm_volume:.2f}[bgm];"
                        "[voice][bgm]amix=inputs=2:duration=first:normalize=0,"
                        "loudnorm=I=-16:TP=-1.5:LRA=11[aout]"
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
        elif seg_info["has_audio"] and sfx_wav and sfx_wav.exists():
            run_ffmpeg(
                [
                    "-i",
                    str(temp_video_only),
                    "-i",
                    str(temp_segment),
                    "-i",
                    str(sfx_wav),
                    "-filter_complex",
                    (
                        "[1:a]aresample=48000:async=1:first_pts=0,aformat=channel_layouts=stereo[voice];"
                        "[2:a]aresample=48000:async=1:first_pts=0,aformat=channel_layouts=stereo,volume=0.35[sfx];"
                        "[voice][sfx]amix=inputs=2:duration=first:normalize=0,"
                        "loudnorm=I=-16:TP=-1.5:LRA=11[aout]"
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
                    "aresample=48000:async=1:first_pts=0,loudnorm=I=-16:TP=-1.5:LRA=11",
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

        for tmp in (temp_segment, temp_video_only, *( [sfx_wav] if sfx_wav else [] )):
            try:
                tmp.unlink(missing_ok=True)
            except OSError:
                pass

        return output_path

    def _render_cinematic_preset_frame(
        self,
        frame: np.ndarray,
        src_w: int,
        src_h: int,
        out_w: int,
        out_h: int,
        smooth_cx: float,
        preset: str,
        t_rel: float,
        progress: float,
        beat_times: list[float],
    ) -> np.ndarray:
        """Render frame for Presets A-E and wishness_viral with dynamic zoom & color grade."""
        # Compute dynamic zoom factor based on preset pacing
        if preset == "wishness_viral":
            # Fast @wishness.shorts pacing: alternating subtle punch-in zooms 105%->115% every 2.5s
            shot_idx = int(t_rel // 2.5)
            in_shot = (t_rel % 2.5) / 2.5
            zoom = (1.05 + 0.10 * in_shot) if (shot_idx % 2 == 0) else (1.10 + 0.05 * in_shot)
        elif preset == "recap_bold_caps":
            # Fast-paced shot change every 2.5s (1.00x vs 1.06x punch)
            shot_idx = int(t_rel // 2.5)
            zoom = 1.06 if (shot_idx % 2 == 1) else 1.00
        elif preset == "moody_attitude_cut":
            # Beat-synced impact zoom punch decaying smoothly
            zoom = 1.00
            for bt in beat_times:
                dt = t_rel - bt
                if 0.0 <= dt <= 0.45:
                    zoom = max(zoom, 1.00 + 0.06 * (1.0 - dt / 0.45))
                    break
            if zoom == 1.00:
                zoom = 1.0 + 0.04 * (0.5 - 0.5 * math.cos(progress * math.pi * 2.0))
        elif preset == "clean_dialogue_cut":
            # Subtle alternating shot-reverse-shot zoom on rapid dialogue cuts
            shot_idx = int(t_rel // 3.0)
            zoom = 1.04 if (shot_idx % 2 == 1) else 1.00
        else:
            # Smooth emotional zoom-in (1.00x -> 1.06x) across clip climax
            ease = 0.5 - 0.5 * math.cos(math.pi * min(1.0, progress * 1.15))
            zoom = 1.00 + 0.06 * ease

        target_ratio = out_w / float(out_h)
        base_crop_h = src_h
        base_crop_w = int(round(base_crop_h * target_ratio))
        if base_crop_w > src_w:
            base_crop_w = src_w
            base_crop_h = int(round(base_crop_w / target_ratio))

        crop_w = max(64, int(round(base_crop_w / zoom)))
        crop_h = max(64, int(round(base_crop_h / zoom)))

        x1 = int(round(smooth_cx - crop_w / 2.0))
        x1 = max(0, min(src_w - crop_w, x1))
        y1 = max(0, (src_h - crop_h) // 2)

        cropped = frame[y1 : y1 + crop_h, x1 : x1 + crop_w]
        canvas = cv2.resize(cropped, (out_w, out_h), interpolation=cv2.INTER_LANCZOS4)

        vig_strength = 0.58 if preset == "moody_attitude_cut" else (0.30 if preset == "clean_dialogue_cut" else 0.44)
        vignette = self._get_vignette(out_w, out_h, vig_strength)
        return _apply_cinematic_grade(canvas, preset, vignette)

    def _render_cinema_clean_letterbox_frame(
        self,
        frame: np.ndarray,
        src_w: int,
        src_h: int,
        out_w: int,
        out_h: int,
    ) -> tuple[np.ndarray, int]:
        """Clean full-width centered movie framing inside 9:16 dark canvas with top & bottom space."""
        canvas = np.full((out_h, out_w, 3), 10, dtype=np.uint8)
        aspect = src_h / float(max(src_w, 1))
        # Preserve wide cinema framing (~16:9 to ~4:3) so full actors/scene stay completely visible
        disp_h = int(round(out_w * aspect))
        disp_h = max(520, min(int(out_h * 0.46), disp_h))
        if disp_h % 2 == 1:
            disp_h += 1

        resized = cv2.resize(frame, (out_w, disp_h), interpolation=cv2.INTER_LANCZOS4)
        graded = _apply_cinematic_grade(resized, "clean_dialogue_cut", vignette=None)

        top_y = max(240, (out_h - disp_h) // 2 - 40)
        canvas[top_y : top_y + disp_h, :out_w] = graded
        # Subtle crisp matte border lines top and bottom of movie frame
        cv2.line(canvas, (0, top_y), (out_w, top_y), (38, 38, 44), 2)
        cv2.line(canvas, (0, top_y + disp_h), (out_w, top_y + disp_h), (38, 38, 44), 2)

        cap_anchor_y = min(out_h - 320, top_y + disp_h + 44)
        return canvas, cap_anchor_y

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
        out_w: int = OUT_W,
        out_h: int = OUT_H,
    ) -> np.ndarray:
        """HUD Style (dark_focus_hud): face-tracked reframe, vignette, dust, FOCUS HUD."""
        target_ratio = out_w / float(out_h)
        crop_h = src_h
        crop_w = int(round(crop_h * target_ratio))
        if crop_w > src_w:
            crop_w = src_w
            crop_h = int(round(crop_w / target_ratio))

        x1 = int(round(smooth_cx - crop_w / 2.0))
        x1 = max(0, min(src_w - crop_w, x1))
        y1 = max(0, (src_h - crop_h) // 2)

        cropped = frame[y1 : y1 + crop_h, x1 : x1 + crop_w]
        canvas = cv2.resize(cropped, (out_w, out_h), interpolation=cv2.INTER_LINEAR)

        vignette = self._get_vignette(out_w, out_h, 0.68)
        canvas = cv2.convertScaleAbs(canvas, alpha=1.10, beta=-10)
        canvas = np.clip(canvas.astype(np.float32) * vignette, 0, 255).astype(np.uint8)

        dust_y[:] = (dust_y + dust_vy) % out_h
        for idx in range(len(dust_x)):
            px = int(dust_x[idx])
            py = int(dust_y[idx])
            cv2.circle(canvas, (px, py), int(dust_r[idx]), (210, 210, 220), -1, cv2.LINE_AA)

        sx = out_w / float(crop_w)
        sy = out_h / float(crop_h)
        if smooth_face is not None:
            fx, fy, fw, fh = smooth_face
            box_x1 = int((fx - x1) * sx) - 18
            box_y1 = int((fy - y1) * sy) - 10
            box_x2 = int((fx + fw - x1) * sx) + 18
            box_y2 = int((fy + fh * 0.65 - y1) * sy) + 18
        else:
            box_x1, box_y1, box_x2, box_y2 = 380, int(out_h * 0.28), 700, int(out_h * 0.40)

        box_x1 = max(30, min(out_w - 140, box_x1))
        box_y1 = max(80, min(out_h - 360, box_y1))
        box_x2 = max(box_x1 + 90, min(out_w - 30, box_x2))
        box_y2 = max(box_y1 + 70, min(out_h - 260, box_y2))

        if frame_idx % 29 == 0:
            _draw_corner_brackets(canvas, box_x1 + 2, box_y1, box_x2 + 2, box_y2, (120, 120, 255), 2, 22)
        _draw_corner_brackets(canvas, box_x1, box_y1, box_x2, box_y2, (255, 255, 255), 3, 22)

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
        out_w: int = OUT_W,
        out_h: int = OUT_H,
    ) -> np.ndarray:
        """HUD Style (depth_node_hud): 16:9 centered on black canvas + red node tracking."""
        canvas = np.zeros((out_h, out_w, 3), dtype=np.uint8)
        box_w = out_w
        box_h = int(round(box_w * 9.0 / 16.0))
        y_top = (out_h - box_h) // 2

        resized = cv2.resize(frame, (box_w, box_h), interpolation=cv2.INTER_LINEAR)
        canvas[y_top : y_top + box_h, 0:box_w] = resized

        red = (45, 45, 245)
        dim_red = (35, 35, 165)
        white = (240, 240, 240)
        cv2.line(canvas, (40, y_top - 12), (out_w - 40, y_top - 12), dim_red, 1, cv2.LINE_AA)
        cv2.line(canvas, (40, y_top + box_h + 12), (out_w - 40, y_top + box_h + 12), dim_red, 1, cv2.LINE_AA)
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

        sx = box_w / float(src_w)
        sy = box_h / float(src_h)
        if smooth_face is not None:
            fx, fy, fw, fh = smooth_face
            bx1 = max(8, int(fx * sx))
            by1 = y_top + max(8, int(fy * sy))
            bx2 = min(out_w - 8, int((fx + fw) * sx))
            by2 = y_top + min(box_h - 8, int((fy + fh) * sy))
        else:
            bx1, by1, bx2, by2 = 430, y_top + 170, 650, y_top + 390

        _draw_corner_brackets(canvas, bx1, by1, bx2, by2, red, thickness=2, corner_len=18)
        cx_px = (bx1 + bx2) // 2
        cy_px = (by1 + by2) // 2
        cv2.circle(canvas, (cx_px, cy_px), 4, red, -1, cv2.LINE_AA)

        anchor = (min(out_w - 220, bx2 + 65), max(y_top + 40, by1 - 24))
        _draw_dashed_line(canvas, (bx2, by1), anchor, red, thickness=1, dash_len=8)
        _draw_dashed_line(canvas, (cx_px, by2), (cx_px, y_top + box_h + 12), dim_red, thickness=1, dash_len=8)
        cv2.circle(canvas, anchor, 4, white, -1, cv2.LINE_AA)

        cv2.putText(
            canvas,
            f"NODE_01 ({cx_px}, {cy_px})",
            (anchor[0] + 8, anchor[1] + 5),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            white,
            1,
            cv2.LINE_AA,
        )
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
        out_w: int = OUT_W,
        out_h: int = OUT_H,
    ) -> np.ndarray:
        """HUD Style (cinema_blur_split): Blurred backdrop + sharp 3:2 gold-framed window."""
        small_bg = cv2.resize(frame, (270, max(338, int(270 * out_h / out_w))), interpolation=cv2.INTER_AREA)
        blurred_bg = cv2.GaussianBlur(small_bg, (31, 31), 0)
        canvas = cv2.resize(blurred_bg, (out_w, out_h), interpolation=cv2.INTER_LINEAR)
        canvas = cv2.convertScaleAbs(canvas, alpha=0.38, beta=-12)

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
        sharp_win = cv2.convertScaleAbs(sharp_win, alpha=1.07, beta=-4)

        x_off = (out_w - win_w) // 2
        y_off = max(110, (out_h - win_h) // 2 - 80)

        cv2.rectangle(canvas, (x_off + 8, y_off + 10), (x_off + win_w + 8, y_off + win_h + 10), (8, 8, 10), -1)
        canvas[y_off : y_off + win_h, x_off : x_off + win_w] = sharp_win
        gold = (77, 200, 255)
        cv2.rectangle(canvas, (x_off - 2, y_off - 2), (x_off + win_w + 2, y_off + win_h + 2), gold, 2, cv2.LINE_AA)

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

        bar_w = int(win_w * max(0.0, min(1.0, progress)))
        cv2.rectangle(canvas, (x_off, y_off + win_h - 5), (x_off + win_w, y_off + win_h), (45, 45, 52), -1)
        if bar_w > 0:
            cv2.rectangle(canvas, (x_off, y_off + win_h - 5), (x_off + bar_w, y_off + win_h), gold, -1)

        return canvas
