"""Shared utilities: IST timezone helpers, logging, FFmpeg runners, and retry logic."""

from __future__ import annotations

import functools
import logging
import os
import subprocess
import time
from datetime import datetime
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Any, Callable, Iterable, Optional, TypeVar
from zoneinfo import ZoneInfo

IST = ZoneInfo("Asia/Kolkata")
UTC = ZoneInfo("UTC")

T = TypeVar("T")

REPO_ROOT = Path(__file__).resolve().parent.parent
LOG_DIR = REPO_ROOT / "logs"
LOG_FILE = LOG_DIR / "pipeline.log"


def now_ist() -> datetime:
    """Return current timezone-aware datetime in Asia/Kolkata (IST)."""
    return datetime.now(tz=IST)


def now_ist_iso() -> str:
    """Return current IST timestamp as ISO-8601 string."""
    return now_ist().isoformat(timespec="seconds")


def today_ist_str() -> str:
    """Return current IST date as YYYY-MM-DD."""
    return now_ist().strftime("%Y-%m-%d")


def iso_week_ist_str() -> str:
    """Return current IST ISO year-week string (e.g. 2026-W53)."""
    iso = now_ist().isocalendar()
    return f"{iso.year}-W{iso.week:02d}"


def get_logger(name: str) -> logging.Logger:
    """Return a configured logger writing to console and rotating log file."""
    logger = logging.getLogger(name)
    if logger.handlers:
        return logger

    level_name = os.getenv("LOG_LEVEL", "INFO").upper()
    level = getattr(logging, level_name, logging.INFO)
    logger.setLevel(level)

    fmt = logging.Formatter(
        "%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    stream_handler = logging.StreamHandler()
    stream_handler.setFormatter(fmt)
    logger.addHandler(stream_handler)

    try:
        LOG_DIR.mkdir(parents=True, exist_ok=True)
        file_handler = RotatingFileHandler(
            LOG_FILE, maxBytes=2 * 1024 * 1024, backupCount=3, encoding="utf-8"
        )
        file_handler.setFormatter(fmt)
        logger.addHandler(file_handler)
    except OSError:
        pass

    logger.propagate = False
    return logger


def retry_call(
    func: Callable[..., T],
    *args: Any,
    max_attempts: int = 3,
    base_delay: float = 2.0,
    exceptions: tuple[type[BaseException], ...] = (Exception,),
    logger: Optional[logging.Logger] = None,
    **kwargs: Any,
) -> T:
    """Execute func with exponential backoff retries."""
    attempt = 1
    while True:
        try:
            return func(*args, **kwargs)
        except exceptions as exc:
            if attempt >= max_attempts:
                raise
            sleep_sec = base_delay * (2 ** (attempt - 1))
            if logger:
                logger.warning(
                    "Attempt %d/%d failed (%s). Retrying in %.1fs...",
                    attempt,
                    max_attempts,
                    exc,
                    sleep_sec,
                )
            time.sleep(sleep_sec)
            attempt += 1


def retry_decorator(
    max_attempts: int = 3,
    base_delay: float = 2.0,
    exceptions: tuple[type[BaseException], ...] = (Exception,),
) -> Callable[[Callable[..., T]], Callable[..., T]]:
    """Decorator version of retry_call."""

    def decorator(fn: Callable[..., T]) -> Callable[..., T]:
        @functools.wraps(fn)
        def wrapper(*args: Any, **kwargs: Any) -> T:
            log = get_logger(fn.__module__)
            return retry_call(
                fn,
                *args,
                max_attempts=max_attempts,
                base_delay=base_delay,
                exceptions=exceptions,
                logger=log,
                **kwargs,
            )

        return wrapper

    return decorator


def run_command(
    cmd: Iterable[str],
    timeout: Optional[int] = None,
    check: bool = True,
) -> subprocess.CompletedProcess[str]:
    """Run an external command safely and capture text output."""
    cmd_list = [str(part) for part in cmd]
    proc = subprocess.run(
        cmd_list,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        timeout=timeout,
    )
    if check and proc.returncode != 0:
        stderr_tail = (proc.stderr or "").strip()[-1500:]
        raise RuntimeError(
            f"Command failed ({proc.returncode}): {' '.join(cmd_list[:6])}...\n{stderr_tail}"
        )
    return proc


def run_ffmpeg(args: list[str], timeout: Optional[int] = 900) -> None:
    """Invoke ffmpeg with standard non-interactive flags."""
    cmd = ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", *args]
    run_command(cmd, timeout=timeout, check=True)


def probe_media_info(path: str | Path) -> dict[str, Any]:
    """Return width, height, duration, and has_audio via ffprobe."""
    import json

    cmd = [
        "ffprobe",
        "-v",
        "quiet",
        "-print_format",
        "json",
        "-show_format",
        "-show_streams",
        str(path),
    ]
    proc = run_command(cmd, timeout=60, check=True)
    data = json.loads(proc.stdout or "{}")
    width, height = 0, 0
    has_audio = False
    for stream in data.get("streams", []):
        if stream.get("codec_type") == "video" and width == 0:
            width = int(stream.get("width", 0) or 0)
            height = int(stream.get("height", 0) or 0)
        elif stream.get("codec_type") == "audio":
            has_audio = True
    duration = float(data.get("format", {}).get("duration", 0.0) or 0.0)
    return {
        "width": width,
        "height": height,
        "duration": duration,
        "has_audio": has_audio,
    }


def find_font_path(bold: bool = True) -> Optional[str]:
    """Locate an installed TrueType font suitable for crisp video typography."""
    bold_candidates = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
        "/usr/share/fonts/truetype/freefont/FreeSansBold.ttf",
        "/usr/share/fonts/truetype/noto/NotoSans-Bold.ttf",
    ]
    regular_candidates = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
        "/usr/share/fonts/truetype/freefont/FreeSans.ttf",
    ]
    candidates = bold_candidates if bold else regular_candidates
    for path in candidates:
        if os.path.exists(path):
            return path
    # Fallback search
    for root in ("/usr/share/fonts", "/System/Library/Fonts"):
        if not os.path.isdir(root):
            continue
        for dirpath, _, filenames in os.walk(root):
            for fname in sorted(filenames):
                if fname.lower().endswith(".ttf"):
                    if bold and "bold" in fname.lower():
                        return os.path.join(dirpath, fname)
                    if not bold:
                        return os.path.join(dirpath, fname)
    return None


def find_devanagari_font_path() -> Optional[str]:
    """Locate an installed Devanagari-capable TrueType/OpenType font for Hindi captions."""
    candidates = [
        "/usr/share/fonts/truetype/lohit-devanagari/Lohit-Devanagari.ttf",
        "/usr/share/fonts/truetype/samyak-fonts/Samyak-Devanagari.ttf",
        "/usr/share/fonts/truetype/noto/NotoSansDevanagari-Bold.ttf",
        "/usr/share/fonts/truetype/noto/NotoSansDevanagari-Regular.ttf",
        "/usr/share/fonts/truetype/Gargi/Gargi.ttf",
    ]
    for path in candidates:
        if os.path.exists(path):
            return path
    for root in ("/usr/share/fonts",):
        if not os.path.isdir(root):
            continue
        for dirpath, _, filenames in os.walk(root):
            for fname in sorted(filenames):
                low = fname.lower()
                if low.endswith((".ttf", ".otf")) and any(
                    k in low for k in ("deva", "hindi", "lohit", "gargi", "nakula", "sarai")
                ):
                    return os.path.join(dirpath, fname)
    return find_font_path(bold=True)


def find_editorial_font(name_keywords: tuple[str, ...]) -> Optional[str]:
    """Locate a specific editorial TrueType font from /usr/local/share/fonts/editorial or system fonts."""
    roots = ("/usr/local/share/fonts/editorial", "/usr/share/fonts", "/System/Library/Fonts")
    for root in roots:
        if not os.path.isdir(root):
            continue
        all_files: list[str] = []
        for dirpath, _, filenames in os.walk(root):
            for fname in sorted(filenames):
                if fname.lower().endswith((".ttf", ".otf")):
                    all_files.append(os.path.join(dirpath, fname))
        for kw in name_keywords:
            kw_low = kw.lower()
            for fpath in all_files:
                if kw_low in os.path.basename(fpath).lower():
                    return fpath
    return find_font_path(bold=True)


