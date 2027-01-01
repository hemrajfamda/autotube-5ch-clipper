"""YouTube source discovery and downloading via yt-dlp + optional SOURCE_COOKIES_TXT."""

from __future__ import annotations

import os
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator, Optional

import yt_dlp

from src.config import ChannelConfig
from src.state_manager import StateManager
from src.utils import get_logger

logger = get_logger(__name__)


@contextmanager
def temporary_cookies_file(work_dir: Path) -> Iterator[Optional[Path]]:
    """Write SOURCE_COOKIES_TXT env var to a temporary file and remove on exit."""
    cookies_raw = os.getenv("SOURCE_COOKIES_TXT", "").strip()
    if not cookies_raw:
        yield None
        return

    cookie_path = work_dir / "yt_source_cookies.txt"
    cookie_path.write_text(cookies_raw + "\n", encoding="utf-8")
    try:
        yield cookie_path
    finally:
        try:
            cookie_path.unlink(missing_ok=True)
        except OSError:
            pass


class SourceFetcher:
    """Discovers and downloads fresh source videos for a channel via yt-dlp."""

    def __init__(self, state_manager: StateManager, work_dir: Path) -> None:
        self.state = state_manager
        self.work_dir = Path(work_dir)

    def _base_ydl_opts(self, cookie_file: Optional[Path]) -> dict[str, Any]:
        opts: dict[str, Any] = {
            "quiet": True,
            "no_warnings": True,
            "ignoreerrors": True,
            "nocheckcertificate": True,
        }
        if cookie_file and cookie_file.exists():
            opts["cookiefile"] = str(cookie_file)
        return opts

    def discover_candidates(
        self,
        channel: ChannelConfig,
        cookie_file: Optional[Path] = None,
        max_candidates: int = 8,
    ) -> list[dict[str, Any]]:
        """Discover unprocessed candidate videos from channel URLs and search queries."""
        sources_cfg = channel.sources or {}
        channel_urls: list[str] = sources_cfg.get("channel_urls", [])
        search_queries: list[str] = sources_cfg.get("search_queries", [])
        prefer_search: bool = bool(sources_cfg.get("prefer_search", False))
        min_dur = int(sources_cfg.get("min_source_duration_sec", 90))
        max_dur = int(sources_cfg.get("max_source_duration_sec", 2700))

        search_targets = [f"ytsearch10:{query}" for query in search_queries]
        if prefer_search:
            targets: list[str] = [*search_targets, *channel_urls]
        else:
            targets = [*channel_urls, *search_targets]

        seen_ids: set[str] = set()
        candidates: list[dict[str, Any]] = []

        flat_opts = self._base_ydl_opts(cookie_file)
        flat_opts.update(
            {
                "extract_flat": "in_playlist",
                "playlistend": 12,
                "skip_download": True,
            }
        )

        with yt_dlp.YoutubeDL(flat_opts) as ydl:
            for target in targets:
                if len(candidates) >= max_candidates:
                    break
                try:
                    info = ydl.extract_info(target, download=False)
                except Exception as exc:
                    logger.warning("Discovery failed for '%s': %s", target, exc)
                    continue
                if not info:
                    continue
                entries = info.get("entries") or [info]
                for entry in entries:
                    if not entry:
                        continue
                    vid = entry.get("id")
                    if not vid or vid in seen_ids:
                        continue
                    seen_ids.add(vid)

                    if self.state.is_source_processed(vid):
                        continue
                    if entry.get("is_live") or entry.get("live_status") == "is_live":
                        continue

                    duration = entry.get("duration")
                    if duration is not None:
                        if duration < min_dur or duration > max_dur:
                            continue

                    url = entry.get("webpage_url") or entry.get("url")
                    if url and not url.startswith("http"):
                        url = f"https://www.youtube.com/watch?v={vid}"
                    if not url:
                        url = f"https://www.youtube.com/watch?v={vid}"

                    candidates.append(
                        {
                            "source_video_id": vid,
                            "title": entry.get("title") or f"Video {vid}",
                            "url": url,
                            "duration": duration,
                            "uploader": entry.get("uploader") or channel.name,
                        }
                    )
                    if len(candidates) >= max_candidates:
                        break

        logger.info(
            "Discovered %d unprocessed candidate source(s) for %s.",
            len(candidates),
            channel.id,
        )
        return candidates

    def download_video(
        self,
        channel: ChannelConfig,
        candidate: dict[str, Any],
        cookie_file: Optional[Path] = None,
    ) -> Optional[dict[str, Any]]:
        """Download a candidate source video up to 1080p MP4."""
        vid = candidate["source_video_id"]
        dest_dir = self.work_dir / "sources" / channel.id
        dest_dir.mkdir(parents=True, exist_ok=True)
        out_tmpl = str(dest_dir / f"{vid}.%(ext)s")

        dl_opts = self._base_ydl_opts(cookie_file)
        dl_opts.update(
            {
                "format": (
                    "bestvideo[height<=1080][ext=mp4]+bestaudio[ext=m4a]/"
                    "best[height<=1080][ext=mp4]/best[height<=1080]/best"
                ),
                "merge_output_format": "mp4",
                "outtmpl": out_tmpl,
                "noplaylist": True,
                "retries": 3,
                "fragment_retries": 3,
            }
        )

        try:
            with yt_dlp.YoutubeDL(dl_opts) as ydl:
                info = ydl.extract_info(candidate["url"], download=True)
                if not info:
                    return None
                filename = ydl.prepare_filename(info)
                mp4_path = Path(filename).with_suffix(".mp4")
                local_path = mp4_path if mp4_path.exists() else Path(filename)
                if not local_path.exists():
                    matches = list(dest_dir.glob(f"{vid}.*"))
                    if not matches:
                        return None
                    local_path = matches[0]

                return {
                    "source_video_id": vid,
                    "title": info.get("title") or candidate["title"],
                    "url": info.get("webpage_url") or candidate["url"],
                    "duration": float(info.get("duration") or candidate.get("duration") or 0.0),
                    "uploader": info.get("uploader") or candidate.get("uploader") or channel.name,
                    "local_path": str(local_path),
                }
        except Exception as exc:
            logger.warning("Download failed for %s (%s): %s", vid, candidate["url"], exc)
            return None

    def fetch_background_music(
        self,
        channel: ChannelConfig,
        cookie_file: Optional[Path] = None,
    ) -> Optional[Path]:
        """Download a subtle trending instrumental BGM audio track for the channel via yt-dlp."""
        bgm_queries: list[str] = (channel.sources or {}).get("bgm_queries", [])
        if not bgm_queries:
            return None

        bgm_dir = self.work_dir / "bgm"
        bgm_dir.mkdir(parents=True, exist_ok=True)
        existing = list(bgm_dir.glob(f"{channel.id}_bgm.*"))
        if existing:
            return existing[0]

        flat_opts = self._base_ydl_opts(cookie_file)
        flat_opts.update({"extract_flat": "in_playlist", "skip_download": True})

        chosen_url: Optional[str] = None
        chosen_id: Optional[str] = None
        with yt_dlp.YoutubeDL(flat_opts) as ydl:
            for q in bgm_queries:
                try:
                    info = ydl.extract_info(f"ytsearch5:{q}", download=False)
                except Exception as exc:
                    logger.debug("BGM search failed for '%s': %s", q, exc)
                    continue
                for entry in (info or {}).get("entries") or []:
                    if not entry:
                        continue
                    dur = entry.get("duration")
                    if dur is not None and (dur < 40 or dur > 360):
                        continue
                    vid = entry.get("id")
                    if vid:
                        chosen_id = vid
                        chosen_url = f"https://www.youtube.com/watch?v={vid}"
                        break
                if chosen_url:
                    break

        if not chosen_url or not chosen_id:
            return None

        dl_opts = self._base_ydl_opts(cookie_file)
        dl_opts.update(
            {
                "format": "bestaudio[ext=m4a]/bestaudio/best",
                "outtmpl": str(bgm_dir / f"{channel.id}_bgm.%(ext)s"),
                "noplaylist": True,
                "retries": 2,
            }
        )
        try:
            with yt_dlp.YoutubeDL(dl_opts) as ydl:
                ydl.download([chosen_url])
            matches = list(bgm_dir.glob(f"{channel.id}_bgm.*"))
            if matches:
                logger.info("[%s] Fetched subtle BGM track (%s) -> %s", channel.id, chosen_id, matches[0].name)
                return matches[0]
        except Exception as exc:
            logger.warning("[%s] BGM download failed (%s); continuing without BGM.", channel.id, exc)
        return None
