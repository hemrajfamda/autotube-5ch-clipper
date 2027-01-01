"""Multi-Channel YouTube Data API v3 Uploader using per-channel OAuth refresh tokens."""

from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Any

from google.auth.transport.requests import Request
from google.oauth2.credentials import Credentials
from googleapiclient.discovery import build
from googleapiclient.errors import HttpError
from googleapiclient.http import MediaFileUpload

from src.config import ChannelConfig, is_dry_run
from src.utils import get_logger

logger = get_logger(__name__)

YOUTUBE_UPLOAD_SCOPE = ["https://www.googleapis.com/auth/youtube.upload"]
RETRIABLE_STATUS_CODES = {500, 502, 503, 504}


class YouTubeUploader:
    """Uploads Shorts and Long-Form videos to each of the 5 channels via YouTube Data API v3."""

    def __init__(self) -> None:
        self.client_id = os.getenv("YT_CLIENT_ID", "").strip()
        self.client_secret = os.getenv("YT_CLIENT_SECRET", "").strip()

    def has_credentials(self, channel: ChannelConfig) -> bool:
        refresh_token = os.getenv(channel.refresh_token_env, "").strip()
        return bool(self.client_id and self.client_secret and refresh_token)

    def _build_service(self, channel: ChannelConfig) -> Any:
        refresh_token = os.getenv(channel.refresh_token_env, "").strip()
        if not self.client_id or not self.client_secret:
            raise RuntimeError("YT_CLIENT_ID and YT_CLIENT_SECRET must be set.")
        if not refresh_token:
            raise RuntimeError(
                f"Missing OAuth refresh token in env var '{channel.refresh_token_env}' for {channel.name}."
            )

        creds = Credentials(
            token=None,
            refresh_token=refresh_token,
            token_uri="https://oauth2.googleapis.com/token",
            client_id=self.client_id,
            client_secret=self.client_secret,
            scopes=YOUTUBE_UPLOAD_SCOPE,
        )
        creds.refresh(Request())
        return build("youtube", "v3", credentials=creds, cache_discovery=False)

    def upload_video(
        self,
        channel: ChannelConfig,
        video_path: Path,
        title: str,
        description: str,
        tags: list[str],
        video_type: str = "SHORT",
    ) -> dict[str, str]:
        """Perform a resumable YouTube upload with exponential backoff retries."""
        if not video_path.exists():
            raise FileNotFoundError(f"Video file not found for upload: {video_path}")

        if is_dry_run():
            fake_id = f"DRYRUN_{channel.id}_{video_type.lower()}"
            url = (
                f"https://youtube.com/shorts/{fake_id}"
                if video_type.upper() == "SHORT"
                else f"https://www.youtube.com/watch?v={fake_id}"
            )
            logger.info("[DRY_RUN YouTube] Would upload '%s' to %s -> %s", title, channel.name, url)
            return {"youtube_video_id": fake_id, "youtube_url": url}

        youtube = self._build_service(channel)
        body = {
            "snippet": {
                "title": title[:100],
                "description": description[:5000],
                "tags": tags[:20],
                "categoryId": channel.category_id,
                "defaultLanguage": channel.language if channel.language != "auto" else "en",
            },
            "status": {
                "privacyStatus": channel.privacy_status,
                "selfDeclaredMadeForKids": False,
            },
        }

        media = MediaFileUpload(
            str(video_path),
            mimetype="video/mp4",
            chunksize=8 * 1024 * 1024,
            resumable=True,
        )

        request = youtube.videos().insert(
            part="snippet,status",
            body=body,
            media_body=media,
        )

        response = None
        retry_count = 0
        max_retries = 5
        while response is None:
            try:
                status, response = request.next_chunk()
                if status:
                    logger.info(
                        "[%s] Upload progress: %d%%",
                        channel.id,
                        int(status.progress() * 100),
                    )
            except HttpError as exc:
                if exc.resp.status in RETRIABLE_STATUS_CODES and retry_count < max_retries:
                    retry_count += 1
                    wait = 2 ** retry_count
                    logger.warning(
                        "[%s] YouTube API HTTP %s; retrying in %ds...",
                        channel.id,
                        exc.resp.status,
                        wait,
                    )
                    time.sleep(wait)
                else:
                    raise
            except Exception as exc:
                if retry_count < max_retries:
                    retry_count += 1
                    wait = 2 ** retry_count
                    logger.warning(
                        "[%s] Transient upload error (%s); retrying in %ds...",
                        channel.id,
                        exc,
                        wait,
                    )
                    time.sleep(wait)
                else:
                    raise

        video_id = response["id"]
        url = (
            f"https://youtube.com/shorts/{video_id}"
            if video_type.upper() == "SHORT"
            else f"https://www.youtube.com/watch?v={video_id}"
        )
        logger.info("[%s] Uploaded successfully: %s", channel.id, url)
        return {"youtube_video_id": video_id, "youtube_url": url}
