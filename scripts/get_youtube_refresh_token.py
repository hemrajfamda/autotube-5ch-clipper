"""Helper script to generate YouTube OAuth2 refresh tokens for CH1..CH5.

Run locally once per YouTube channel when connecting your 5 channels:
  python scripts/get_youtube_refresh_token.py --channel ch1
"""

from __future__ import annotations

import argparse
import os
import sys

from dotenv import load_dotenv
from google_auth_oauthlib.flow import InstalledAppFlow

SCOPES = ["https://www.googleapis.com/auth/youtube.upload"]


def main() -> int:
    load_dotenv()
    parser = argparse.ArgumentParser(description="Generate YouTube OAuth2 Refresh Token")
    parser.add_argument("--channel", default="ch1", help="Label e.g. ch1..ch5")
    parser.add_argument("--client-id", default=os.getenv("YT_CLIENT_ID", ""))
    parser.add_argument("--client-secret", default=os.getenv("YT_CLIENT_SECRET", ""))
    args = parser.parse_args()

    if not args.client_id or not args.client_secret:
        print("Error: Provide --client-id and --client-secret or set YT_CLIENT_ID/YT_CLIENT_SECRET.")
        return 1

    client_config = {
        "installed": {
            "client_id": args.client_id,
            "client_secret": args.client_secret,
            "auth_uri": "https://accounts.google.com/o/oauth2/auth",
            "token_uri": "https://oauth2.googleapis.com/token",
            "redirect_uris": ["http://localhost"],
        }
    }

    flow = InstalledAppFlow.from_client_config(client_config, SCOPES)
    creds = flow.run_local_server(port=0, prompt="consent", access_type="offline")

    env_name = f"YT_REFRESH_TOKEN_{args.channel.upper()}"
    print("\n" + "=" * 60)
    print(f"Success! Save this in GitHub Secrets as {env_name}:")
    print(creds.refresh_token)
    print("=" * 60 + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
