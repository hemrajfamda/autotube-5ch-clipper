# AutoTube 5-Channel Automation (VPS-Free | Minimum APIs)

A production-ready, **100% VPS-free** GitHub Actions automation system that discovers, clips, face-tracks, transcribes, edits, stages in Telegram, and publishes **YouTube Shorts (daily)** and **16:9 Weekly Compilations (Sundays)** across **5 separate YouTube channels** using **ZERO paid LLM APIs and ZERO Google Sheets**.

---

## Strict Minimum-API Architecture

| Component | Tool / API Used | Cost |
| :--- | :--- | :--- |
| **Video Discovery & Download** | `yt-dlp` (+ optional `SOURCE_COOKIES_TXT`) | Free |
| **Transcription & Captions** | `faster-whisper` (local CPU `int8`) | Free |
| **Face/Head Tracking & HUD** | `opencv-python-headless` + `mediapipe` + `Pillow` | Free |
| **Video Cutting, Reframing & Stitching** | `FFmpeg` (`loudnorm`, `xfade`, `acrossfade`) | Free |
| **Titles, Descriptions, Hashtags & Chapters** | Local Python rule-based rewriter (`src/metadata_generator.py`) | Free |
| **Video Staging, Bot Control & Alerts** | **Telegram API** (Bot API + Telethon MTProto fallback) | Free |
| **Publishing** | **YouTube Data API v3** (`YT_REFRESH_TOKEN_CH1`..`CH5`) | Free |
| **Compute & Scheduler** | **GitHub Actions** (Public repo = unlimited free minutes) | Free |

---

## Managed Channels (`config/channels.json`)

1. **`ch1` — MrBeast Clips** (`style_preset`: `dark_focus_hud`, English)
2. **`ch2` — Indian Movies Clips** (`style_preset`: `depth_node_hud`, Hindi)
3. **`ch3` — Hollywood Movies Clips** (`style_preset`: `depth_node_hud`, English)
4. **`ch4` — Indian Trending Songs Clips** (`style_preset`: `dark_focus_hud`, Hindi)
5. **`ch5` — Global Trending Clips** (`style_preset`: `dark_focus_hud`, English)

### Two Selectable Editing Presets
- **Style A (`dark_focus_hud`):** 9:16 face-tracked vertical reframe, high-contrast dark vignette, floating dust particles, white `"FOCUS"` eye/face tracking viewfinder with scanline glow, and two-tier captions (bold red uppercase hero line + white supporting line).
- **Style B (`depth_node_hud`):** 16:9 widescreen frame centered on a 9:16 black canvas, thin red face/head corner brackets with dashed node lines & live `(x, y)` coordinates, and red/white editorial kinetic typography.

---

## Automated Schedule (`Asia/Kolkata` IST ↔ `UTC`)

| Workflow | IST Time | UTC Cron | Purpose |
| :--- | :--- | :--- | :--- |
| `discover_and_clip.yml` | Daily `01:45 AM IST` | `15 20 * * *` | Generates 10 Shorts/channel (50/day), stages in Telegram |
| `publish_slots.yml` (Slot 1) | Daily `09:00 AM IST` | `30 3 * * *` | Publishes Short #1 per channel (5 uploads) |
| `publish_slots.yml` (Slot 2) | Daily `03:00 PM IST` | `30 9 * * *` | Publishes Short #2 per channel (5 uploads) |
| `publish_slots.yml` (Slot 3) | Daily `06:00 PM IST` | `30 12 * * *` | Publishes Short #3 per channel (5 uploads) |
| `weekly_long_compile.yml` | Sunday `05:00 PM IST` | `30 11 * * 0` | Compiles 5–6 unused clips into 16:9 ~3 min video + chapters |
| `publish_slots.yml` (Weekly) | Sunday `07:00 PM IST` | `30 13 * * 0` | Publishes Weekly Long-Form video per channel |
| `telegram_bot.yml` | Every `15 mins` | `*/15 * * * *` | Polls & executes Telegram group control commands |

---

## Telegram Control Commands

Send these inside your configured `TELEGRAM_GROUP_ID`:

- `/status` — Channel health, paused state, staged counts, today's publish progress
- `/queue` — Upcoming staged Shorts & Long-Form videos
- `/pause <ch1..ch5|all>` — Pause generation & publishing for a channel
- `/resume <ch1..ch5|all>` — Resume a channel
- `/generate <ch1..ch5|all>` — Dispatch `discover_and_clip.yml` immediately
- `/compile_long <ch1..ch5|all>` — Dispatch `weekly_long_compile.yml` immediately
- `/upload_now <ch1..ch5|all>` — Dispatch `publish_slots.yml` immediately
- `/logs` — Show recent execution logs

---

## Setup Guide (English)

### Step 1: Create Telegram Bot & Control Group
1. Message `@BotFather` on Telegram → `/newbot` → copy **`TELEGRAM_BOT_TOKEN`**.
2. Go to [my.telegram.org](https://my.telegram.org) → **API development tools** → copy **`TELEGRAM_API_ID`** and **`TELEGRAM_API_HASH`**.
3. Create a private Telegram Supergroup, add your bot as **Admin** (with message/pin/media permissions), send a test message, and get the group ID (starts with `-100...`) → **`TELEGRAM_GROUP_ID`**.

### Step 2: Create Google Cloud OAuth Client & 5 Refresh Tokens
1. Open [Google Cloud Console](https://console.cloud.google.com/) → create a project → enable **YouTube Data API v3**.
2. Configure **OAuth Consent Screen** (External, add your Google accounts as Test Users while in Testing mode, or publish app).
3. Create **OAuth 2.0 Client ID** (Application type: **Desktop app**) → copy **`YT_CLIENT_ID`** and **`YT_CLIENT_SECRET`**.
4. Run the included helper script locally once for each of your 5 YouTube channels:
   ```bash
   pip install google-auth-oauthlib python-dotenv
   python scripts/get_youtube_refresh_token.py --channel ch1
   python scripts/get_youtube_refresh_token.py --channel ch2
   python scripts/get_youtube_refresh_token.py --channel ch3
   python scripts/get_youtube_refresh_token.py --channel ch4
   python scripts/get_youtube_refresh_token.py --channel ch5
   ```
   *(Sign in with the respective Google/Brand account for each channel when the browser opens.)*

### Step 3: Add GitHub Repository Secrets
Go to **GitHub Repo → Settings → Secrets and variables → Actions → New repository secret** and add **ONLY**:
- `TELEGRAM_BOT_TOKEN`
- `TELEGRAM_API_ID`
- `TELEGRAM_API_HASH`
- `TELEGRAM_GROUP_ID`
- `YT_CLIENT_ID`
- `YT_CLIENT_SECRET`
- `YT_REFRESH_TOKEN_CH1`
- `YT_REFRESH_TOKEN_CH2`
- `YT_REFRESH_TOKEN_CH3`
- `YT_REFRESH_TOKEN_CH4`
- `YT_REFRESH_TOKEN_CH5`
- `SOURCE_COOKIES_TXT` *(optional — paste Netscape `cookies.txt` text if `yt-dlp` hits age/bot checks)*

Also ensure **Settings → Actions → General → Workflow permissions** is set to **Read and write permissions** so GitHub Actions can commit `state/queue.json` and `state/history.json`.

---

## स्टेप-बाय-स्टेप सेटअप गाइड (हिंदी में)

यह सिस्टम **बिना किसी VPS** और **बिना किसी Paid AI API** के 100% फ्री GitHub Actions पर चलता है। वीडियो की एडिटिंग, फेस-ट्रैकिंग, कैप्शन और टाइटल/डिस्क्रिप्शन सब कुछ GitHub Actions के अंदर ही लोकल Open-Source टूल्स (`FFmpeg`, `faster-whisper`, `OpenCV`, `MediaPipe`) से होता है।

### स्टेप 1: Telegram Bot और Group जोड़ें
1. Telegram में `@BotFather` से नया Bot बनाएं और **`TELEGRAM_BOT_TOKEN`** सेव करें।
2. `my.telegram.org` पर जाकर **`TELEGRAM_API_ID`** और **`TELEGRAM_API_HASH`** निकालें (बड़ी Long-Form वीडियो डाउनलोड/अपलोड के लिए)।
3. एक Telegram Group बनाएं, उसमें अपने Bot को **Admin** बनाएं, और ग्रुप की ID (`-100...`) को **`TELEGRAM_GROUP_ID`** में सेव करें।

### स्टेप 2: YouTube के 5 चैनलों को Connect करें
1. Google Cloud Console में **YouTube Data API v3** Enable करें और एक **Desktop App OAuth Client** बनाकर `YT_CLIENT_ID` व `YT_CLIENT_SECRET` लें।
2. अपने कंप्यूटर पर यह कमांड चलाकर पांचों चैनलों के लिए अलग-अलग Refresh Token जनरेट करें:
   ```bash
   python scripts/get_youtube_refresh_token.py --channel ch1
   python scripts/get_youtube_refresh_token.py --channel ch2
   python scripts/get_youtube_refresh_token.py --channel ch3
   python scripts/get_youtube_refresh_token.py --channel ch4
   python scripts/get_youtube_refresh_token.py --channel ch5
   ```
   *(हर बार ब्राउज़र में उस चैनल का सही YouTube/Brand अकाउंट चुनें।)*

### स्टेप 3: GitHub Secrets में सारी Keys डालें
अपने GitHub रिपॉजिटरी के **Settings → Secrets and variables → Actions** में ऊपर दी गई सभी 11–12 Keys डालें।
साथ ही **Settings → Actions → General → Workflow permissions** में **Read and write permissions** को ऑन करें ताकि `state/queue.json` और `state/history.json` अपने आप अपडेट हो सकें।

### स्टेप 4: चैनल कस्टमाइज़ कैसे करें?
हर चैनल के सर्च क्वेरी, सोर्स चैनल URL, एडिटिंग स्टाइल (`dark_focus_hud` या `depth_node_hud`), भाषा (`en`/`hi`), और हैशटैग बदलने के लिए सिर्फ [`config/channels.json`](config/channels.json) को एडिट करें।

### स्टेप 5: टेस्ट रन (Manual Trigger)
1. **Actions → Daily Discover & Clip Shorts → Run workflow** (चैनल `ch1` और limit `1` डालकर टेस्ट करें)।
2. वीडियो आपके Telegram ग्रुप में आ जाएगा।
3. **Actions → Publish YouTube Slots → Run workflow** से YouTube अपलोड वेरीफाई करें (या टेस्टिंग के लिए `channels.json` में `"privacy_status": "private"` रखें)।

---

## Local Development & Testing

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env

# Run unit tests
pytest -v

# Dry-run generation locally (zero YouTube/Telegram mutations)
DRY_RUN=true python -m src.main --mode generate --channel ch1 --limit 1
```
