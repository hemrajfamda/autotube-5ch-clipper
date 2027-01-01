# AutoTube 5-Channel Automation (VPS-Free | Minimum APIs)

A production-ready, **100% VPS-free** GitHub Actions automation system that discovers, clips, transcribes, edits, stages in Telegram, syncs to **Google Sheets**, and publishes **YouTube Shorts (daily)** and **16:9 Weekly Compilations (Sundays)** across **5 separate YouTube channels** using **ZERO paid AI/LLM APIs**.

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
| **Publishing & Sheets Sync** | **YouTube Data API v3** (`YT_REFRESH_TOKEN_CH1`..`CH5`) + **Google Sheets API v4** | Free |
| **Compute & Scheduler** | **GitHub Actions** (Public repo = unlimited free minutes) | Free |

---

## Managed Channels (`config/channels.json`)

1. **`ch1` — MrBeast Clips** (`style_preset`: `dark_focus_hud`, English, paused/disabled until connected)
2. **`ch2` — Indian Movies Clips** (`style_preset`: `cinema_clean_letterbox`, **Active**, Hindi Audio → Clean English Captions + BGM)
3. **`ch3` — Hollywood Movies Clips** (`style_preset`: `cinema_clean_letterbox`, English, disabled until connected)
4. **`ch4` — Bhakti & Spiritual Clips** (`style_preset`: `cinema_clean_letterbox`, Hindi → English Captions, disabled until connected)
5. **`ch5` — Global Trending Clips** (`style_preset`: `dark_focus_hud`, English, disabled until connected)

### Selectable Editing Presets
- **`cinema_clean_letterbox` (Default for Movies):** Full-width widescreen scene centered cleanly in 9:16 (`1080x1920`) with dark matte space above & below, smooth continuous flow (no glitch or choppy jumps), English captions cleanly underneath, and soft trending BGM.
- **5 Cinematic Presets (`cinematic_5`):** `neon_two_tier`, `warm_serif_glow`, `recap_bold_caps`, `moody_attitude_cut`, `clean_dialogue_cut`.
- **HUD Presets (`hud_3`):** `dark_focus_hud`, `depth_node_hud`, `cinema_blur_split`.

---

## Automated Schedule (`Asia/Kolkata` IST ↔ `UTC`)

| Workflow | IST Time | UTC Cron | Purpose |
| :--- | :--- | :--- | :--- |
| `discover_and_clip.yml` | Daily `08:00 AM IST` | `30 2 * * *` | Generates **10 Shorts/active channel**, stages in Telegram + syncs Sheet |
| `publish_slots.yml` (Slot 1) | Daily `09:00 AM IST` | `30 3 * * *` | Publishes Short #1 per active channel + Telegram live link |
| `publish_slots.yml` (Slot 2) | Daily `03:00 PM IST` | `30 9 * * *` | Publishes Short #2 per active channel + Telegram live link |
| `publish_slots.yml` (Slot 3) | Daily `06:00 PM IST` | `30 12 * * *` | Publishes Short #3 per active channel + Telegram live link |
| `weekly_long_compile.yml` | Sunday `05:00 PM IST` | `30 11 * * 0` | Compiles 5–6 unused clips into 16:9 ~3 min video + chapters |
| `publish_slots.yml` (Weekly) | Sunday `07:00 PM IST` | `30 13 * * 0` | Publishes Weekly Long-Form video per active channel |
| `telegram_bot.yml` | Every `15 mins` | `*/15 * * * *` | Polls & executes Telegram group control & verification commands |

---

## Telegram Control Commands

Send these inside your configured `TELEGRAM_GROUP_ID`:

- `/status` — 5-channel health, enabled/paused state, staged counts, next IST slot
- `/pending [ch1..ch5|all]` — Pending queue with scheduled IST slots (`09:00`, `15:00`, `18:00`) & Source URLs
- `/uploaded [ch1..ch5|all]` — Recently published YouTube links & timestamps
- `/schedule` — Full daily IST schedule overview across all 5 channels
- `/verify` — Live audit of Telegram, YouTube OAuth (`CH1..CH5`), Google Sheets & Cookies secrets
- `/sheet` — Sync live state immediately to Google Sheet & get direct link
- `/queue` — Quick list of upcoming staged videos
- `/pause <ch1..ch5|all>` / `/resume <ch1..ch5|all>` — Pause or resume any channel
- `/generate <ch1..ch5|all>` — Dispatch `discover_and_clip.yml` immediately
- `/compile_long <ch1..ch5|all>` — Dispatch `weekly_long_compile.yml` immediately
- `/upload_now <ch1..ch5|all>` — Dispatch `publish_slots.yml` immediately
- `/logs` — Show recent execution logs

---

## Setup Guide (English & Google Sheets Format)

### Step 1: Create Telegram Bot & Control Group
1. Message `@BotFather` on Telegram → `/newbot` → copy **`TELEGRAM_BOT_TOKEN`**.
2. Go to [my.telegram.org](https://my.telegram.org) → **API development tools** → copy **`TELEGRAM_API_ID`** and **`TELEGRAM_API_HASH`**.
3. Create a private Telegram Supergroup, add your bot as **Admin** (with message/pin/media permissions), and save the group ID (starts with `-100...`) → **`TELEGRAM_GROUP_ID`**.

### Step 2: Connect Google Sheet (Auto-Created Format!)
1. Create a blank Google Sheet and copy its **Sheet ID** (or full `https://docs.google.com/spreadsheets/d/<ID>/edit` URL) → save in GitHub Secrets as **`GOOGLE_SHEET_ID`**.
2. In [Google Cloud Console](https://console.cloud.google.com/), enable **Google Sheets API**, create a **Service Account** JSON key, paste its entire JSON into GitHub Secrets as **`GOOGLE_SERVICE_ACCOUNT_JSON`**, and **Share** your Google Sheet as **Editor** with that service account's `client_email`.
3. The pipeline automatically creates and syncs **3 tabs**:
   - `Queue_Schedule` (`Job ID`, `Channel ID`, `Channel Name`, `Niche`, `Video Type`, `Status`, `Scheduled Slot (IST)`, `Title`, `Style Preset`, `Duration (s)`, `Source Video URL`, `Telegram Msg ID`, `YouTube URL`, ...)
   - `Channel_Summary` (all 5 channels live status, targets, staged/published counts, next IST slot)
   - `Source_History` (every processed YouTube source URL to prevent duplicates)

### Step 3: Create Google Cloud OAuth Client & Channel Refresh Tokens
1. Enable **YouTube Data API v3** in Google Cloud Console and create an **OAuth 2.0 Client ID (Desktop app)** → copy **`YT_CLIENT_ID`** and **`YT_CLIENT_SECRET`**.
2. Run locally for each channel (`ch2` for Movies first, then `ch1..ch5`):
   ```bash
   pip install google-auth-oauthlib python-dotenv
   python scripts/get_youtube_refresh_token.py --channel ch2
   ```

### Step 4: Add GitHub Repository Secrets
Go to **GitHub Repo → Settings → Secrets and variables → Actions → New repository secret**:
- `TELEGRAM_BOT_TOKEN`, `TELEGRAM_API_ID`, `TELEGRAM_API_HASH`, `TELEGRAM_GROUP_ID`
- `GOOGLE_SHEET_ID`, `GOOGLE_SERVICE_ACCOUNT_JSON`
- `YT_CLIENT_ID`, `YT_CLIENT_SECRET`
- `YT_REFRESH_TOKEN_CH2` (plus `CH1`, `CH3`, `CH4`, `CH5` as you connect each channel)
- `SOURCE_COOKIES_TXT` *(optional — Netscape `cookies.txt` or JSON for `yt-dlp`)*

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
