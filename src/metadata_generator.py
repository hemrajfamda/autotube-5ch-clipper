"""100% Local, Zero-API Metadata Rewriter for YouTube Shorts and Weekly Long-Form Videos."""

from __future__ import annotations

import hashlib
import re
from collections import Counter
from typing import Any

from src.config import ChannelConfig

STOPWORDS = {
    # English
    "the", "a", "an", "and", "or", "but", "if", "in", "on", "at", "to", "for",
    "of", "with", "by", "from", "is", "are", "was", "were", "be", "been", "being",
    "have", "has", "had", "do", "does", "did", "will", "would", "could", "should",
    "can", "may", "might", "this", "that", "these", "those", "it", "its", "i",
    "you", "he", "she", "we", "they", "me", "him", "her", "us", "them", "my",
    "your", "his", "our", "their", "what", "which", "who", "when", "where", "why",
    "how", "all", "just", "so", "than", "too", "very", "not", "no", "yes", "up",
    "out", "about", "into", "over", "after", "before", "more", "most", "some",
    "only", "now", "here", "there", "then", "also", "get", "got", "going", "like",
    "know", "think", "see", "look", "make", "made", "want", "one", "two",
    # Common Hinglish / Hindi Romanized stopwords
    "hai", "hain", "ho", "tha", "thi", "the", "ka", "ki", "ke", "ko", "me", "mein",
    "se", "par", "pe", "aur", "ya", "bhi", "hi", "toh", "to", "kya", "kyu", "kyun",
    "nahi", "na", "mat", "ye", "yeh", "wo", "woh", "jo", "jab", "tab", "ab", "hum",
    "tum", "aap", "main", "mera", "meri", "tera", "teri", "uska", "uski", "kar",
    "karke", "karna", "hua", "hui", "raha", "rahi", "rahe", "bhai", "yaar",
    # YouTube title noise
    "official", "video", "full", "hd", "4k", "song", "movie", "clip", "clips",
    "scene", "scenes", "trailer", "teaser", "new", "latest", "best", "viral",
    "shorts", "short", "youtube", "audio", "lyrics", "lyric", "status", "whatsapp",
}

NOISE_PATTERNS = [
    r"\[[^\]]*\]",
    r"\([^\)]*(?:official|video|hd|4k|lyrics|audio|full|hd|teaser|trailer)[^\)]*\)",
    r"\|\s*(?:official|full\s*movie|full\s*video|hd|4k|hindi\s*dubbed|new\s*song).*$",
    r"#\w+",
]


def clean_source_title(raw_title: str) -> str:
    """Strip common YouTube SEO clutter from a source title."""
    cleaned = raw_title or "Trending Moment"
    for pattern in NOISE_PATTERNS:
        cleaned = re.sub(pattern, " ", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"[|•]+", " ", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip(" -–—:|")
    return cleaned or "Trending Highlight"


def extract_keywords(text: str, max_keywords: int = 8) -> list[str]:
    """Extract high-signal lowercase keywords locally using frequency filtering."""
    tokens = re.findall(r"[A-Za-z0-9]{3,}", text.lower())
    filtered = [t for t in tokens if t not in STOPWORDS and not t.isdigit()]
    counts = Counter(filtered)
    return [word for word, _ in counts.most_common(max_keywords)]


def _pick_transcript_hook(transcript_text: str, max_words: int = 7) -> str:
    """Find a punchy short phrase from the transcript, skipping CTA/filler lines."""
    if not transcript_text:
        return ""
    skip_words = ("subscribe", "bell", "comment", "like the video", "consideration", "warning", "merch")
    sentences = [
        s.strip()
        for s in re.split(r"[.!?]+", transcript_text)
        if len(s.strip()) > 14 and not any(k in s.lower() for k in skip_words)
    ]
    if not sentences:
        return ""
    scored: list[tuple[int, str]] = []
    for s in sentences:
        w = s.split()
        if w and w[0].lower() in ("and", "but", "yeah", "okay", "so", "well"):
            continue
        if 3 <= len(w) <= 10:
            score = 10 - abs(6 - len(w))
            if any(k in s.lower() for k in ("never", "wait", "watch", "million", "dollar", "risk", "impossible", "crazy", "win", "survive")):
                score += 6
            scored.append((score, s))
    if not scored:
        return ""
    scored.sort(key=lambda x: x[0], reverse=True)
    words = scored[0][1].split()[:max_words]
    return " ".join(words).strip(",;:-")


def _truncate_title(title: str, suffix: str = "#Shorts", max_len: int = 100) -> str:
    """Ensure final YouTube title never exceeds 100 characters."""
    title = re.sub(r"\s+", " ", title).strip()
    if suffix and suffix.lower() not in title.lower():
        budget = max_len - len(suffix) - 1
        if len(title) > budget:
            title = title[: max(10, budget - 3)].rstrip(" -–—,:;") + "..."
        return f"{title} {suffix}".strip()
    if len(title) > max_len:
        return title[: max_len - 3].rstrip(" -–—,:;") + "..."
    return title


def _format_timestamp(seconds: float) -> str:
    total = max(0, int(round(seconds)))
    hrs, rem = divmod(total, 3600)
    mins, secs = divmod(rem, 60)
    if hrs > 0:
        return f"{hrs:02d}:{mins:02d}:{secs:02d}"
    return f"{mins:02d}:{secs:02d}"


def _build_wishness_hook_and_title(cleaned_topic: str, hook_quote: str, seed_idx: int) -> tuple[str, str]:
    """Build a crisp 4-7 word curiosity/emotional title + 1 emoji and a 3-6 word on-screen hook banner."""
    low = f"{cleaned_topic} {hook_quote}".lower()
    if any(k in low for k in ("save", "rescue", "kind", "help", "gift", "love", "reunion", "cry", "heart")):
        emoji = "❤️‍🩹" if "rescue" in low or "cry" in low else "❤️"
        hooks = [
            "Nobody expected this ❤️",
            "Pure heart of gold ❤️‍🩹",
            "This restored my faith ❤️",
            "Wait for the reaction ❤️",
        ]
    elif any(k in low for k in ("mrbeast", "million", "dollar", "risk", "survive", "challenge", "insane", "shock", "twist", "100", "last")):
        emoji = "🤯"
        hooks = [
            "He risked EVERYTHING 🤯",
            "Wait until the twist 🤯",
            "Last to leave WINS 🤯",
            "Watch till the very end 🤯",
        ]
    else:
        emoji = ("🤯", "❤️", "❤️‍🩹")[seed_idx % 3]
        hooks = [
            f"Wait for this moment {emoji}",
            f"Nobody saw this coming {emoji}",
            f"This changed everything {emoji}",
        ]

    hook_banner = hooks[seed_idx % len(hooks)]
    base_words = [w for w in clean_source_title(cleaned_topic).split() if len(w) >= 1]
    if len(base_words) < 3 and hook_quote:
        base_words = [w for w in hook_quote.split() if len(w) >= 2]
    short_core = " ".join(base_words[:7]).strip(" -–—,:;!?")
    if not short_core:
        short_core = "Unbelievable MrBeast Moment"
    title_4_7 = f"{short_core} {emoji}"
    return _truncate_title(title_4_7, suffix="", max_len=100), hook_banner


def generate_short_metadata(
    channel: ChannelConfig,
    source_title: str,
    source_video_id: str,
    transcript_text: str,
    clip_index: int = 0,
    creator_handle: str = "",
) -> dict[str, Any]:
    """Generate a unique rewritten Short title, Fair Use SEO description, hook banner, and tags locally."""
    cleaned_topic = clean_source_title(source_title)
    topic_words = cleaned_topic.split()
    short_topic = " ".join(topic_words[:7])

    hook_quote = _pick_transcript_hook(transcript_text, max_words=6)
    seed_key = f"{channel.id}:{source_video_id}:{clip_index}:{transcript_text[:40]}"
    digest = int(hashlib.sha256(seed_key.encode("utf-8")).hexdigest(), 16)
    credit_handle = (creator_handle or "").strip() or f"@{channel.name.replace(' ', '')}"
    if not credit_handle.startswith("@"):
        credit_handle = f"@{credit_handle}"
    source_url = f"https://www.youtube.com/watch?v={source_video_id}" if source_video_id else ""

    keywords = extract_keywords(f"{cleaned_topic} {transcript_text}", max_keywords=10)
    excerpt = transcript_text.strip()[:260]
    if len(transcript_text.strip()) > 260:
        excerpt += "..."

    if channel.style_preset == "wishness_viral":
        final_title, hook_banner = _build_wishness_hook_and_title(
            cleaned_topic, hook_quote, digest + clip_index
        )
        niche_tags = ["#shorts"]
        if any(k in f"{cleaned_topic} {transcript_text}".lower() for k in ("mrbeast", "challenge", "million", "dollar")):
            niche_tags.extend(["#mrbeast", "#viral"])
        elif any(k in f"{cleaned_topic} {transcript_text}".lower() for k in ("kind", "rescue", "heart", "love", "help")):
            niche_tags.extend(["#wholesome", "#heartwarming"])
        else:
            niche_tags.extend(["#wholesome", "#viral"])
        for kw in keywords[:1]:
            tag = f"#{kw.lower()}"
            if tag not in niche_tags:
                niche_tags.append(tag)
        hashtag_list = niche_tags[:4]

        desc_lines = [final_title, "", f"C: {credit_handle}"]
        if source_url:
            desc_lines.append(f"Source: {source_url}")
        if excerpt:
            desc_lines.extend(["", f'"{excerpt}"'])
        desc_lines.extend(
            [
                "",
                "This video falls under the Fair Use Doctrine (17 U.S.C. §107). It is intended for educational and transformative purposes, with original commentary and added value beyond the source material.",
                "",
                " ".join(hashtag_list),
            ]
        )
        timeline = [
            "00:00-00:03 | Peak Hook + 3-6w On-Screen Banner + Whoosh SFX",
            "00:03-00:24 | Dead-Air Cut + Punch-Zooms (105%-115% q2.5s) + Yellow/Red/Green Captions",
            "Final 3-5s | Emotional Riser -> Payoff Cut + Bass Hit & Clean Loop",
        ]
    else:
        templates = channel.hook_templates or [
            "Wait For This Moment: {topic}",
            "Unforgettable Clip: {topic}",
            "Watch Till The End: {topic}",
        ]
        template = templates[(digest + clip_index) % len(templates)]

        if hook_quote and (clip_index % 2 == 1 or len(short_topic) < 8):
            topic_for_title = f"{hook_quote.title()}"
        else:
            topic_for_title = short_topic

        raw_title = template.format(topic=topic_for_title)
        final_title = _truncate_title(raw_title, suffix="#Shorts", max_len=100)
        hook_banner = f"{short_topic}"

        hashtag_list = list(dict.fromkeys(["#Shorts", *channel.hashtags]))
        for kw in keywords[:3]:
            tag = f"#{kw.capitalize()}"
            if tag not in hashtag_list:
                hashtag_list.append(tag)

        desc_lines = [f"{final_title}", ""]
        if excerpt:
            desc_lines.extend([f'"{excerpt}"', ""])
        desc_lines.extend(
            [
                f"C: {credit_handle}",
                f"Highlights from: {cleaned_topic}",
                f"Source: {source_url}" if source_url else "",
                "",
                "This video falls under the Fair Use Doctrine (17 U.S.C. §107). It is intended for educational and transformative purposes, with original commentary and added value beyond the source material.",
                "",
                " ".join(hashtag_list[:10]),
            ]
        )
        timeline = []

    tags = [h.lstrip("#") for h in hashtag_list] + keywords[:6]
    unique_tags: list[str] = []
    seen = set()
    for t in tags:
        tl = t.lower()
        if tl not in seen and len(t) >= 2:
            seen.add(tl)
            unique_tags.append(t)

    return {
        "title": final_title,
        "description": "\n".join(line for line in desc_lines if line is not None),
        "tags": unique_tags[:15],
        "keywords": keywords,
        "hook_banner": hook_banner,
        "creator_handle": credit_handle,
        "timeline": timeline,
    }


def generate_long_compilation_metadata(
    channel: ChannelConfig,
    segments: list[dict[str, Any]],
    week_label: str,
) -> dict[str, Any]:
    """Generate weekly compilation title, description with YouTube Chapters, and tags."""
    count = len(segments)
    title_candidates = [
        f"Top {count} {channel.name} Moments of the Week ({week_label})",
        f"Best {count} Viral {channel.name} Highlights | Weekly Compilation",
        f"{channel.name}: {count} Most Intense Moments This Week",
    ]
    digest = int(hashlib.sha256(f"{channel.id}:{week_label}".encode("utf-8")).hexdigest(), 16)
    raw_title = title_candidates[digest % len(title_candidates)]
    final_title = _truncate_title(raw_title, suffix="", max_len=100)

    chapter_lines = ["00:00 Intro"]
    combined_text_parts = []
    for idx, seg in enumerate(segments, start=1):
        ts = _format_timestamp(seg.get("chapter_start_sec", 0.0))
        seg_title = clean_source_title(seg.get("title", f"Highlight #{idx}")).replace("#Shorts", "").strip()
        if len(seg_title) > 55:
            seg_title = seg_title[:52].rstrip() + "..."
        chapter_lines.append(f"{ts} #{idx} - {seg_title}")
        combined_text_parts.append(seg_title)
        combined_text_parts.append(seg.get("transcript_excerpt", ""))

    keywords = extract_keywords(" ".join(combined_text_parts), max_keywords=12)
    hashtag_list = [h for h in channel.hashtags if h.lower() != "#shorts"]
    hashtag_list = list(dict.fromkeys([*hashtag_list, "#Compilation", "#WeeklyHighlights"]))

    desc_lines = [
        f"{final_title}",
        "",
        f"Welcome to this week's curated {channel.name} compilation featuring the top {count} standout moments!",
        "",
        "Chapters:",
        *chapter_lines,
        "",
        "Subscribe and turn on notifications for daily Shorts and weekly Sunday compilations.",
        "",
        " ".join(hashtag_list[:8]),
    ]

    tags = [h.lstrip("#") for h in hashtag_list] + keywords[:8]
    unique_tags = list(dict.fromkeys([t for t in tags if len(t) >= 2]))[:18]

    return {
        "title": final_title,
        "description": "\n".join(desc_lines),
        "tags": unique_tags,
        "chapters": chapter_lines,
    }
