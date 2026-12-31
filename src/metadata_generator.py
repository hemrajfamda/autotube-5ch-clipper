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
    """Find a punchy short phrase from the transcript for title/description variety."""
    if not transcript_text:
        return ""
    sentences = [s.strip() for s in re.split(r"[.!?]+", transcript_text) if len(s.strip()) > 12]
    if not sentences:
        words = transcript_text.strip().split()
        if len(words) >= 4:
            return " ".join(words[:max_words]).strip(",;:-")
        return ""
    # Prefer medium-length impactful sentences (4-10 words)
    scored: list[tuple[int, str]] = []
    for s in sentences:
        w = s.split()
        if 3 <= len(w) <= 11:
            score = 10 - abs(6 - len(w))
            if any(k in s.lower() for k in ("never", "wait", "watch", "million", "stop", "impossible", "look", "best", "crazy", "real")):
                score += 5
            scored.append((score, s))
    if scored:
        scored.sort(key=lambda x: x[0], reverse=True)
        best = scored[0][1]
    else:
        best = sentences[0]
    words = best.split()[:max_words]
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


def generate_short_metadata(
    channel: ChannelConfig,
    source_title: str,
    source_video_id: str,
    transcript_text: str,
    clip_index: int = 0,
) -> dict[str, Any]:
    """Generate a unique rewritten Short title, SEO description, and tags locally."""
    cleaned_topic = clean_source_title(source_title)
    # Trim overly long cleaned topics so hook + topic fit cleanly
    topic_words = cleaned_topic.split()
    short_topic = " ".join(topic_words[:7])

    hook_quote = _pick_transcript_hook(transcript_text, max_words=6)
    seed_key = f"{channel.id}:{source_video_id}:{clip_index}:{transcript_text[:40]}"
    digest = int(hashlib.sha256(seed_key.encode("utf-8")).hexdigest(), 16)

    templates = channel.hook_templates or [
        "Wait For This Moment: {topic}",
        "Unforgettable Clip: {topic}",
        "Watch Till The End: {topic}",
    ]
    template = templates[(digest + clip_index) % len(templates)]

    # Alternate between source topic and spoken hook phrase for clip uniqueness
    if hook_quote and (clip_index % 2 == 1 or len(short_topic) < 8):
        topic_for_title = f"{hook_quote.title()}"
    else:
        topic_for_title = short_topic

    raw_title = template.format(topic=topic_for_title)
    final_title = _truncate_title(raw_title, suffix="#Shorts", max_len=100)

    keywords = extract_keywords(f"{cleaned_topic} {transcript_text}", max_keywords=10)
    hashtag_list = list(dict.fromkeys(["#Shorts", *channel.hashtags]))
    for kw in keywords[:3]:
        tag = f"#{kw.capitalize()}"
        if tag not in hashtag_list:
            hashtag_list.append(tag)

    excerpt = transcript_text.strip()[:260]
    if len(transcript_text.strip()) > 260:
        excerpt += "..."

    desc_lines = [
        f"{final_title}",
        "",
    ]
    if excerpt:
        desc_lines.extend([f'"{excerpt}"', ""])
    desc_lines.extend(
        [
            f"Channel: {channel.name}",
            f"Highlights from: {cleaned_topic}",
            "",
            "Subscribe for daily high-energy clips and weekly best-of compilations!",
            "",
            " ".join(hashtag_list[:10]),
        ]
    )

    tags = [h.lstrip("#") for h in hashtag_list] + keywords[:6]
    # Deduplicate tags preserving order (YouTube accepts up to ~500 chars total)
    unique_tags: list[str] = []
    seen = set()
    for t in tags:
        tl = t.lower()
        if tl not in seen and len(t) >= 2:
            seen.add(tl)
            unique_tags.append(t)

    return {
        "title": final_title,
        "description": "\n".join(desc_lines),
        "tags": unique_tags[:15],
        "keywords": keywords,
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
