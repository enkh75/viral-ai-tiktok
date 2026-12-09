"""Shared, row-local metadata definitions. Labels never enter the feature frame."""
import re

import numpy as np
import pandas as pd

CATEGORICAL = ["country", "language"]
BASE_FEATURES = [
    "duration_sec", "caption_length", "word_count", "hashtag_count", "mention_count",
    "post_hour", "day_of_week", "is_weekend", *CATEGORICAL,
]
ADVANCED_FEATURES = [
    "emoji_count", "question_count", "exclamation_count", "has_caption", "has_hashtag",
    "avg_word_length", "hashtag_ratio", "hour_sin", "hour_cos",
]
TARGET_VIEWS = 100_000
MIN_DAYS = 90


def legacy_row(duration, caption, hour, day, country, language):
    """Match the original Streamlit prediction contract."""
    return {
        "duration_sec": duration, "caption_length": len(caption),
        "word_count": len(caption.split()), "hashtag_count": len(re.findall(r"#\w+", caption)),
        "mention_count": len(re.findall(r"@\w+", caption)), "post_hour": hour,
        "day_of_week": day, "is_weekend": int(day >= 5),
        "country": country.strip().upper() or "unknown",
        "language": language.strip().lower() or "unknown",
    }


def clean(frame):
    videos = frame.loc[frame["type"].eq("video")].drop_duplicates("video_id").copy()
    valid = videos["duration_ms"].gt(0) & videos["views"].ge(0)
    videos = videos.loc[valid & videos["video_id"].notna()].copy()
    videos["posted_at"] = pd.to_datetime(videos["posted_at"], utc=True)
    videos["stats_updated_at"] = pd.to_datetime(videos["stats_updated_at"], utc=True)
    age = (videos["stats_updated_at"] - videos["posted_at"]).dt.total_seconds() / 86400
    videos = videos.loc[age.ge(MIN_DAYS)].reset_index(drop=True)
    videos["is_viral"] = videos["views"].ge(TARGET_VIEWS).astype(int)
    return videos


def feature_frame(cleaned):
    import emoji

    caption = cleaned["caption"].fillna("").astype(str)
    words = caption.str.split()
    features = pd.DataFrame(index=cleaned.index)
    features["duration_sec"] = cleaned["duration_ms"] / 1000
    features["caption_length"] = caption.str.len()
    features["word_count"] = words.str.len()
    features["hashtag_count"] = caption.str.count(r"#\w+")
    features["mention_count"] = caption.str.count(r"@\w+")
    features["post_hour"] = cleaned["posted_at"].dt.hour
    features["day_of_week"] = cleaned["posted_at"].dt.dayofweek
    features["is_weekend"] = features["day_of_week"].ge(5).astype(int)
    for name in CATEGORICAL:
        features[name] = cleaned[name].fillna("unknown").astype(str)
    features["emoji_count"] = caption.map(emoji.emoji_count)
    features["question_count"] = caption.str.count(r"[?？]")
    features["exclamation_count"] = caption.str.count(r"[!！]")
    features["has_caption"] = caption.str.strip().ne("").astype(int)
    features["has_hashtag"] = features["hashtag_count"].gt(0).astype(int)
    features["avg_word_length"] = words.map(lambda tokens: np.mean(list(map(len, tokens))) if tokens else 0.0)
    features["hashtag_ratio"] = features["hashtag_count"] / features["word_count"].clip(lower=1)
    angle = 2 * np.pi * features["post_hour"] / 24
    features["hour_sin"] = np.sin(angle)
    features["hour_cos"] = np.cos(angle)
    features["caption"] = caption
    return features


def inference_frame(duration, caption, hour, day, country, language, columns):
    """Create the same metadata columns from a Streamlit form submission."""
    row = legacy_row(duration, caption, hour, day, country, language)
    if set(columns).issubset(row):
        return pd.DataFrame([row], columns=columns)
    posted_at = pd.Timestamp("2025-01-06", tz="UTC") + pd.Timedelta(days=day, hours=hour)
    raw = pd.DataFrame([{"duration_ms": duration * 1000, "caption": caption, "posted_at": posted_at,
                         "country": row["country"], "language": row["language"]}])
    return feature_frame(raw)[columns]
