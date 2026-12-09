"""Inference helpers shared by E14 evaluation and the dashboard."""
import numpy as np
import pandas as pd

from research.features import feature_frame

BATCH_COLUMNS = ("duration_sec", "caption", "post_hour", "day_of_week", "country", "language")


def review_queue(reference_score, candidate_score, reference_threshold, fraction):
    """Select a fixed fraction of the reference alert volume, breaking ties by input order."""
    reference_count = np.count_nonzero(reference_score >= reference_threshold)
    quota = int(reference_count * fraction)
    order = np.argsort(-candidate_score, kind="stable")
    ranks = np.empty(len(order), dtype=int)
    ranks[order] = np.arange(1, len(order) + 1)
    return ranks, ranks <= quota


def review_scores(bundle, features):
    scores = []
    for estimator in bundle["estimators"]:
        probability = estimator["model"].predict_proba(features[estimator["features"]])[:, 1]
        anchors = estimator["anchors"]
        scores.append(np.searchsorted(anchors, probability, side="right") / len(anchors)
                      if anchors is not None else probability)
    return np.mean(scores, axis=0)


def batch_features(rows):
    duration = pd.to_numeric(rows["duration_sec"], errors="coerce")
    hour = pd.to_numeric(rows["post_hour"], errors="coerce")
    day = pd.to_numeric(rows["day_of_week"], errors="coerce")
    valid = np.isfinite(duration) & duration.gt(0) & hour.isin(range(24)) & day.isin(range(7))
    if not valid.all():
        return None, (np.flatnonzero(~valid.to_numpy()) + 1).tolist()
    timestamp = (pd.Timestamp("2025-01-06", tz="UTC") + pd.to_timedelta(day, unit="D")
                 + pd.to_timedelta(hour, unit="h"))
    country = rows["country"].str.strip().str.upper().replace("", "unknown")
    language = rows["language"].str.strip().str.lower().replace("", "unknown")
    raw = pd.DataFrame({"duration_ms": duration * 1000, "caption": rows["caption"],
                        "posted_at": timestamp, "country": country, "language": language})
    return feature_frame(raw), []
