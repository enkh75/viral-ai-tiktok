"""E10: use the frozen candidate and existing LightGBM on one temporal holdout."""
import argparse
from importlib.metadata import version
import json
from pathlib import Path
import platform

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (average_precision_score, precision_recall_curve, roc_curve)

from research.acquire import HOLDOUT_MONTHS, REVISION, id_digest
from research.features import BASE_FEATURES, clean, feature_frame
from research.train import ROOT, SEED, measurements, predict, sha256, write_json


def source_manifest(path, frame, mode):
    manifest = json.loads(path.with_suffix(".json").read_text())
    if (manifest["revision"], manifest["mode"], manifest["ordered_id_sha256"]) != (
            REVISION, mode, id_digest(frame)):
        raise ValueError(f"Source manifest does not match {path}")
    return manifest


def curve_points(x, y, limit=900):
    """Bucket for display only. Ranking metrics use the full score vector."""
    indexes = np.unique(np.linspace(0, len(x) - 1, min(limit, len(x)), dtype=int))
    return np.round(np.column_stack([x[indexes], y[indexes]]), 7).tolist()


def curves(y, scores):
    precision, recall, _ = precision_recall_curve(y, scores)
    fpr, tpr, _ = roc_curve(y, scores)
    return {"pr": curve_points(recall[::-1], precision[::-1]), "roc": curve_points(fpr, tpr)}


def percentile_ap_delta(y, baseline, candidate, holdout, manifest, repetitions=500):
    """Pair models by video and resample complete row groups within each month."""
    rng = np.random.default_rng(SEED)
    months = holdout["posted_at"].dt.strftime("%Y-%m").to_numpy()
    cluster_labels = holdout["_sampling_cluster"].to_numpy()
    by_month = []
    for info in manifest["months"]:
        groups = [np.flatnonzero((months == info["month"]) & (cluster_labels == group))
                  for group in info["groups"]]
        by_month.append(groups)
    deltas = []
    for _ in range(repetitions):
        selected = [groups[i] for groups in by_month
                    for i in rng.integers(len(groups), size=len(groups))]
        idx = np.concatenate(selected)
        labels = y[idx]
        if 0 < labels.sum() < len(labels):
            deltas.append(average_precision_score(labels, candidate[idx]) -
                          average_precision_score(labels, baseline[idx]))
    bounds = np.percentile(deltas, [2.5, 97.5])
    return {"repetitions": len(deltas), "percentiles": bounds.tolist(),
            "method": "paired_row_group_bootstrap_stratified_by_month",
            "clusters": sum(map(len, by_month))}


def evaluate(data_dir, output):
    lock_path = output / "locked_selection.json"
    lock = json.loads(lock_path.read_text())
    original = ROOT / "tiktok_viral_model.pkl"
    candidate_path = output / "candidate.joblib"
    holdout_path = data_dir / "holdout.parquet"
    legacy_path = data_dir / "legacy.parquet"
    artifact_hashes = (sha256(original), sha256(candidate_path), sha256(legacy_path))
    if artifact_hashes != (lock["baseline_sha256"], lock["candidate_sha256"], lock["legacy_parquet_sha256"]):
        raise ValueError("Frozen model or development data checksum differs")
    baseline = joblib.load(original)
    candidate = joblib.load(candidate_path)
    raw_legacy = pd.read_parquet(legacy_path)
    raw_holdout = pd.read_parquet(holdout_path)
    manifest = source_manifest(holdout_path, raw_holdout, "holdout")
    if [item["month"] for item in manifest["months"]] != HOLDOUT_MONTHS:
        raise ValueError("The evaluation period differs from the fixed holdout")
    if not set(raw_legacy["video_id"]).isdisjoint(raw_holdout["video_id"]):
        raise ValueError("Development and E10 share video identifiers")
    raw_holdout["_sampling_cluster"] = np.concatenate([
        np.repeat(item["groups"], item["rows"] // len(item["groups"]))
        for item in manifest["months"]
    ])
    holdout = clean(raw_holdout)
    legacy = clean(raw_legacy)
    if (holdout["posted_at"].min() <= legacy["posted_at"].max()
            or set(holdout["posted_at"].dt.strftime("%Y-%m")) != set(HOLDOUT_MONTHS)):
        raise ValueError("The temporal holdout does not match the registered date interval")
    x = feature_frame(holdout)
    y = holdout["is_viral"].to_numpy()
    baseline_scores = predict(baseline["model"], x, baseline["features"])
    candidate_scores = np.mean([predict(model, x, columns) for model, columns in candidate["estimators"]], axis=0)
    scores = pd.DataFrame({"is_viral": y, "baseline_score": baseline_scores,
                           "candidate_score": candidate_scores})
    scores.to_csv(output / "e10_scores.csv.gz", index=False,
                  compression={"method": "gzip", "mtime": 0})
    a = measurements(y, baseline_scores, baseline["threshold"])
    b = measurements(y, candidate_scores, lock["candidate"]["Threshold"])
    report = {
        "eid": "E10", "source": manifest, "holdout_parquet_sha256": sha256(holdout_path),
        "scored_id_sha256": id_digest(holdout), "shared_video_ids": 0,
        "selection_sha256": sha256(lock_path), "n": len(holdout), "positives": int(y.sum()),
        "positive_fraction": float(y.mean()),
        "baseline": {"name": "Бастапқы LightGBM", **a},
        "candidate": {"name": lock["candidate"]["name"], "eid": lock["candidate"]["eid"], **b},
        "ap_difference": b["AP"] - a["AP"],
        "ap_difference_interval": percentile_ap_delta(
            y, baseline_scores, candidate_scores, holdout, manifest),
        "curves": {"baseline": curves(y, baseline_scores), "candidate": curves(y, candidate_scores)},
    }
    write_json(output / "e10.json", report)
    print("E10", len(holdout), int(y.sum()), "AP", a["AP"], b["AP"], flush=True)


def geography(frame):
    raw = frame["country"].fillna("").astype(str).str.strip().str.strip('"').str.upper()
    country = raw.where(raw.str.fullmatch(r"[A-Z]{2}"), "Белгісіз")
    counts = country.value_counts()
    mobile = counts.drop(labels=["Белгісіз"], errors="ignore")
    return {"counts": {k: int(v) for k, v in counts.head(16).items()},
            "two_letter_codes": len(mobile), "leading_country": mobile.index[0],
            "leading_share": float(mobile.iloc[0] / len(frame)),
            "unknown": int(counts.get("Белгісіз", 0))}


def describe(data, output):
    output.mkdir(parents=True, exist_ok=True)
    raw = pd.read_parquet(data / "legacy.parquet")
    manifest = source_manifest(data / "legacy.parquet", raw, "legacy")
    legacy = clean(raw)
    examples = legacy.iloc[:5][["posted_at", "country", "language", "duration_ms",
                               "views", "is_viral"]].join(
        feature_frame(legacy.iloc[:5])[["caption_length", "hashtag_count"]])
    examples["posted_at"] = examples["posted_at"].dt.strftime("%Y-%m-%d %H:%M:%S UTC")
    examples.to_csv(output / "viral50k_examples.csv", index=False)
    x = np.log10(legacy["views"].astype(float) + 1)
    frequency, edges = np.histogram(x, bins=24)
    report = {
        "source": manifest, "legacy": {"n": len(legacy), "viral": int(legacy["is_viral"].sum()),
        "country": geography(legacy), "raw_types": raw["type"].value_counts().to_dict(),
        "view_histogram": {"counts": frequency.tolist(), "edges": edges.tolist()},
        "median_views": float(legacy["views"].median()),
        "monthly": legacy.groupby(legacy["posted_at"].dt.strftime("%Y-%m"))["is_viral"].
        agg(["size", "sum"]).reset_index().to_dict("records"),
        "observation_days": ((legacy["stats_updated_at"] - legacy["posted_at"]).dt.total_seconds() /
                             86400).describe().to_dict()},
        "versions": {"python": platform.python_version(), **{p: version(p) for p in (
            "pyarrow", "pandas", "numpy", "joblib", "scikit-learn", "imbalanced-learn",
            "lightgbm", "catboost", "xgboost", "emoji")}},
    }
    if (data / "expansion.parquet").exists():
        expansion_raw = pd.read_parquet(data / "expansion.parquet")
        info = source_manifest(data / "expansion.parquet", expansion_raw, "expansion")
        overlap = int(expansion_raw["video_id"].isin(raw["video_id"]).sum())
        expansion = clean(expansion_raw.loc[~expansion_raw["video_id"].isin(raw["video_id"])])
        report["expansion"] = {"source": info, "n": len(expansion), "duplicate_with_legacy": overlap,
                               "viral": int(expansion["is_viral"].sum()), "country": geography(expansion)}
    write_json(output / "dataset.json", report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["evaluate", "describe"])
    parser.add_argument("--data", type=Path, default=Path("research_data"))
    parser.add_argument("--output", type=Path, default=Path("research_run"))
    args = parser.parse_args()
    action = evaluate if args.mode == "evaluate" else describe
    action(args.data, args.output)


if __name__ == "__main__":
    main()
