"""E12: compare XGBoost variants and verify a more selective operating threshold."""
import argparse
import json
from pathlib import Path
import shutil

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, precision_recall_curve
from sklearn.pipeline import Pipeline

from research.acquire import REFINED_HOLDOUT_MONTHS, SCALE_HOLDOUT_MONTHS, id_digest
from research.evaluate import geography, percentile_ap_delta, source_manifest
from research.features import clean, feature_frame
from research.train import (ROOT, Trial, input_columns, measurements, predict, predictor,
                            preprocessor, sha256, threshold_for, write_json)

TARGET_PRECISION = .10
MIN_CALIBRATION_ALERTS = 30
MIN_CALIBRATION_TP = 5
MIN_TEST_PRECISION = .075
MIN_TEST_TP = 5
BASELINE = ROOT / "tiktok_viral_model.pkl"
CANDIDATE_NAMES = {
    "reference": "XGBoost · E11",
    "features": "XGBoost · 19 белгі",
    "geography": "XGBoost · 19 белгі және географиялық салмақ",
}


def verified_data(data, name):
    path = data / f"{name}.parquet"
    frame = pd.read_parquet(path)
    return frame, source_manifest(path, frame, name)


def alerts(y, scores):
    balanced = threshold_for(y, scores)
    p, r, thresholds = precision_recall_curve(y, scores)
    positives = int(np.sum(y))
    tp = np.rint(positives * r[:-1]).astype(int)
    n = np.rint(tp / np.maximum(p[:-1], 1e-9)).astype(int)
    eligible = np.flatnonzero((thresholds > balanced) & (tp >= MIN_CALIBRATION_TP)
                              & (n >= MIN_CALIBRATION_ALERTS))
    if len(eligible) == 0:
        return balanced, max(balanced, float(np.quantile(scores, .995))), "quantile_fallback"
    target = eligible[p[eligible] >= TARGET_PRECISION]
    if len(target):
        index = target[np.argmax(r[target])]
        return balanced, float(thresholds[index]), "target_precision"
    index = max(eligible, key=lambda i: (p[i], r[i]))
    return balanced, float(thresholds[index]), "best_feasible_precision"


def geo_weights(x):
    countries = x["country"].str.strip().str.strip('"').str.upper()
    countries = countries.where(countries.str.fullmatch(r"[A-Z]{2}"), "unknown")
    sizes = countries.map(countries.value_counts()).to_numpy(dtype=float)
    weights = np.clip(np.sqrt((len(countries) / countries.nunique()) / sizes), .4, 3)
    return weights / weights.mean()


def fit_advanced(x, y, *, weighted):
    trial = Trial("E12", CANDIDATE_NAMES["geography" if weighted else "features"], "xgb",
                  advanced=True)
    estimator = predictor(trial, y)
    pipeline = Pipeline([*preprocessor(trial), ("classifier", estimator)])
    columns = input_columns(trial)
    if weighted:
        w = geo_weights(x)
        estimator.set_params(scale_pos_weight=float(w[y.eq(0)].sum() / w[y.eq(1)].sum()))
        pipeline.fit(x[columns], y, classifier__sample_weight=w)
    else:
        pipeline.fit(x[columns], y)
    return {"model": pipeline, "features": columns}


def calibrate(data, scale_run, dest):
    dest.mkdir(parents=True, exist_ok=True)
    if (dest / "locked.json").exists():
        raise FileExistsError("Use a fresh directory to repeat E12")
    frozen = json.loads((scale_run / "locked_selection.json").read_text())
    combined = data / "viral160k.parquet"
    partition_file = scale_run / "partitions.csv.gz"
    if sha256(combined) != frozen["combined_sha256"] or sha256(partition_file) != frozen["partition_sha256"]:
        raise ValueError("The VIRAL-160K file or partition does not match E11")
    all_dev = clean(pd.read_parquet(combined))
    membership = pd.read_csv(partition_file, dtype={"video_id": "uint64"})
    train_ids = membership.loc[membership["partition"].eq("train"), "video_id"]
    train = all_dev.loc[all_dev["video_id"].isin(train_ids)].reset_index(drop=True)
    if len(train) != len(train_ids):
        raise ValueError("Training identifiers do not match")

    raw_cal, manifest = verified_data(data, "scale-holdout")
    cal = clean(raw_cal)
    if set(cal["posted_at"].dt.strftime("%Y-%m")) != set(SCALE_HOLDOUT_MONTHS):
        raise ValueError("Calibration must use the fixed E11 cohort")
    if not set(train["video_id"]).isdisjoint(cal["video_id"]):
        raise ValueError("Calibration IDs overlap Train")
    archived = next(row for row in frozen["validation"] if row["configuration"]["family"] == "xgb")
    xgb_ref = scale_run / archived["artifact"]
    if sha256(xgb_ref) != archived["artifact_sha256"]:
        raise ValueError("The reference XGBoost no longer matches E11")
    ref = joblib.load(xgb_ref)
    # The reference has no resampler, so a standard sklearn pipeline is sufficient for inference.
    ref = {**ref, "model": Pipeline(ref["model"].steps)}
    train_x, train_y = feature_frame(train), train["is_viral"]
    cal_x, y = feature_frame(cal), cal["is_viral"]
    candidates = [
        ("reference", ref),
        ("features", fit_advanced(train_x, train_y, weighted=False)),
        ("geography", fit_advanced(train_x, train_y, weighted=True)),
    ]
    calibration = []
    for key, artifact in candidates:
        scores = predict(artifact["model"], cal_x, artifact["features"])
        balanced, strict, rule = alerts(y, scores)
        artifact_path = dest / f"{key}.joblib"
        joblib.dump(artifact, artifact_path, compress=3)
        calibration.append({"key": key, "name": CANDIDATE_NAMES[key], "artifact": artifact_path.name,
                            "artifact_sha256": sha256(artifact_path), "feature_count": len(artifact["features"]),
                            "balanced": measurements(y, scores, balanced),
                            "strict": measurements(y, scores, strict), "strict_rule": rule})
        print("Calibration", key, round(calibration[-1]["strict"]["AP"], 6), round(strict, 6), flush=True)

    selected = max(calibration, key=lambda row: row["balanced"]["AP"])["key"]
    write_json(dest / "locked.json", {
        "selected": selected, "calibration": calibration, "calibration_n": len(cal),
        "calibration_viral": int(y.sum()), "calibration_id_sha256": id_digest(cal),
        "calibration_source": manifest, "train_n": len(train), "train_id_sha256": id_digest(train),
        "evaluation_months": REFINED_HOLDOUT_MONTHS, "baseline_sha256": sha256(BASELINE),
        "combined_sha256": sha256(combined), "calibration_sha256": sha256(data / "scale-holdout.parquet"),
        "promotion": {"min_precision": MIN_TEST_PRECISION, "min_true_positives": MIN_TEST_TP,
                      "ap_must_reach_baseline": True, "strict_must_reduce_false_positives": True,
                      "strict_must_reach_balanced_precision": True},
    })


def class_metrics(y, score, threshold):
    p = score >= threshold
    tp = int(np.sum(p & (y == 1)))
    fp = int(np.sum(p & (y == 0)))
    positives, n = int(y.sum()), len(y)
    return {
        "n": n, "positives": positives, "alerts": tp + fp, "true_positives": tp,
        "false_positives": fp, "precision": tp / (tp + fp) if tp + fp else None,
        "recall": tp / positives if positives else None,
        "AP": average_precision_score(y, score) if 0 < positives < n else None,
    }


def evaluate(data, dest):
    lock_path = dest / "locked.json"
    lock = json.loads(lock_path.read_text())
    if sha256(BASELINE) != lock["baseline_sha256"]:
        raise ValueError("The original LightGBM has changed")
    if (sha256(data / "viral160k.parquet") != lock["combined_sha256"]
            or sha256(data / "scale-holdout.parquet") != lock["calibration_sha256"]):
        raise ValueError("E12 development inputs have changed")
    raw, manifest = verified_data(data, "refined-holdout")
    holdout = clean(raw)
    months = list(dict.fromkeys(holdout["posted_at"].dt.strftime("%Y-%m")))
    if months != lock["evaluation_months"]:
        raise ValueError("Unexpected E12 months")
    for name in ("viral160k", "holdout", "scale-holdout"):
        prior = pd.read_parquet(data / f"{name}.parquet", columns=["video_id", "posted_at"])
        if (not set(prior["video_id"]).isdisjoint(raw["video_id"])
                or prior["posted_at"].max() >= holdout["posted_at"].min()):
            raise ValueError(f"E12 is not independent of {name}")
    raw["_sampling_cluster"] = np.concatenate([
        np.repeat(month["groups"], month["rows"] // len(month["groups"]))
        for month in manifest["months"]])
    holdout = clean(raw)
    x, y = feature_frame(holdout), holdout["is_viral"].to_numpy()
    baseline = joblib.load(BASELINE)
    baseline_scores = predict(baseline["model"], x, baseline["features"])
    old = measurements(y, baseline_scores, baseline["threshold"])
    scores = {"is_viral": y, "baseline": baseline_scores}
    evaluation = {}
    for row in lock["calibration"]:
        artifact_path = dest / row["artifact"]
        if sha256(artifact_path) != row["artifact_sha256"]:
            raise ValueError("E12 model was modified after calibration")
        artifact = joblib.load(artifact_path)
        s = predict(artifact["model"], x, artifact["features"])
        scores[row["key"]] = s
        evaluation[row["key"]] = {"name": row["name"], "feature_count": row["feature_count"],
                                  **{mode: measurements(y, s, row[mode]["Threshold"])
                                     for mode in ("balanced", "strict")}}

    selected = evaluation[lock["selected"]]
    strict, balanced = selected["strict"], selected["balanced"]
    gates = {
        "ap": bool(strict["AP"] >= old["AP"]),
        "precision": bool(strict["Precision"] >= MIN_TEST_PRECISION and
                          strict["Precision"] >= balanced["Precision"]),
        "true_positives": bool(strict["TP"] >= MIN_TEST_TP),
        "fewer_false_positives": bool(strict["FP"] < balanced["FP"]),
    }
    s = scores[lock["selected"]]
    country = x["country"].str.strip().str.strip('"').str.upper()
    buckets = {name: country.eq(name).to_numpy() for name in ("US", "AE")}
    buckets["Other"] = ~(buckets["US"] | buckets["AE"])
    age_days = (holdout["stats_updated_at"] - holdout["posted_at"]).dt.total_seconds() / 86400
    near = age_days.between(90, 180).to_numpy()
    group_report = {
        country: class_metrics(y[mask], s[mask], strict["Threshold"])
        for country, mask in buckets.items()
    }
    result = {
        "eid": "E12", "period": months, "raw": len(raw), "n": len(y), "positives": int(y.sum()),
        "dataset": manifest, "country": geography(holdout), "source_overlap": 0,
        "lock_sha256": sha256(lock_path), "holdout_sha256": sha256(data / "refined-holdout.parquet"),
        "holdout_ids_sha256": id_digest(holdout), "baseline": {"name": "LightGBM · VIRAL-50K", **old},
        "models": evaluation, "selected": lock["selected"], "criteria": gates,
        "promoted": all(gates.values()), "subgroups": group_report,
        "near_horizon": class_metrics(y[near], s[near], strict["Threshold"]),
        "ap_delta_interval": percentile_ap_delta(y, baseline_scores, s, holdout, manifest),
    }
    pd.DataFrame(scores).to_csv(dest / "e12_scores.csv.gz", index=False,
                                compression={"method": "gzip", "mtime": 0})
    write_json(dest / "e12.json", result)
    print("E12 data:", len(y), "Viral:", int(y.sum()), "Baseline AP:", old["AP"], flush=True)
    for key, row in evaluation.items():
        print(key, "AP", round(row["strict"]["AP"], 6),
              "FP", row["balanced"]["FP"], "→", row["strict"]["FP"],
              "TP", row["balanced"]["TP"], "→", row["strict"]["TP"],
              "Precision", round(row["balanced"]["Precision"], 5), "→", round(row["strict"]["Precision"], 5),
              flush=True)
    print("Candidate:", lock["selected"], "Promotion:", result["promoted"], gates, flush=True)


def publish(data, dest, results):
    for source, name in (("locked.json", "e12_selection.json"), ("e12.json", "e12.json"),
                         ("e12_scores.csv.gz", "e12_scores.csv.gz")):
        shutil.copyfile(dest / source, results / name)
    result = json.loads((dest / "e12.json").read_text())
    lock = json.loads((dest / "locked.json").read_text())
    selected = next(row for row in lock["calibration"] if row["key"] == result["selected"])
    model = dest / selected["artifact"]
    if sha256(model) != selected["artifact_sha256"]:
        raise ValueError("The tested artifact has changed")
    shutil.copyfile(model, results / "e12_model.joblib")

    combined = data / "viral160k.parquet"
    if sha256(combined) != lock["combined_sha256"]:
        raise ValueError("The preview must come from the frozen VIRAL-160K data")
    clean_videos = clean(pd.read_parquet(combined))
    examples = pd.concat([
        group.sample(n=30, random_state=42)
        for _, group in clean_videos.groupby(["origin", "is_viral"])
    ]).sort_values("posted_at")
    fields = ["origin", "posted_at", "country", "language", "duration_ms", "views", "is_viral"]
    examples[fields].to_csv(results / "viral160k_preview.csv", index=False,
                           date_format="%Y-%m-%d %H:%M:%S UTC")

    import matplotlib.pyplot as plt

    active = result["models"][result["selected"]]
    figure, axes = plt.subplots(1, 2, figsize=(8.8, 3.3), layout="constrained")
    for ax, metric, title, color in (
        (axes[0], "FP", "Жалған дабыл", "#6648B8"),
        (axes[1], "TP", "Дұрыс табылған Viral", "#1188A0"),
    ):
        values = [active[mode][metric] for mode in ("balanced", "strict")]
        bars = ax.bar(["Теңгерімді", "Сақтық"], values, color=color, width=.58)
        ax.bar_label(bars, padding=4)
        ax.set(title=title, ylim=(0, max(values) * 1.24))
        ax.spines[["top", "right"]].set_visible(False)
    figure.suptitle(f"E12 · бірдей {result['n']:,} бейнеде екі шекті тексеру")
    figure.savefig(results / "figures" / "e12_thresholds.png", dpi=150)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=["calibrate", "evaluate", "publish"])
    parser.add_argument("--data", type=Path, default=Path("research_data"))
    parser.add_argument("--scale-run", type=Path, default=Path("research_run/scale"))
    parser.add_argument("--output", type=Path, default=Path("research_run/refined"))
    parser.add_argument("--results", type=Path, default=Path("research/results"))
    args = parser.parse_args()
    if args.step == "calibrate":
        calibrate(args.data, args.scale_run, args.output)
    elif args.step == "evaluate":
        evaluate(args.data, args.output)
    else:
        publish(args.data, args.output, args.results)


if __name__ == "__main__":
    main()
