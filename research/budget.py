"""E14: pre-register a batch review quota and verify it on a third disjoint cohort."""
import argparse
import json
from pathlib import Path
import shutil
import warnings

import joblib
import numpy as np
import pandas as pd

from research.acquire import id_digest
from research.alert_quality import REFERENCE_PATH, RESULTS, plot_alert_counts
from research.evaluate import geography, percentile_ap_delta
from research.features import clean, feature_frame
from research.refine import verified_data
from research.review import review_queue, review_scores
from research.train import BASE_WARNING, measurements, predict, sha256, write_json

FRACTION = .90
COMBINATIONS = {
    "lightgbm": ("lightgbm",),
    "xgb": ("xgb",),
    "catboost": ("catboost",),
    "caption_lr": ("caption_lr",),
    "lightgbm_reference": ("lightgbm", "reference"),
    "tree_average": ("lightgbm", "xgb", "catboost", "reference"),
}
NAMES = {
    "lightgbm": "LightGBM · 19 белгі",
    "xgb": "XGBoost · 19 белгі",
    "catboost": "CatBoost · 19 белгі",
    "caption_lr": "Logistic Regression · TF-IDF",
    "lightgbm_reference": "LightGBM + бұрынғы XGBoost",
    "tree_average": "Төрт ағаш моделінің ортақ рангі",
}


def rank_scores(artifact, x):
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=BASE_WARNING)
        return review_scores(artifact, x)


def budget_metrics(y, reference_score, candidate_score, threshold, fraction):
    _, selected = review_queue(reference_score, candidate_score, threshold, fraction)
    metrics = measurements(y, candidate_score, None, flags=selected)
    return {**metrics, "alerts": int(selected.sum())}


def develop(data, e13, dest):
    dest.mkdir(parents=True, exist_ok=True)
    lock_path = dest / "locked.json"
    if lock_path.exists():
        raise FileExistsError("E14 must be repeated in a fresh run directory")
    prior_lock_path = e13 / "locked.json"
    prior_lock = json.loads(prior_lock_path.read_text())
    prior_test = json.loads((e13 / "e13.json").read_text())
    if sha256(prior_lock_path) != prior_test["selection_sha256"]:
        raise ValueError("E13 lock differs from the evaluated study")
    if sha256(data / "e13-test.parquet") != prior_test["test_sha256"]:
        raise ValueError("E13 development input differs from its evaluated snapshot")
    if sha256(REFERENCE_PATH) != prior_lock["reference_sha256"]:
        raise ValueError("Original XGBoost model hash differs")

    baselines = {key: info["Threshold"] for key, info in prior_lock["calibration"]["reference"].items()}
    calibrations = []
    ref_model = joblib.load(REFERENCE_PATH)
    for name in ("refined-holdout", "e13-test"):
        raw, manifest = verified_data(data, name)
        if name in prior_lock["inputs_sha256"] and sha256(data / f"{name}.parquet") != prior_lock["inputs_sha256"][name]:
            raise ValueError("E12 development input hash differs")
        cleaned = clean(raw)
        x, y = feature_frame(cleaned), cleaned["is_viral"].to_numpy()
        reference = predict(ref_model["model"], x, ref_model["features"])
        metrics = measurements(y, reference, baselines["balanced"])
        calibrations.append((name, manifest, x, y, reference, metrics))
    raw, _ = verified_data(data, "scale-holdout")
    if sha256(data / "scale-holdout.parquet") != prior_lock["inputs_sha256"]["scale-holdout"]:
        raise ValueError("E11 development input hash differs")
    anchors_x = feature_frame(clean(raw))
    estimators = {"reference": ref_model}
    for row in prior_lock["candidates"]:
        path = e13 / row["artifact"]
        if sha256(path) != row["artifact_sha256"]:
            raise ValueError("A frozen E13 estimator has changed")
        estimators[row["key"]] = joblib.load(path)
    anchors = {key: np.sort(predict(bundle["model"], anchors_x, bundle["features"]))
               for key, bundle in estimators.items()}

    rows = []
    for key, members in COMBINATIONS.items():
        artifact = {"estimators": [{**estimators[name], "anchors": anchors[name] if len(members) > 1 else None}
                                   for name in members]}
        outcomes = []
        for name, _, x, y, ref, baseline in calibrations:
            score = rank_scores(artifact, x)
            result = budget_metrics(y, ref, score, baselines["balanced"], FRACTION)
            outcomes.append({"set": name, "delta_tp": result["TP"] - baseline["TP"],
                             "delta_fp": result["FP"] - baseline["FP"], **result})
        path = dest / f"{key}.joblib"
        joblib.dump(artifact, path, compress=3)
        rows.append({"key": key, "name": NAMES[key], "members": list(members),
                     "comparisons": outcomes, "artifact_sha256": sha256(path)})
        print("E14 development", key, [(row["TP"], row["FP"], row["delta_tp"]) for row in outcomes], flush=True)

    def selection_key(row):
        comparisons = row["comparisons"]
        return (sum(item["delta_tp"] for item in comparisons),
                min(item["delta_tp"] for item in comparisons),
                np.mean([item["AP"] for item in comparisons]))

    selected = max(rows, key=selection_key)["key"]
    write_json(lock_path, {
        "selected": selected, "fraction": FRACTION, "candidates": rows,
        "reference_policies": baselines, "reference_sha256": prior_lock["reference_sha256"],
        "e13_lock_sha256": sha256(prior_lock_path),
        "test_months": prior_lock["test_months"],
        "inputs_sha256": {**prior_lock["inputs_sha256"], "e13-test": prior_test["test_sha256"]},
        "development": [{"name": name, "source": manifest, "n": len(y), "positives": int(y.sum()),
                         "baseline": metrics} for name, manifest, _, y, _, metrics in calibrations],
        "rule": "top_floor_of_frozen_fraction_times_reference_alert_count",
        "selection_rule": "sum_added_true_positives_then_min_added_tp_then_mean_ap",
    })
    print("E14 LOCKED", selected, FRACTION, flush=True)


def evaluate(data, dest):
    path = dest / "locked.json"
    lock = json.loads(path.read_text())
    result_file = dest / "e14.json"
    if result_file.exists():
        raise FileExistsError("E14 test has already been scored")
    if any(sha256(data / f"{name}.parquet") != digest for name, digest in lock["inputs_sha256"].items()):
        raise ValueError("A frozen input differs")
    chosen = next(row for row in lock["candidates"] if row["key"] == lock["selected"])
    model_path = dest / f"{chosen['key']}.joblib"
    if (sha256(model_path), sha256(REFERENCE_PATH)) != (chosen["artifact_sha256"], lock["reference_sha256"]):
        raise ValueError("A frozen model differs")
    raw, source = verified_data(data, "e14-test")
    if [item["month"] for item in source["months"]] != lock["test_months"]:
        raise ValueError("Unexpected evaluation months")
    for part in lock["development"]:
        groups = {item["month"]: set(item["groups"]) for item in part["source"]["months"]}
        if any(groups[item["month"]].intersection(item["groups"]) for item in source["months"]):
            raise ValueError(f"E14 shares Parquet groups with {part['name']}")
    for name in (*lock["inputs_sha256"], "holdout"):
        used = pd.read_parquet(data / f"{name}.parquet", columns=["video_id"])["video_id"]
        if not set(raw["video_id"]).isdisjoint(used):
            raise ValueError(f"E14 shares video IDs with {name}")

    raw["_sampling_cluster"] = np.concatenate([
        np.repeat(item["groups"], item["rows"] // len(item["groups"])) for item in source["months"]
    ])
    test = clean(raw)
    x, y = feature_frame(test), test["is_viral"].to_numpy()
    old, new = joblib.load(REFERENCE_PATH), joblib.load(model_path)
    baseline = predict(old["model"], x, old["features"])
    score = rank_scores(new, x)
    policies = lock["reference_policies"]
    ranks, flags = review_queue(baseline, score, policies["balanced"], lock["fraction"])
    pd.DataFrame({"is_viral": y, "xgb_score": baseline, "candidate_score": score,
                  "candidate_rank": ranks, "candidate_flag": flags.astype(int)}).to_csv(
        dest / "e14_scores.csv.gz", index=False, compression={"method": "gzip", "mtime": 0})
    outcomes = [
        {"key": "balanced", "name": "XGBoost · теңгерімді шек", **measurements(y, baseline, policies["balanced"])},
        {"key": "strict", "name": "XGBoost · сақтық шегі", **measurements(y, baseline, policies["strict"])},
        {"key": "candidate", "name": chosen["name"], **measurements(y, score, None, flags=flags)},
    ]
    a, _, b = outcomes
    report = {
        "n": len(test), "positives": int(y.sum()), "selected": lock["selected"], "quota": int(flags.sum()),
        "source": source, "test_sha256": sha256(data / "e14-test.parquet"),
        "scored_id_sha256": id_digest(test), "selection_sha256": sha256(path),
        "shared_video_ids": 0, "shared_row_groups": 0, "outcomes": outcomes,
        "delta_tp": b["TP"] - a["TP"], "delta_fp": b["FP"] - a["FP"],
        "joint_target_met": b["TP"] > a["TP"] and b["FP"] < a["FP"],
        "ap_difference_interval": percentile_ap_delta(y, baseline, score, test, source),
        "geography": geography(test),
    }
    write_json(result_file, report)
    print("E14", len(test), int(y.sum()), [(row["key"], row["TP"], row["FP"], row["AP"])
                                            for row in outcomes], flush=True)


def publish(dest, results):
    report = json.loads((dest / "e14.json").read_text())
    lock = json.loads((dest / "locked.json").read_text())
    winner = next(row for row in lock["candidates"] if row["key"] == lock["selected"])
    model = dest / f"{winner['key']}.joblib"
    if (sha256(dest / "locked.json"), sha256(model)) != (report["selection_sha256"], winner["artifact_sha256"]):
        raise ValueError("E14 results no longer match the frozen selection")
    for name in ("e14.json", "e14_scores.csv.gz"):
        shutil.copyfile(dest / name, results / name)
    shutil.copyfile(dest / "locked.json", results / "e14_selection.json")
    if report["joint_target_met"]:
        shutil.copyfile(model, results / "e14_model.joblib")
    plot_alert_counts(report, results, "e14")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=["develop", "evaluate", "publish"])
    parser.add_argument("--data", type=Path, default=Path("research_data"))
    parser.add_argument("--e13", type=Path, default=Path("research_run/alert-quality"))
    parser.add_argument("--output", type=Path, default=Path("research_run/review-budget"))
    parser.add_argument("--results", type=Path, default=RESULTS)
    args = parser.parse_args()
    if args.step == "develop":
        develop(args.data, args.e13, args.output)
    elif args.step == "evaluate":
        evaluate(args.data, args.output)
    else:
        publish(args.output, args.results)


if __name__ == "__main__":
    main()
