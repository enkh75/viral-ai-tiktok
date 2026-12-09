"""E11: train on VIRAL-160K and evaluate on a fresh temporal cohort."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

from research.acquire import HOLDOUT_MONTHS, SCALE_HOLDOUT_MONTHS, id_digest
from research.evaluate import geography, percentile_ap_delta, source_manifest
from research.features import clean, feature_frame
from research.train import (ROOT, SEED, Trial, check_legacy, fit, input_columns, measurements,
                            predict, run_trial, sha256, split, threshold_for, write_json)

COHORT = "VIRAL-160K"
BASELINE = ROOT / "tiktok_viral_model.pkl"
TRIALS = [
    Trial("E11", "LightGBM · VIRAL-160K", "lgbm"),
    Trial("E11", "LightGBM + SMOTENC · VIRAL-160K", "lgbm", sampler="smotenc"),
    Trial("E11", "Dummy Classifier · VIRAL-160K", "dummy"),
    Trial("E11", "Logistic Regression · VIRAL-160K", "lr",
          params={"C": .01, "penalty": "l2", "solver": "liblinear"}),
    Trial("E11", "CatBoost · VIRAL-160K", "cat",
          params={"depth": 5, "iterations": 250, "learning_rate": .04, "l2_leaf_reg": 5}),
    Trial("E11", "Random Forest · VIRAL-160K", "rf"),
    Trial("E11", "XGBoost · VIRAL-160K", "xgb"),
]
ARTIFACT_KEYS = {"lgbm": "lightgbm", "dummy": "dummy", "lr": "logistic-regression",
                 "cat": "catboost", "rf": "random-forest", "xgb": "xgboost"}


def dataset_path(data, name):
    return data / f"{name}.parquet"


def source_data(data, name):
    path = dataset_path(data, name)
    raw = pd.read_parquet(path)
    return raw, source_manifest(path, raw, name)


def development_partitions(cleaned, features, origin):
    train, validation, reserved = split(cleaned, features)
    parts = pd.Series(index=cleaned.index, dtype="object")
    parts.loc[train] = "train"
    parts.loc[validation] = "validation"
    parts.loc[reserved] = "archived_test" if origin == "legacy" else "reserved_test"
    identifiers = cleaned[["video_id", "is_viral"]].assign(origin=origin, partition=parts)
    return train, validation, identifiers


def develop(data, output, continue_training=False):
    output.mkdir(parents=True, exist_ok=True)
    lock_path = output / "locked_selection.json"
    if (output / "e11.json").exists():
        raise FileExistsError("Use a fresh output directory after E11 evaluation")
    previous = {}
    previous_trials = {}
    if lock_path.exists():
        if not continue_training:
            raise FileExistsError("Use a fresh output directory or explicitly resume the frozen trials")
        prior = json.loads(lock_path.read_text())
        for name in ("legacy", "expansion"):
            if sha256(dataset_path(data, name)) != prior[f"{name}_sha256"]:
                raise ValueError(f"Cannot resume after changing the {name} source")
        previous = {row["name"]: row for row in prior["validation"]}
        previous_trials = {row["name"]: row for row in json.loads((output / "cv_trials.json").read_text())}

    raw_legacy, legacy_source = source_data(data, "legacy")
    raw_expansion, expansion_source = source_data(data, "expansion")
    legacy = clean(raw_legacy)
    check_legacy(raw_legacy, legacy)
    overlap = raw_expansion["video_id"].isin(raw_legacy["video_id"])
    expansion = clean(raw_expansion.loc[~overlap].copy())
    if not set(legacy["video_id"]).isdisjoint(expansion["video_id"]):
        raise ValueError("VIRAL-50K and the additional data share video IDs")

    raw_combined = pd.concat([raw_legacy.assign(origin="legacy"),
                              raw_expansion.loc[~overlap].assign(origin="expansion")], ignore_index=True)
    combined_path = data / "viral160k.parquet"
    raw_combined.to_parquet(combined_path, index=False)
    eligible = pd.concat([legacy, expansion], ignore_index=True)

    old_x, extra_x = feature_frame(legacy), feature_frame(expansion)
    old_train, old_val, old_ids = development_partitions(legacy, old_x, "legacy")
    extra_train, extra_val, extra_ids = development_partitions(expansion, extra_x, "expansion")
    membership = pd.concat([old_ids, extra_ids], ignore_index=True)
    if membership["video_id"].duplicated().any():
        raise ValueError("Duplicate video IDs after assigning partitions")
    membership.to_csv(output / "partitions.csv.gz", index=False, compression={"method": "gzip", "mtime": 0})

    xtrain = pd.concat([old_x.loc[old_train], extra_x.loc[extra_train]], ignore_index=True)
    ytrain = pd.concat([legacy.loc[old_train, "is_viral"], expansion.loc[extra_train, "is_viral"]],
                       ignore_index=True)
    xval = pd.concat([old_x.loc[old_val], extra_x.loc[extra_val]], ignore_index=True)
    yval = pd.concat([legacy.loc[old_val, "is_viral"], expansion.loc[extra_val, "is_viral"]],
                     ignore_index=True)
    counts = membership.groupby(["origin", "partition"])["is_viral"].agg(["size", "sum"]).reset_index()
    counts = counts.rename(columns={"size": "n", "sum": "viral"}).to_dict("records")
    dataset = {
        "name": COHORT, "raw": len(raw_combined), "eligible": len(eligible),
        "viral": int(eligible["is_viral"].sum()), "duplicate_with_legacy": int(overlap.sum()),
        "legacy_raw": len(raw_legacy), "legacy_eligible": len(legacy),
        "expansion_raw": len(raw_expansion), "expansion_eligible": len(expansion),
        "train": len(xtrain), "train_viral": int(ytrain.sum()),
        "validation": len(xval), "validation_viral": int(yval.sum()),
        "reserved": len(eligible) - len(ytrain) - len(yval), "partitions": counts,
        "country": geography(eligible), "legacy_country": geography(legacy),
        "raw_id_sha256": id_digest(raw_combined),
        "legacy_source": legacy_source, "expansion_source": expansion_source,
    }
    write_json(output / "dataset.json", dataset)
    print(COHORT, len(raw_combined), len(eligible), "Train:", len(xtrain), "Validation:", len(xval), flush=True)

    folds = list(StratifiedKFold(3, shuffle=True, random_state=SEED).split(xtrain, ytrain))
    trials, validation = [], []
    for trial in TRIALS:
        saved = previous.get(trial.name)
        if (saved and saved["configuration"] == asdict(trial)
                and sha256(output / saved["artifact"]) == saved["artifact_sha256"]):
            trials.append(previous_trials[trial.name])
            validation.append(saved)
            continue
        record = run_trial(trial, xtrain, ytrain, folds, output, trials)
        if record["status"] != "complete":
            continue
        estimator = fit(trial, xtrain, ytrain)
        columns = input_columns(trial)
        scores = predict(estimator, xval, columns)
        metrics = measurements(yval, scores, .5 if trial.family == "dummy" else threshold_for(yval, scores))
        key = "smotenc" if trial.sampler else ARTIFACT_KEYS[trial.family]
        path = output / f"expanded-{key}.joblib"
        joblib.dump({"model": estimator, "features": columns}, path, compress=3)
        validation.append({"name": trial.name, "configuration": asdict(trial), "cv_ap": record["cv_ap"],
                           "artifact": path.name, "artifact_sha256": sha256(path), **metrics})
        print("Validation", trial.name, metrics["AP"], flush=True)

    write_json(output / "cv_trials.json", trials)
    if not validation:
        raise RuntimeError("No expanded model completed validation")
    selected = max(validation, key=lambda row: row["AP"])
    write_json(lock_path, {
        "selected": selected["name"], "validation": validation,
        "baseline_sha256": sha256(BASELINE), "legacy_sha256": sha256(dataset_path(data, "legacy")),
        "expansion_sha256": sha256(dataset_path(data, "expansion")), "combined_sha256": sha256(combined_path),
        "partition_sha256": sha256(output / "partitions.csv.gz"),
        "evaluation_months": SCALE_HOLDOUT_MONTHS, "seed": SEED,
    })


def evaluate_scale(data, output):
    lock_path = output / "locked_selection.json"
    lock = json.loads(lock_path.read_text())
    inputs = {"baseline": BASELINE, "legacy": dataset_path(data, "legacy"),
              "expansion": dataset_path(data, "expansion"), "combined": data / "viral160k.parquet",
              "partition": output / "partitions.csv.gz"}
    if any(sha256(path) != lock[f"{name}_sha256"] for name, path in inputs.items()):
        raise ValueError("E11 data, partitions or baseline no longer match the frozen run")

    dev = pd.read_parquet(inputs["combined"], columns=["video_id", "posted_at"])
    raw_holdout, manifest = source_data(data, "scale-holdout")
    if [item["month"] for item in manifest["months"]] != lock["evaluation_months"]:
        raise ValueError("Unexpected E11 evaluation period")
    if not set(dev["video_id"]).isdisjoint(raw_holdout["video_id"]):
        raise ValueError("E11 and development share a video ID")
    e10_path = dataset_path(data, "holdout")
    if e10_path.exists():
        old_holdout = pd.read_parquet(e10_path, columns=["video_id"])
        if not set(old_holdout["video_id"]).isdisjoint(raw_holdout["video_id"]):
            raise ValueError("E10 and E11 share a video ID")
    raw_holdout["_sampling_cluster"] = np.concatenate([
        np.repeat(month["groups"], month["rows"] // len(month["groups"]))
        for month in manifest["months"]])
    holdout = clean(raw_holdout)
    date_months = set(holdout["posted_at"].dt.strftime("%Y-%m"))
    if (date_months != set(SCALE_HOLDOUT_MONTHS) or date_months.intersection(HOLDOUT_MONTHS)
            or holdout["posted_at"].min() <= dev["posted_at"].max()):
        raise ValueError("The E11 cohort is not temporally independent")
    x, y = feature_frame(holdout), holdout["is_viral"].to_numpy()

    baseline = joblib.load(BASELINE)
    baseline_scores = predict(baseline["model"], x, baseline["features"])
    outcomes = [{"name": "Бастапқы LightGBM · VIRAL-50K", "scores": "baseline_score",
                 **measurements(y, baseline_scores, baseline["threshold"])}]
    score_columns = {"is_viral": y, "baseline_score": baseline_scores}
    intervals = []
    for config in lock["validation"]:
        path = output / config["artifact"]
        if sha256(path) != config["artifact_sha256"]:
            raise ValueError(f"Frozen E11 artifact changed: {path}")
        artifact = joblib.load(path)
        scores = predict(artifact["model"], x, artifact["features"])
        metrics = measurements(y, scores, config["Threshold"])
        name = config["name"]
        family = config["configuration"]["family"]
        column = "smotenc" if config["configuration"]["sampler"] else ARTIFACT_KEYS[family]
        outcomes.append({"name": name, "scores": f"{column}_score", **metrics})
        intervals.append({"name": name, "ap_difference": metrics["AP"] - outcomes[0]["AP"],
                          **percentile_ap_delta(y, baseline_scores, scores, holdout, manifest)})
        score_columns[f"{column}_score"] = scores

    pd.DataFrame(score_columns).to_csv(output / "e11_scores.csv.gz", index=False,
                                       compression={"method": "gzip", "mtime": 0})
    result = {
        "eid": "E11", "n": len(holdout), "viral": int(y.sum()), "raw": len(raw_holdout),
        "positive_fraction": float(y.mean()), "period": SCALE_HOLDOUT_MONTHS,
        "country": geography(holdout), "source": manifest, "holdout_id_sha256": id_digest(holdout),
        "holdout_parquet_sha256": sha256(dataset_path(data, "scale-holdout")),
        "development_overlap": 0, "e10_overlap": 0 if e10_path.exists() else None,
        "selection_sha256": sha256(lock_path), "selected": lock["selected"],
        "baseline": outcomes[0], "outcomes": outcomes, "intervals": intervals,
    }
    write_json(output / "e11.json", result)
    for row in outcomes:
        print("E11", row["name"], "AP", row["AP"], "TP", row["TP"], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=["train", "evaluate"])
    parser.add_argument("--data", type=Path, default=Path("research_data"))
    parser.add_argument("--output", type=Path, default=Path("research_run/scale"))
    parser.add_argument("--continue-training", action="store_true",
                        help="Reuse verified trials before the independent test has been scored.")
    args = parser.parse_args()
    if args.step == "train":
        develop(args.data, args.output, args.continue_training)
    else:
        evaluate_scale(args.data, args.output)


if __name__ == "__main__":
    main()
