"""E13: maximize true alerts within a lower false-alert budget."""
import argparse
from dataclasses import asdict
from importlib.metadata import version
import json
from pathlib import Path
import shutil

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline

from research.acquire import E13_TRAIN_MONTHS, REFINED_HOLDOUT_MONTHS, id_digest
from research.evaluate import curves, geography, percentile_ap_delta
from research.features import clean, feature_frame
from research.refine import verified_data
from research.train import (ROOT, Trial, input_columns, measurements, predict,
                            predictor, preprocessor, sha256, write_json)

RESULTS = ROOT / "research" / "results"
REFERENCE_PATH = RESULTS / "e12_model.joblib"
REFERENCE_REPORT = RESULTS / "e12.json"
FP_FRACTION = .75
TEXT_SETTINGS = {
    "word": dict(token_pattern=r"(?u)\b[^\W\d_]{2,}\b", ngram_range=(1, 2), max_features=18000),
    "char": dict(analyzer="char", ngram_range=(3, 4), max_features=22000),
}
CANDIDATES = {
    "xgb": Trial("E13", "XGBoost · 19 белгі", "xgb", advanced=True),
    "lightgbm": Trial("E13", "LightGBM · 19 белгі", "lgbm", advanced=True,
                      params={"n_estimators": 300, "num_leaves": 15, "min_child_samples": 60,
                              "reg_lambda": 3.0}),
    "catboost": Trial("E13", "CatBoost · 19 белгі", "cat", advanced=True,
                      params={"iterations": 350, "depth": 5, "l2_leaf_reg": 7}),
    "caption_lr": Trial("E13", "Logistic Regression · сөздер мен таңбалар TF-IDF", "lr",
                        advanced=True, text=True, params={"solver": "liblinear", "C": .3}),
}


def threshold_under_budget(y, scores, max_fp):
    """Group tied scores, then maximize TP, preferring fewer FP and higher thresholds."""
    order = np.argsort(-scores, kind="stable")
    sorted_scores = scores[order]
    end = np.r_[np.flatnonzero(sorted_scores[1:] != sorted_scores[:-1]), len(scores) - 1]
    tp = np.cumsum(np.asarray(y)[order])[end]
    fp = end + 1 - tp
    feasible = np.flatnonzero((fp <= max_fp) & (tp > 0))
    if not len(feasible):
        return float(np.nextafter(sorted_scores[0], np.inf))
    chosen = max(feasible, key=lambda i: (tp[i], -fp[i], sorted_scores[end[i]]))
    return float(sorted_scores[end[chosen]])


def expanded_training(data, scale):
    protocol = json.loads((scale / "locked_selection.json").read_text())
    dev_path = data / "viral160k.parquet"
    partition = scale / "partitions.csv.gz"
    if (sha256(dev_path), sha256(partition)) != (protocol["combined_sha256"], protocol["partition_sha256"]):
        raise ValueError("Input checksums differ from the VIRAL-160K training lock")
    dev = clean(pd.read_parquet(dev_path))
    membership = pd.read_csv(partition, dtype={"video_id": "uint64"})
    ids = membership.loc[membership["partition"].eq("train"), "video_id"]
    train = dev.loc[dev["video_id"].isin(ids)]
    if len(train) != len(ids):
        raise ValueError("Unexpected VIRAL-160K training identifiers")
    raw, manifest = verified_data(data, "e13-train")
    extra = clean(raw)
    if [item["month"] for item in manifest["months"]] != E13_TRAIN_MONTHS:
        raise ValueError("Supplement uses unexpected months")
    if not set(dev["video_id"]).isdisjoint(raw["video_id"]):
        raise ValueError("Supplement has IDs in VIRAL-160K")
    combined = pd.concat([train, extra], ignore_index=True)
    return combined, {
        "original_n": len(train), "original_viral": int(train["is_viral"].sum()),
        "supplement_raw": len(raw), "supplement_n": len(extra),
        "supplement_viral": int(extra["is_viral"].sum()), "n": len(combined),
        "positives": int(combined["is_viral"].sum()), "source": manifest,
        "geography": geography(extra), "train_id_sha256": id_digest(combined),
        "partition_sha256": sha256(partition),
    }


def fit_candidate(trial, x, y):
    columns = input_columns(trial)
    estimator = predictor(trial, y)
    if trial.family == "cat":
        model = estimator
    else:
        steps = preprocessor(trial)
        if trial.text:
            encoder = steps[0][1]
            transformers = [item for item in encoder.transformers if item[0] != "text"]
            for key, params in TEXT_SETTINGS.items():
                vectorizer = TfidfVectorizer(min_df=8, sublinear_tf=True, dtype=np.float32, **params)
                transformers.append((key, vectorizer, "caption"))
            steps = [("preprocessor", ColumnTransformer(transformers))]
        model = Pipeline([*steps, ("classifier", estimator)])
    model.fit(x[columns], y)
    return {"model": model, "features": columns}


def development(data, scale, dest):
    dest.mkdir(parents=True, exist_ok=True)
    lock_path = dest / "locked.json"
    if lock_path.exists():
        raise FileExistsError("Use a fresh directory for another development run")
    train, train_info = expanded_training(data, scale)
    raw_selection, selection_source = verified_data(data, "scale-holdout")
    raw_cal, cal_source = verified_data(data, "refined-holdout")
    selection, cal = clean(raw_selection), clean(raw_cal)
    train_ids, select_ids, cal_ids = (set(frame["video_id"]) for frame in (train, raw_selection, raw_cal))
    if train_ids & select_ids or train_ids & cal_ids or select_ids & cal_ids:
        raise ValueError("Development partitions overlap")
    if not train["posted_at"].max() < selection["posted_at"].min() < cal["posted_at"].min():
        raise ValueError("Development periods are out of order")

    reference = joblib.load(REFERENCE_PATH)
    previous = json.loads(REFERENCE_REPORT.read_text())
    policies = {key: previous["models"][previous["selected"]][key]["Threshold"]
                for key in ("balanced", "strict")}
    train_x, train_y = feature_frame(train), train["is_viral"]
    sel_x, sel_y = feature_frame(selection), selection["is_viral"]
    ref_scores = predict(reference["model"], sel_x, reference["features"])
    sel_ref = {key: measurements(sel_y, ref_scores, threshold) for key, threshold in policies.items()}
    sel_budget = int(FP_FRACTION * sel_ref["balanced"]["FP"])
    print("TRAIN", train_info["n"], train_info["positives"], "E11 FP budget", sel_budget, flush=True)
    rows = []

    def register(key, trial, x, y):
        bundle = fit_candidate(trial, x, y)
        path = dest / f"{key}.joblib"
        joblib.dump(bundle, path, compress=3)
        scores = predict(bundle["model"], sel_x, bundle["features"])
        threshold = threshold_under_budget(sel_y, scores, sel_budget)
        metrics = measurements(sel_y, scores, threshold)
        parameters = bundle["model"].get_params(deep=False)
        if isinstance(bundle["model"], Pipeline):
            parameters = bundle["model"].named_steps["classifier"].get_params(deep=False)
        parameters = {key: "NaN" if isinstance(value, float) and np.isnan(value) else value
                      for key, value in parameters.items()}
        row = {"key": key, "configuration": asdict(trial), "estimator_params": parameters,
               "training_n": len(x), "n_features": len(bundle["features"]),
               "artifact": path.name, "artifact_sha256": sha256(path), "metrics": metrics}
        rows.append(row)
        write_json(dest / "selection_trials.json", rows)
        print("E11", key, metrics["TP"], metrics["FP"], round(metrics["AP"], 6), flush=True)

    for key, trial in CANDIDATES.items():
        register(key, trial, train_x, train_y)
    selected = max(rows, key=lambda row: (row["metrics"]["TP"], row["metrics"]["AP"],
                                           -row["metrics"]["FP"], row["key"]))
    cal_x, cal_y = feature_frame(cal), cal["is_viral"]
    ref_cal_scores = predict(reference["model"], cal_x, reference["features"])
    cal_ref = {key: measurements(cal_y, ref_cal_scores, threshold) for key, threshold in policies.items()}
    cal_budget = int(FP_FRACTION * cal_ref["balanced"]["FP"])
    chosen = joblib.load(dest / selected["artifact"])
    cal_scores = predict(chosen["model"], cal_x, chosen["features"])
    threshold = threshold_under_budget(cal_y, cal_scores, cal_budget)
    write_json(lock_path, {
        "selected": selected["key"], "candidates": rows,
        "training": train_info, "fraction": FP_FRACTION, "text_settings": TEXT_SETTINGS,
        "versions": {name: version(name) for name in ("scikit-learn", "xgboost", "lightgbm", "catboost",
                                                       "pandas", "numpy", "pyarrow")},
        "selection": {"source": selection_source, "n": len(selection), "positives": int(sel_y.sum()),
                      "reference": sel_ref, "fp_budget": sel_budget},
        "calibration": {"source": cal_source, "n": len(cal), "positives": int(cal_y.sum()),
                        "reference": cal_ref, "candidate": measurements(cal_y, cal_scores, threshold),
                        "fp_budget": cal_budget},
        "inputs_sha256": {name: sha256(data / f"{name}.parquet") for name in
                          ("viral160k", "e13-train", "scale-holdout", "refined-holdout")},
        "reference_sha256": sha256(REFERENCE_PATH), "reference_report_sha256": sha256(REFERENCE_REPORT),
        "test_months": REFINED_HOLDOUT_MONTHS,
        "test_success_rule": "candidate_tp_gt_reference_balanced_and_candidate_fp_lt_reference_balanced",
    })
    print("LOCKED", selected["key"], threshold, "E12 FP budget", cal_budget, flush=True)


def evaluate(data, dest):
    result_path = dest / "e13.json"
    if result_path.exists():
        raise FileExistsError("E13 has already been evaluated in this directory")
    path = dest / "locked.json"
    lock = json.loads(path.read_text())
    if any(sha256(data / f"{name}.parquet") != checksum for name, checksum in lock["inputs_sha256"].items()):
        raise ValueError("A locked development input has changed")
    selected = next(row for row in lock["candidates"] if row["key"] == lock["selected"])
    model_path = dest / selected["artifact"]
    if ((sha256(model_path), sha256(REFERENCE_PATH), sha256(REFERENCE_REPORT))
            != (selected["artifact_sha256"], lock["reference_sha256"], lock["reference_report_sha256"])):
        raise ValueError("A locked model or threshold report has changed")
    raw, source = verified_data(data, "e13-test")
    if [item["month"] for item in source["months"]] != lock["test_months"]:
        raise ValueError("Unexpected test months")
    prior_groups = {item["month"]: set(item["groups"]) for item in lock["calibration"]["source"]["months"]}
    if any(prior_groups[item["month"]].intersection(item["groups"]) for item in source["months"]):
        raise ValueError("E13 and E12 must use different Parquet row groups")
    for name in (*lock["inputs_sha256"], "holdout"):
        prior_ids = pd.read_parquet(data / f"{name}.parquet", columns=["video_id"])["video_id"]
        if not set(raw["video_id"]).isdisjoint(prior_ids):
            raise ValueError(f"The new test set shares IDs with {name}")

    raw["_sampling_cluster"] = np.concatenate([
        np.repeat(item["groups"], item["rows"] // len(item["groups"])) for item in source["months"]
    ])
    test = clean(raw)
    x, y = feature_frame(test), test["is_viral"].to_numpy()
    ref, model = joblib.load(REFERENCE_PATH), joblib.load(model_path)
    baseline = predict(ref["model"], x, ref["features"])
    candidate = predict(model["model"], x, model["features"])
    scores = pd.DataFrame({"is_viral": y, "xgb_score": baseline, "candidate_score": candidate})
    scores.to_csv(dest / "e13_scores.csv.gz", index=False, compression={"method": "gzip", "mtime": 0})
    rows = [
        {"key": key, "name": label, **measurements(y, baseline, lock["calibration"]["reference"][key]["Threshold"])}
        for key, label in (("balanced", "XGBoost · теңгерімді шек"), ("strict", "XGBoost · сақтық шегі"))
    ]
    rows.append({"key": "candidate", "name": selected["configuration"]["name"],
                 **measurements(y, candidate, lock["calibration"]["candidate"]["Threshold"])})
    before, _, after = rows
    delta_tp, delta_fp = after["TP"] - before["TP"], after["FP"] - before["FP"]
    write_json(result_path, {
        "eid": "E13", "n": len(test), "positives": int(y.sum()), "source": source,
        "test_sha256": sha256(data / "e13-test.parquet"), "scored_id_sha256": id_digest(test),
        "selection_sha256": sha256(path), "selected": lock["selected"],
        "shared_video_ids": 0, "shared_e12_row_groups": 0,
        "outcomes": rows, "delta_tp": delta_tp, "delta_fp": delta_fp,
        "joint_target_met": delta_tp > 0 and delta_fp < 0,
        "ap_difference_interval": percentile_ap_delta(y, baseline, candidate, test, source),
        "geography": geography(test),
        "curves": {"baseline": curves(y, baseline), "candidate": curves(y, candidate)},
    })
    print("E13", len(test), int(y.sum()), [(row["key"], row["TP"], row["FP"], row["AP"])
                                            for row in rows], flush=True)


def publish(dest, results):
    report = json.loads((dest / "e13.json").read_text())
    lock = json.loads((dest / "locked.json").read_text())
    selected = next(row for row in lock["candidates"] if row["key"] == lock["selected"])
    model = dest / selected["artifact"]
    if (sha256(model), sha256(dest / "locked.json")) != (selected["artifact_sha256"], report["selection_sha256"]):
        raise ValueError("E13 artifacts changed after evaluation")
    results.mkdir(parents=True, exist_ok=True)
    for name in ("e13.json", "e13_scores.csv.gz"):
        shutil.copyfile(dest / name, results / name)
    shutil.copyfile(dest / "locked.json", results / "e13_selection.json")
    if report["joint_target_met"]:
        shutil.copyfile(model, results / "e13_model.joblib")

    plot_alert_counts(report, results, "e13")


def plot_alert_counts(report, results, experiment):
    import matplotlib.pyplot as plt

    figures = results / "figures"
    figures.mkdir(exist_ok=True)
    figure, axes = plt.subplots(1, 2, figsize=(10, 3.6), layout="constrained")
    names = ["XGBoost\nтеңгерімді", "XGBoost\nсақтық", f"{experiment.upper()}\nкандидаты"]
    for ax, metric, title in zip(axes, ("TP", "FP"), ("Табылған Viral", "Жалған дабыл")):
        values = [row[metric] for row in report["outcomes"]]
        bars = ax.bar(names, values, color=["#6855AD", "#5472C2", "#148599"], width=.58)
        ax.bar_label(bars, padding=4)
        ax.set(title=title, ylim=(0, max(1, max(values)) * 1.23))
        ax.spines[["top", "right"]].set_visible(False)
    figure.suptitle(f"{experiment.upper()} · бірдей {report['n']:,} бейнедегі нәтижелер")
    figure.savefig(figures / f"{experiment}_alerts.png", dpi=150)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=["develop", "evaluate", "publish"])
    parser.add_argument("--data", type=Path, default=Path("research_data"))
    parser.add_argument("--scale", type=Path, default=Path("research_run/scale"))
    parser.add_argument("--output", type=Path, default=Path("research_run/alert-quality"))
    parser.add_argument("--results", type=Path, default=RESULTS)
    args = parser.parse_args()
    if args.step == "develop":
        development(args.data, args.scale, args.output)
    elif args.step == "evaluate":
        evaluate(args.data, args.output)
    else:
        publish(args.output, args.results)


if __name__ == "__main__":
    main()
