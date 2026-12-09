"""Run E0–E9 on VIRAL-50K. This module has no access to E10 inputs."""
import argparse
from dataclasses import asdict, dataclass, field, replace
import hashlib
import json
from pathlib import Path
import traceback
import warnings

from catboost import CatBoostClassifier
from imblearn.over_sampling import RandomOverSampler, SMOTENC
from imblearn.pipeline import Pipeline
import joblib
from lightgbm import LGBMClassifier
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score, confusion_matrix,
                             f1_score, precision_recall_curve, precision_score,
                             recall_score, roc_auc_score)
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler
from xgboost import XGBClassifier

from research.features import ADVANCED_FEATURES, BASE_FEATURES, CATEGORICAL, clean, feature_frame

SEED = 42
ROOT = Path(__file__).resolve().parents[1]
THREADS = 3
BASE_WARNING = "X does not have valid feature names, but LGBMClassifier was fitted with feature names"


@dataclass(frozen=True)
class Trial:
    eid: str
    name: str
    family: str
    advanced: bool = False
    text: bool = False
    sampler: str = ""
    params: dict = field(default_factory=dict)


TRIALS = [
    Trial("E0", "Dummy Classifier", "dummy"),
    Trial("E0", "Logistic Regression", "lr"),
    Trial("E0", "CatBoost", "cat", params={"iterations": 56}),
    Trial("E0", "LightGBM", "lgbm"),
    Trial("E1", "LightGBM + Random Oversampling", "lgbm", sampler="random"),
    Trial("E2", "LightGBM + SMOTENC", "lgbm", sampler="smotenc"),
    Trial("E3", "LightGBM + 9 жаңа белгі", "lgbm", advanced=True),
    Trial("E4", "LightGBM + TF-IDF", "lgbm", text=True),
    *[Trial("E5", f"LightGBM · {leaves} / {trees} / {leaf}", "lgbm",
            params={"num_leaves": leaves, "n_estimators": trees,
                    "min_child_samples": leaf, "learning_rate": rate, "reg_lambda": l2})
      for leaves, trees, leaf, rate, l2 in
      [(7, 200, 80, .05, 1), (15, 300, 60, .03, 2), (31, 250, 50, .03, 2),
       (15, 500, 30, .05, 1), (7, 350, 120, .03, 5), (31, 500, 30, .05, 5)]],
    *[Trial("E6", f"CatBoost · {depth} / {trees} / {l2}", "cat",
            params={"depth": depth, "iterations": trees, "learning_rate": rate, "l2_leaf_reg": l2})
      for depth, trees, rate, l2 in
      [(4, 150, .04, 3), (5, 250, .04, 5), (6, 200, .03, 7), (7, 300, .03, 7)]],
    *[Trial("E7", f"Logistic Regression · {penalty} / {c}", "lr",
            params={"C": c, "penalty": penalty, "solver": "liblinear"})
      for penalty, c in [("l1", .01), ("l1", .1), ("l1", 1), ("l2", .01),
                         ("l2", .1), ("l2", 1), ("l2", 10)]],
    Trial("E8", "Random Forest", "rf"),
    Trial("E8", "XGBoost", "xgb"),
]


def sha256(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def write_json(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    temporary.replace(path)


def predictor(trial, y):
    params = trial.params
    weighted = None if trial.sampler else "balanced"
    if trial.family == "dummy":
        return DummyClassifier(strategy="most_frequent")
    if trial.family == "lr":
        return LogisticRegression(**({"max_iter": 2000, "class_weight": weighted,
                                      "random_state": SEED} | params))
    if trial.family == "lgbm":
        return LGBMClassifier(**({"n_estimators": 500, "learning_rate": .05, "num_leaves": 31,
                                  "class_weight": weighted, "random_state": SEED,
                                  "verbosity": -1, "n_jobs": THREADS} | params))
    if trial.family == "cat":
        return CatBoostClassifier(**({"iterations": 500, "learning_rate": .05, "depth": 6,
                                     "auto_class_weights": "Balanced", "random_seed": SEED,
                                     "cat_features": CATEGORICAL, "thread_count": THREADS,
                                     "verbose": False, "allow_writing_files": False} | params))
    if trial.family == "rf":
        return RandomForestClassifier(n_estimators=220, min_samples_leaf=5, max_features="sqrt",
                                      class_weight=weighted, n_jobs=THREADS, random_state=SEED)
    return XGBClassifier(n_estimators=300, max_depth=5, learning_rate=.04, min_child_weight=5,
                         colsample_bytree=.9, subsample=.85, tree_method="hist",
                         scale_pos_weight=float(y.eq(0).sum() / y.eq(1).sum()),
                         n_jobs=THREADS, random_state=SEED)


def input_columns(trial):
    return BASE_FEATURES + (ADVANCED_FEATURES if trial.advanced else []) + (["caption"] if trial.text else [])


def preprocessor(trial):
    numeric = [name for name in input_columns(trial) if name not in [*CATEGORICAL, "caption"]]
    one_hot = OneHotEncoder(handle_unknown="ignore")
    if trial.sampler == "smotenc":
        if trial.text:
            raise ValueError("SMOTENC cannot synthesize raw captions")
        ordinal = ColumnTransformer([("num", StandardScaler(), numeric),
                                     ("cat", OrdinalEncoder(handle_unknown="use_encoded_value",
                                                            unknown_value=-1), CATEGORICAL)])
        start = len(numeric)
        indexes = [start, start + 1]
        sampler = SMOTENC(categorical_features=indexes, sampling_strategy=.25,
                          k_neighbors=5, random_state=SEED)
        encode = ColumnTransformer([("num", "passthrough", list(range(start))),
                                    ("cat", one_hot, indexes)])
        return [("ordinal", ordinal), ("resample", sampler), ("preprocessor", encode)]

    columns = [("num", StandardScaler(), numeric), ("cat", one_hot, CATEGORICAL)]
    if trial.text:
        columns.append(("text", TfidfVectorizer(ngram_range=(1, 2), min_df=4, max_features=3500,
                                                sublinear_tf=True, dtype=np.float32), "caption"))
    steps = [("preprocessor", ColumnTransformer(columns))]
    if trial.sampler == "random":
        steps.append(("resample", RandomOverSampler(sampling_strategy=.25, random_state=SEED)))
    return steps


def fit(trial, x, y):
    classifier = predictor(trial, y)
    model = classifier if trial.family in {"cat", "dummy"} else Pipeline(
        [*preprocessor(trial), ("classifier", classifier)])
    return model.fit(x[input_columns(trial)], y)


def predict(model, x, columns):
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=BASE_WARNING)
        return model.predict_proba(x[columns])[:, 1]


def threshold_for(y, scores):
    precision, recall, thresholds = precision_recall_curve(y, scores)
    f1 = 2 * precision[:-1] * recall[:-1] / (precision[:-1] + recall[:-1] + 1e-10)
    return float(thresholds[np.argmax(f1)])


def measurements(y, scores, threshold, *, flags=None):
    pred = scores >= threshold if flags is None else flags
    tn, fp, fn, tp = map(int, confusion_matrix(y, pred, labels=[0, 1]).ravel())
    precision, recall, _ = precision_recall_curve(y, scores)
    increments = -np.diff(recall)
    contributions = increments * precision[:-1]
    auc = roc_auc_score(y, scores)
    return {"AP": average_precision_score(y, scores), "ROC-AUC": auc,
            "Precision": precision_score(y, pred, zero_division=0),
            "Recall": recall_score(y, pred, zero_division=0),
            "F1-score": f1_score(y, pred, zero_division=0), "Accuracy": accuracy_score(y, pred),
            "Threshold": threshold, "TN": tn, "FP": fp, "FN": fn, "TP": tp,
            "ap_sum": float(contributions.sum()),
            "auc_pair_credit": float(auc * (tn + fp) * (fn + tp))}


def run_trial(trial, x, y, folds, output, records):
    row = asdict(trial)
    fold_scores = []
    try:
        for train, valid in folds:
            model = fit(trial, x.iloc[train], y.iloc[train])
            fold_scores.append(float(average_precision_score(
                y.iloc[valid], predict(model, x.iloc[valid], input_columns(trial)))))
        row |= {"status": "complete", "fold_ap": fold_scores,
                "cv_ap": float(np.mean(fold_scores)), "cv_sd": float(np.std(fold_scores))}
    except Exception:
        row |= {"status": "failed", "fold_ap": fold_scores, "error": traceback.format_exc()}
    records.append(row)
    write_json(output / "cv_trials.json", records)
    print(trial.eid, trial.name, row.get("cv_ap", row["status"]), flush=True)
    return row


def check_legacy(raw, cleaned):
    first_ids = [7454830013087485202, 7455805637407165729, 7455662753500400914,
                 7455317288690978055, 7455309057067339015]
    counts = (len(raw), raw["type"].eq("video").sum(), len(cleaned), cleaned["is_viral"].sum())
    if raw["video_id"].head().tolist() != first_ids or counts != (50000, 46961, 46838, 776):
        raise ValueError(f"VIRAL-50K did not match notebook fingerprints: {counts}")


def split(cleaned, x):
    y = cleaned["is_viral"]
    train, temp = train_test_split(x.index, test_size=.30, random_state=SEED, stratify=y)
    val, old_test = train_test_split(temp, test_size=.50, random_state=SEED, stratify=y.loc[temp])
    return train, val, old_test


def develop(data, output, resume_cv=False):
    output.mkdir(parents=True, exist_ok=True)
    if (output / "locked_selection.json").exists():
        raise FileExistsError("Use a fresh output directory for a new development run")
    raw = pd.read_parquet(data)
    cleaned = clean(raw)
    check_legacy(raw, cleaned)
    x = feature_frame(cleaned)
    train, val, unused = split(cleaned, x)
    xtrain, ytrain = x.loc[train], cleaned.loc[train, "is_viral"]
    xval, yval = x.loc[val], cleaned.loc[val, "is_viral"]
    folds = list(StratifiedKFold(3, shuffle=True, random_state=SEED).split(xtrain, ytrain))

    records, successful = [], []
    previous = {}
    if resume_cv:
        for row in json.loads((output / "cv_trials.json").read_text()):
            previous[(row["eid"], row["name"])] = row
    for trial in TRIALS:
        configuration = asdict(trial)
        saved = previous.get((trial.eid, trial.name))
        if (saved and saved["status"] == "complete" and
                all(saved[key] == value for key, value in configuration.items())):
            row = saved
            records.append(row)
        else:
            row = run_trial(trial, xtrain, ytrain, folds, output, records)
        if row["status"] == "complete":
            successful.append((trial, row))

    # Predefined combination rule based solely on the development folds.
    lgbm_base = next(row["cv_ap"] for trial, row in successful if trial.name == "LightGBM")
    lgbm = max((p for p in successful if p[0].eid == "E5"), key=lambda p: p[1]["cv_ap"])
    reweight = max((p for p in successful if p[0].eid in {"E1", "E2"}), key=lambda p: p[1]["cv_ap"])
    winners = {trial.eid: row["cv_ap"] for trial, row in successful if trial.eid in {"E3", "E4"}}
    sampler = reweight[0].sampler if reweight[1]["cv_ap"] > lgbm_base else ""
    combined = replace(lgbm[0], eid="E9", name="LightGBM · біріктірілген әдістер",
                       advanced=winners.get("E3", 0) > lgbm_base,
                       text=sampler != "smotenc" and winners.get("E4", 0) > lgbm_base,
                       sampler=sampler)
    row = run_trial(combined, xtrain, ytrain, folds, output, records)
    if row["status"] == "complete":
        successful.append((combined, row))

    ranked = sorted(successful, key=lambda p: p[1]["cv_ap"], reverse=True)
    first = next(trial for trial, _ in ranked if trial.family != "dummy")
    second = next(trial for trial, _ in ranked if trial.family not in {first.family, "dummy"})
    ensemble = Trial("E9", "Екі үздік модельдің ансамблі", "ensemble",
                     params={"members": [asdict(first), asdict(second)], "weights": [.5, .5]})
    fold_ap = []
    for fold_train, fold_val in folds:
        scores = [predict(fit(trial, xtrain.iloc[fold_train], ytrain.iloc[fold_train]),
                          xtrain.iloc[fold_val], input_columns(trial)) for trial in (first, second)]
        fold_ap.append(float(average_precision_score(ytrain.iloc[fold_val], np.mean(scores, axis=0))))
    row = asdict(ensemble) | {"status": "complete", "fold_ap": fold_ap,
                              "cv_ap": float(np.mean(fold_ap)), "cv_sd": float(np.std(fold_ap))}
    records.append(row)
    write_json(output / "cv_trials.json", records)
    successful.append((ensemble, row))

    chosen = []
    for eid in dict.fromkeys(t.eid for t, _ in successful):
        group = [(t, r) for t, r in successful if t.eid == eid]
        chosen.extend(group if eid in {"E0", "E8", "E9"} else [max(group, key=lambda p: p[1]["cv_ap"])])

    validation = []
    selected = None
    best_ap = -1.0
    for trial, record in chosen:
        members = [Trial(**item) for item in trial.params["members"]] if trial.family == "ensemble" else [trial]
        estimators = [(fit(t, xtrain, ytrain), input_columns(t)) for t in members]
        scores = np.mean([predict(model, xval, columns) for model, columns in estimators], axis=0)
        threshold = .5 if trial.family == "dummy" else threshold_for(yval, scores)
        metrics = measurements(yval, scores, threshold)
        result = {"eid": trial.eid, "name": trial.name, "cv_ap": record["cv_ap"],
                  "configuration": asdict(trial), **metrics}
        validation.append(result)
        if trial.eid != "E0" and metrics["AP"] > best_ap:
            best_ap = metrics["AP"]
            selected = result | {"estimators": estimators}
        print("Validation", trial.eid, trial.name, metrics["AP"], flush=True)

    write_json(output / "validation.json", validation)
    # One archive-consistency check uses legacy validation only; the legacy test is never scored.
    baseline = joblib.load(ROOT / "tiktok_viral_model.pkl")
    score = predict(baseline["model"], xval, baseline["features"])
    archived_ap = average_precision_score(yval, score)
    expected_ap = pd.read_csv(ROOT / "model_comparison.csv").set_index("Model").loc["LightGBM", "AP"]
    if not np.isclose(archived_ap, expected_ap, atol=1e-10, rtol=0):
        raise ValueError(f"Saved LightGBM validation AP differs from the archive: {archived_ap}")
    if selected is None:
        raise RuntimeError("No candidate completed validation")
    model_path = output / "candidate.joblib"
    joblib.dump(selected, model_path, compress=3)
    fit_info = {key: value for key, value in selected.items() if key != "estimators"}
    write_json(output / "locked_selection.json", {
        "candidate": fit_info,
        "candidate_sha256": sha256(model_path),
        "baseline_sha256": sha256(ROOT / "tiktok_viral_model.pkl"),
        "legacy_parquet_sha256": sha256(data),
        "legacy_validation_ap_verified": archived_ap,
        "seed": SEED, "folds": len(folds),
        "counts": {"train": len(train), "validation": len(val), "archived_test_unused": len(unused)},
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("research_data/legacy.parquet"))
    parser.add_argument("--output", type=Path, default=Path("research_run"))
    parser.add_argument("--resume-cv", action="store_true",
                        help="Reuse matching completed CV trials in this run directory with the same source data.")
    args = parser.parse_args()
    develop(args.data, args.output, args.resume_cv)


if __name__ == "__main__":
    main()
