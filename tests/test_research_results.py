"""Verify the published E10 metrics directly from the scored holdout."""
import hashlib
import json
from pathlib import Path

import pandas as pd
import pytest
from sklearn.metrics import (accuracy_score, average_precision_score, confusion_matrix,
                             f1_score, precision_score, recall_score, roc_auc_score)

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "research" / "results"


def test_published_e10_matches_scores_and_selection():
    report = json.loads((RESULTS / "e10.json").read_text())
    frozen = json.loads((RESULTS / "locked_selection.json").read_text())
    scores = pd.read_csv(RESULTS / "e10_scores.csv.gz", float_precision="round_trip")
    y = scores["is_viral"]
    assert report["shared_video_ids"] == 0
    assert (len(scores), int(y.sum())) == (report["n"], report["positives"])
    assert report["candidate"]["Threshold"] == frozen["candidate"]["Threshold"]
    for name in ("baseline", "candidate"):
        s = scores[f"{name}_score"]
        result = report[name]
        pred = s.ge(result["Threshold"])
        assert list(confusion_matrix(y, pred, labels=[0, 1]).ravel()) == [
            result[key] for key in ("TN", "FP", "FN", "TP")]
        assert result["AP"] == pytest.approx(average_precision_score(y, s))
        assert result["ap_sum"] == pytest.approx(result["AP"])
        assert result["ROC-AUC"] == pytest.approx(roc_auc_score(y, s))
        assert result["Precision"] == pytest.approx(precision_score(y, pred, zero_division=0))
        assert result["Recall"] == pytest.approx(recall_score(y, pred, zero_division=0))
        assert result["F1-score"] == pytest.approx(f1_score(y, pred, zero_division=0))
        assert result["Accuracy"] == pytest.approx(accuracy_score(y, pred))
    assert report["ap_difference"] == pytest.approx(report["candidate"]["AP"] - report["baseline"]["AP"])


def test_e11_trains_expanded_data_and_scores_all_frozen_models():
    data = json.loads((RESULTS / "e11_dataset.json").read_text())
    frozen = json.loads((RESULTS / "e11_selection.json").read_text())
    report = json.loads((RESULTS / "e11.json").read_text())
    scores = pd.read_csv(RESULTS / "e11_scores.csv.gz", float_precision="round_trip")
    assert data["raw"] == data["legacy_raw"] + data["expansion_raw"] == 160000
    assert data["eligible"] == data["train"] + data["validation"] + data["reserved"] == 139469
    assert data["train"] == 97627
    assert report["development_overlap"] == report["e10_overlap"] == 0
    assert report["selected"] == max(frozen["validation"], key=lambda row: row["AP"])["name"]
    assert len(frozen["validation"]) == 7
    assert len(report["outcomes"]) == 1 + len(frozen["validation"])
    assert len(scores) == report["n"]
    assert int(scores["is_viral"].sum()) == report["viral"]
    y = scores["is_viral"]
    for row in report["outcomes"]:
        probabilities = scores[row["scores"]]
        predictions = probabilities.ge(row["Threshold"])
        assert row["AP"] == pytest.approx(average_precision_score(y, probabilities))
        assert list(confusion_matrix(y, predictions, labels=[0, 1]).ravel()) == [
            row[key] for key in ("TN", "FP", "FN", "TP")]


def test_e12_thresholds_match_frozen_scores_and_public_model():
    report = json.loads((RESULTS / "e12.json").read_text())
    lock = json.loads((RESULTS / "e12_selection.json").read_text())
    scores = pd.read_csv(RESULTS / "e12_scores.csv.gz", float_precision="round_trip")
    selected = report["selected"]
    assert selected == max(lock["calibration"], key=lambda row: row["balanced"]["AP"])["key"]
    assert report["period"] == lock["evaluation_months"]
    with (RESULTS / "e12_model.joblib").open("rb") as model_file:
        expected_hash = next(row["artifact_sha256"] for row in lock["calibration"] if row["key"] == selected)
        assert hashlib.file_digest(model_file, "sha256").hexdigest() == expected_hash
    assert len(scores) == report["n"] and scores["is_viral"].sum() == report["positives"]
    assert report["source_overlap"] == 0
    for key, row in report["models"].items():
        frozen = next(item for item in lock["calibration"] if item["key"] == key)
        for mode in ("balanced", "strict"):
            result = row[mode]
            assert result["Threshold"] == frozen[mode]["Threshold"]
            assert result["AP"] == pytest.approx(average_precision_score(scores["is_viral"], scores[key]))
            predictions = scores[key].ge(result["Threshold"])
            assert list(confusion_matrix(scores["is_viral"], predictions, labels=[0, 1]).ravel()) == [
                result[field] for field in ("TN", "FP", "FN", "TP")]
    assert report["models"][selected]["strict"]["FP"] < report["models"][selected]["balanced"]["FP"]
    assert report["promoted"] is False


def test_e13_frozen_thresholds_match_new_independent_test():
    report = json.loads((RESULTS / "e13.json").read_text())
    lock_path = RESULTS / "e13_selection.json"
    lock = json.loads(lock_path.read_text())
    scores = pd.read_csv(RESULTS / "e13_scores.csv.gz", float_precision="round_trip")
    y = scores["is_viral"]
    assert report["selection_sha256"] == hashlib.sha256(lock_path.read_bytes()).hexdigest()
    assert (len(scores), int(y.sum())) == (report["n"], report["positives"])
    assert report["shared_video_ids"] == report["shared_e12_row_groups"] == 0
    assert lock["training"]["n"] == lock["training"]["original_n"] + lock["training"]["supplement_n"]
    assert lock["training"]["positives"] == lock["training"]["original_viral"] + lock["training"]["supplement_viral"]
    chosen = max(lock["candidates"], key=lambda row: (
        row["metrics"]["TP"], row["metrics"]["AP"], -row["metrics"]["FP"], row["key"]))
    assert chosen["key"] == report["selected"] == lock["selected"]
    assert lock["calibration"]["candidate"]["FP"] <= lock["calibration"]["fp_budget"]
    for row in report["outcomes"]:
        key = row["key"]
        if key == "candidate":
            frozen = lock["calibration"]["candidate"]
            predictions = scores["candidate_score"]
        else:
            frozen = lock["calibration"]["reference"][key]
            predictions = scores["xgb_score"]
        assert row["Threshold"] == frozen["Threshold"]
        assert row["AP"] == pytest.approx(average_precision_score(y, predictions))
        assert list(confusion_matrix(y, predictions.ge(row["Threshold"]), labels=[0, 1]).ravel()) == [
            row[field] for field in ("TN", "FP", "FN", "TP")]
    balanced, _, candidate = report["outcomes"]
    assert report["delta_tp"] == candidate["TP"] - balanced["TP"]
    assert report["delta_fp"] == candidate["FP"] - balanced["FP"]
    assert report["joint_target_met"] == (report["delta_tp"] > 0 and report["delta_fp"] < 0)
    model = RESULTS / "e13_model.joblib"
    assert model.exists() == report["joint_target_met"]
    if model.exists():
        assert hashlib.sha256(model.read_bytes()).hexdigest() == chosen["artifact_sha256"]


def test_e13_alert_budget_respects_ties_and_includes_no_alert_option():
    import numpy as np

    from research.alert_quality import threshold_under_budget

    y = np.array([0, 1, 1, 0, 1])
    scores = np.array([.9, .9, .8, .7, .3])
    assert threshold_under_budget(y, scores, 0) > scores.max()
    assert threshold_under_budget(y, scores, 1) == .8
    assert threshold_under_budget(y, scores, 2) == .3


def test_e14_rank_and_confusion_matrix_recomputed_from_published_scores():
    import numpy as np

    from research.review import review_queue

    record = json.loads((RESULTS / "e14.json").read_text())
    selection_path = RESULTS / "e14_selection.json"
    lock = json.loads(selection_path.read_text())
    scores = pd.read_csv(RESULTS / "e14_scores.csv.gz", float_precision="round_trip")
    assert record["selection_sha256"] == hashlib.sha256(selection_path.read_bytes()).hexdigest()
    assert record["shared_video_ids"] == record["shared_row_groups"] == 0
    assert (len(scores), int(scores["is_viral"].sum())) == (record["n"], record["positives"])
    a, _, b = record["outcomes"]
    ranks, flags = review_queue(scores["xgb_score"].to_numpy(), scores["candidate_score"].to_numpy(),
                                lock["reference_policies"]["balanced"], lock["fraction"])
    np.testing.assert_array_equal(ranks, scores["candidate_rank"])
    np.testing.assert_array_equal(flags, scores["candidate_flag"])
    assert record["quota"] == flags.sum() == int(lock["fraction"] * (a["TP"] + a["FP"]))
    for row in record["outcomes"]:
        if row["key"] == "candidate":
            probabilities, predicted = scores["candidate_score"], flags
        else:
            probabilities = scores["xgb_score"]
            predicted = probabilities.ge(row["Threshold"])
            assert row["Threshold"] == lock["reference_policies"][row["key"]]
        y = scores["is_viral"]
        assert row["AP"] == pytest.approx(average_precision_score(y, probabilities))
        assert list(confusion_matrix(y, predicted, labels=[0, 1]).ravel()) == [
            row[key] for key in ("TN", "FP", "FN", "TP")]
    assert record["joint_target_met"] == (b["TP"] > a["TP"] and b["FP"] < a["FP"])
    model = RESULTS / "e14_model.joblib"
    assert model.exists() == record["joint_target_met"]
    if model.exists():
        winner = next(row for row in lock["candidates"] if row["key"] == lock["selected"])
        assert hashlib.sha256(model.read_bytes()).hexdigest() == winner["artifact_sha256"]


def test_batch_features_preserve_single_form_contract_and_report_bad_rows():
    from research.features import inference_frame
    from research.review import BATCH_COLUMNS, batch_features

    rows = pd.DataFrame([[30, "Сәлем?! #тест 🎬", 18, 4, " kz ", " KK "]], columns=BATCH_COLUMNS)
    actual, errors = batch_features(rows)
    expected = inference_frame(30, "Сәлем?! #тест 🎬", 18, 4, "KZ", "kk", list(actual))
    pd.testing.assert_frame_equal(actual, expected)
    assert errors == []
    rows.loc[0, "post_hour"] = 24
    assert batch_features(rows) == (None, [1])


def test_review_quota_handles_tie_and_zero_reference_alerts():
    import numpy as np

    from research.review import review_queue

    ranked, chosen = review_queue(np.array([.8, .1, .9]), np.array([.3, .8, .8]), .7, .9)
    assert ranked.tolist() == [3, 1, 2]
    assert chosen.tolist() == [False, True, False]
    assert not review_queue(np.array([.1]), np.array([.9]), .7, .9)[1].any()
