"""Verify the published E10 metrics directly from the scored holdout."""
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
