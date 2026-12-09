"""Application entry points and the preserved LightGBM inference contract."""
from pathlib import Path
import warnings

import joblib
import pandas as pd
from streamlit.testing.v1 import AppTest

from dashboard.content import PAGES, TITLE
from research.features import feature_frame, legacy_row

ROOT = Path(__file__).resolve().parents[1]


def test_navigation_and_prediction():
    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=45).run()
    assert not app.exception
    home = next(element.proto.body for element in app.get("html") if TITLE in element.proto.body)
    assert "Даулетбек Энхара және Дәуренқызы Ақбота" in home
    app.button[0].click().run()
    assert app.sidebar.radio[0].value == "Болжам жасау"
    for name in PAGES:
        app.sidebar.radio[0].set_value(name).run()
        assert not app.exception, (name, app.exception)
    app.sidebar.radio[0].set_value("Эксперименттер").run()
    for eid in ("E2", "E9", "E10", "E11"):
        app.selectbox[0].set_value(eid).run()
        assert not app.exception, (eid, app.exception)
        assert len(app.dataframe) == (3 if eid == "E11" else 2)
    app.sidebar.radio[0].set_value("Fine-tuning").run()
    for label in ("CatBoost", "Logistic Regression"):
        app.selectbox[0].set_value(label).run()
        assert not app.exception, (label, app.exception)
    app.sidebar.radio[0].set_value("Болжам жасау").run()
    app.text_area[0].set_value("Сәлем?! 🎬 #тест @user")
    app.text_input[0].set_value(" kz ")
    app.text_input[1].set_value(" KK ")
    app.selectbox[0].select(6)
    app.slider[0].set_value(23)
    app.button[0].click().run()
    assert not app.exception
    assert app.warning
    bundle = joblib.load(ROOT / "tiktok_viral_model.pkl")
    row = legacy_row(30.0, "Сәлем?! 🎬 #тест @user", 23, 6, " kz ", " KK ")
    frame = pd.DataFrame([row], columns=bundle["features"])
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="X does not have valid feature names")
        expected = bundle["model"].predict_proba(frame)[0, 1]
    assert [(m.label, m.value) for m in app.metric] == [
        ("Модель бағасы", f"{expected:.4f}"), ("Жіктеу шегі", f"{bundle['threshold']:.4f}")]
    assert "Viral" in (app.success or app.info)[0].value


def test_derived_features_exclude_outcome_and_preserve_unicode():
    raw = pd.DataFrame({
        "caption": ["👨‍👩‍👧‍👦 Wow！？ #тест", None], "duration_ms": [2000, 18000],
        "posted_at": pd.to_datetime(["2025-05-05 23:00", "2025-05-04 00:00"], utc=True),
        "country": ["KZ", None], "language": ["kk", "en"], "views": [800000, 4],
        "stats_updated_at": ["2025-11-01", "2025-11-01"], "video_id": [1, 2],
    })
    frame = feature_frame(raw)
    assert {"views", "video_id", "stats_updated_at", "is_viral"}.isdisjoint(frame.columns)
    assert frame.loc[0, ["emoji_count", "question_count", "exclamation_count"]].tolist() == [1, 1, 1]
    assert frame.loc[1, ["has_caption", "hashtag_ratio", "hour_sin"]].tolist() == [0, 0, 0]
    assert frame.loc[1, "hour_cos"] == 1


def test_e12_forecast_is_optional_and_dataset_preview_filters():
    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=45).run()
    app.sidebar.radio[0].set_value("Болжам жасау").run()
    mode_picker = next(radio for radio in app.radio if radio.label == "Болжам моделі")
    assert mode_picker.value == "Бастапқы LightGBM"
    mode_picker.set_value("XGBoost · E12 зерттеу нұсқасы").run()
    assert not app.exception
    old_cutoff = next(m.value for m in app.metric if m.label == "Жіктеу шегі")
    app.button[0].click().run()
    assert not app.exception and any(m.label == "Модель бағасы" for m in app.metric)
    policy = next(radio for radio in app.radio if radio.label == "XGBoost шегі")
    policy.set_value("Теңгерімді шек").run()
    assert not app.exception
    assert not any(m.label == "Модель бағасы" for m in app.metric)
    assert next(m.value for m in app.metric if m.label == "Жіктеу шегі") != old_cutoff
    app.sidebar.radio[0].set_value("Датасет").run()
    assert not app.exception
    part = next(select for select in app.selectbox if select.label == "Іріктеме бөлігі")
    part.set_value("Қосымша").run()
    target = next(select for select in app.selectbox if select.label == "Класс")
    target.set_value("Viral").run()
    rows = next(view.value for view in app.dataframe if "Іріктеме" in view.value and "Қаралым" in view.value)
    assert len(rows) == 30 and set(rows["Viral"]) == {1}


def test_e13_results_and_optional_inference():
    import json

    report = json.loads((ROOT / "research/results/e13.json").read_text())
    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=45).run()
    app.sidebar.radio[0].set_value("Модель нәтижелері").run()
    assert not app.exception
    original, _, candidate = report["outcomes"]
    assert any(m.label == "Табылған Viral" and m.value == f"{original['TP']} → {candidate['TP']}" for m in app.metric)
    assert any(m.label == "Жалған дабыл" and m.value == f"{original['FP']} → {candidate['FP']}" for m in app.metric)
    app.sidebar.radio[0].set_value("Эксперименттер").run()
    app.selectbox[0].set_value("E13").run()
    assert not app.exception
    assert any({"TP", "FP", "Threshold"}.issubset(view.value.columns) for view in app.dataframe)
    app.sidebar.radio[0].set_value("Болжам жасау").run()
    picker = next(radio for radio in app.radio if radio.label == "Болжам моделі")
    e13_option = f"{candidate['name']} · E13"
    assert (e13_option in picker.options) == report["joint_target_met"]
    if report["joint_target_met"]:
        picker.set_value(e13_option).run()
        app.text_area[0].set_value("Сәлем, әлем! #TikTok 🎥")
        app.button[0].click().run()
        assert not app.exception
        assert any(m.label == "Модель бағасы" for m in app.metric)
        assert any(m.label == "Жіктеу шегі" and m.value == f"{candidate['Threshold']:.4f}" for m in app.metric)


def test_e14_results_show_batch_mode_only_when_both_counts_improve():
    import json

    report = json.loads((ROOT / "research/results/e14.json").read_text())
    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=45).run()
    app.sidebar.radio[0].set_value("Модель нәтижелері").run()
    assert not app.exception
    first, _, last = report["outcomes"]
    assert any(m.label == "Табылған Viral" and m.value == f"{first['TP']} → {last['TP']}" for m in app.metric)
    app.sidebar.radio[0].set_value("Болжам жасау").run()
    assert not app.exception
    label = "Бірнеше бейнені CSV арқылы бағалау · E14"
    assert any(x.label == label for x in app.expander) == report["joint_target_met"]
