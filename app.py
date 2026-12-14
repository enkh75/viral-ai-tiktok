"""VIRAL AI research dashboard and evaluated model comparison."""
from html import escape
import json
from pathlib import Path
import warnings

import altair as alt
import joblib
import pandas as pd
import streamlit as st

from dashboard import charts
from dashboard.content import (AUTHORS, EXPERIMENTS, FEATURES, GITHUB_URL, LEGACY_CM,
                               METHODS, METRICS, PAGES, SCHEMA, SOURCE_URL, TITLE)
from research.features import BASE_FEATURES, CATEGORICAL, inference_frame
from research.review import BATCH_COLUMNS, batch_features, review_queue, review_scores

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "research" / "results"
ARCHIVE_CHARTS = {
    "Бастапқы модельдерді салыстыру": "model_comparison.png",
    "Жіктеу шегін оңтайландыру": "threshold_optimization.png",
    "Бастапқы қателер матрицасы": "confusion_matrix.png",
    "Бастапқы белгілердің маңыздылығы": "feature_importance.png",
}
DAYS = ["Дүйсенбі", "Сейсенбі", "Сәрсенбі", "Бейсенбі", "Жұма", "Сенбі", "Жексенбі"]


@st.cache_resource
def load_model(key="baseline"):
    paths = {"baseline": ROOT / "tiktok_viral_model.pkl",
             "e12": RESULTS / "e12_model.joblib", "e13": RESULTS / "e13_model.joblib",
             "e14": RESULTS / "e14_model.joblib"}
    return joblib.load(paths[key])


@st.cache_data
def legacy_table(name):
    return pd.read_csv(ROOT / name)


def research_results(name):
    path = RESULTS / f"{name}.json"
    return json.loads(path.read_text()) if path.exists() else None


def hero(title, description, *, home=False):
    kicker = '<div class="va-kicker">VIRAL AI · Машиналық оқыту</div>' if home else ""
    authors = (f'<p class="va-authors"><strong>Орындағандар</strong> · '
               f'{escape(" және ".join(AUTHORS))}</p>') if home else ""
    st.html(f'<div class="va-hero">{kicker}<h1>{escape(title)}</h1>'
            f'<p>{escape(description)}</p>{authors}</div>')


def cards(values):
    for col, (label, value) in zip(st.columns(len(values)), values):
        col.metric(label, value)


def table(frame):
    st.dataframe(frame, hide_index=True, width="stretch")


def archive(label):
    with st.expander(label + " · мұрағат"):
        st.image(str(ROOT / ARCHIVE_CHARTS[label]), width="stretch")


def home():
    comparison = legacy_table("model_comparison.csv")
    hero(TITLE, "Жарияланым метадеректеріне сүйеніп, бейненің 100 000 қаралымға жету әлеуетін бағалау.",
         home=True)
  
    st.subheader("VIRAL AI — финалдық зерттеу")

    st.caption(
        "VIRAL-200K | E30–E35 | Тәуелсіз уақыттық тест"
    )

    col1, col2 = st.columns(2)

    with col1, st.container(border=True):
        st.subheader("PRE-PUBLISH AI")
        st.write("Видео жарияланғанға дейінгі болжам")
        st.caption("CatBoost · E29 · 36 белгі")
        st.metric("Precision", "67.96%")
        st.metric("Recall", "45.08%")
        st.metric("Average Precision", "0.5858")
        st.write("Тест: 32 399 видео")

    with col2, st.container(border=True):
        st.subheader("EARLY VIRAL AI")
        st.write("Видео жарияланғаннан кейінгі болжам")
        st.caption("LightGBM · D2 · 44 белгі")
        st.metric("Precision", "40.83%")
        st.metric("Recall", "86.25%")
        st.metric("Average Precision", "0.7066")
        st.write("Тест: 31 407 видео")

    st.success(
        "Автор тарихы мен алғашқы реакцияларды "
        "қолдану болжам сапасын жақсартты."
    )

    st.info(
        "Жаңа модельдердің зерттеу нәтижелері көрсетілген. "
        "Болжам формасында әзірше бұрынғы модель жұмыс істейді."
    )

    st.markdown(
        "[Толық Google Colab зерттеуі](https://colab.research.google.com/github/enkh75/viral-ai-tiktok/blob/main/VIRAL_AI_FINAL_RESEARCH.delivery.ipynb)"
    )

    st.divider()

    scale = research_results("e11_dataset")
    with st.container(key="home_metrics"):
        if scale:
            cards([("VIRAL-160K жарияланымы", f"{scale['raw']:,}"),
                   ("Тазаланған бейне", f"{scale['eligible']:,}"),
                   ("Оқытудағы бейне", f"{scale['train']:,}")])
        else:
            cards([("VIRAL-50K жарияланымы", "50 000"), ("Тазаланған бейне", "46 838"),
                   ("Бастапқы Test AP", f"{legacy_table('test_results.csv').iloc[0]['AP']:.4f}")])
    st.button("Болжам жасау", type="primary", on_click=lambda: st.session_state.update(page=PAGES[1]))
    left, right = st.columns(2)
    with left:
        with st.container(border=True):
            st.subheader("Өзектілігі")
            st.write("TikTok бейнесі жарияланғанға дейін оның таралуын бағалау қиын. "
                     "Авторлар мен контент топтарына бейне ұзақтығы, мәтіні және жариялау уақыты "
                     "қандай ақпарат беретінін түсіну пайдалы. Сирек кездесетін вирустық бейнелерді "
                     "табу үшін модельдің нақты шектеулерін өлшеу қажет.")
        with st.container(border=True):
            st.subheader("Біздің үлесіміз")
            st.write("Ашық дереккөзден VIRAL-50K іріктемесін қалыптастырдық, деректерді тазаладық, "
                     "белгілерді әзірледік және модельдерді оқытып, тексердік. Нәтижелерді "
                     "салыстырып, AI моделін Streamlit болжам формасына біріктірдік.")
            if scale:
                st.write("VIRAL-50K-ны 110 000 жарияланыммен толықтырып, "
                         "VIRAL-160K негізінде бірнеше модельді қайта оқытып, салыстырдық.")
    with right:
        with st.container(border=True):
            st.subheader("Мақсат пен міндеттер")
            st.write("Жариялау кезінде қолжетімді метадеректермен вирустық класты болжау әдісін бағалау.")
            st.markdown("1. Зерттеу іріктемесін жасау және деректерді талдау.\n"
                        "2. Төрт бастапқы әдісті оқыту және салыстыру.\n"
                        "3. Теңгерімдеу, мәтін мен гиперпараметрлерді зерттеу.\n"
                        "4. Кейінгі кезеңде екі модельді бірдей деректермен тексеру.\n"
                        "5. Түсінікті веб-болжам және қайта орындалатын журнал құру.")
    st.subheader("Бастапқы модельдердің валидациясы")
    charts.bars(comparison.rename(columns={"Model": "Модель"}), "Модель", "AP", height=170)
    st.caption("Деректер → тазалау → белгілер → оқыту → бағалау → болжам")


def prediction():
  
    st.header("VIRAL AI — жаңа болжам жүйесі")

    import hashlib
    import math

    mode_final = st.radio(
        "Болжам режимін таңдаңыз",
        ["PRE-PUBLISH AI", "EARLY VIRAL AI", "Бастапқы модель"],
        key="final_prediction_mode"
    )

    if mode_final != "Бастапқы модель":

        model_key_final = (
            "pre" if mode_final == "PRE-PUBLISH AI"
            else "early"
        )

        try:
            selection_final = json.loads(
                (ROOT / "selection.json").read_text()
            )

            model_path = ROOT / "models.joblib"

            actual_hash = hashlib.sha256(
                model_path.read_bytes()
            ).hexdigest()

            if actual_hash != selection_final["bundle_sha256"]:
                st.error("Модель файлының тұтастығы бұзылған.")
                return

            packages_final = joblib.load(model_path)
            pack = packages_final[model_key_final]

            config = selection_final["chosen"][model_key_final]
            columns_final = config["columns"]
            threshold_final = float(config["threshold"])

        except Exception as exc:
            st.error(f"Модельді жүктеу қатесі: {exc}")
            return

        st.subheader(config["family"])

        cards([
            ("Белгілер саны", str(len(columns_final))),
            ("Threshold", f"{threshold_final:.6f}")
        ])

        st.caption(
            "Болжам жасау үшін нақты статистиканы енгізіңіз. "
            "Белгісіз мәндерді ойдан жазбаңыз."
        )

        example = pd.DataFrame(
            columns=columns_final
        )

        st.download_button(
            "CSV үлгісін жүктеу",
            example.to_csv(index=False),
            file_name=f"{model_key_final}_template.csv",
            mime="text/csv"
        )

        uploaded_final = st.file_uploader(
            "Видео белгілері бар CSV файлын жүктеңіз",
            type=["csv"],
            key="final_model_csv"
        )

        with st.expander("Модельге қажетті белгілер"):
            table(pd.DataFrame({
                "Белгі": columns_final
            }))

        if uploaded_final is not None:

            if st.button(
                "AI болжамын есептеу",
                type="primary",
                key="run_final_model"
            ):

                try:
                    frame_final = pd.read_csv(uploaded_final)

                    missing = [
                        c for c in columns_final
                        if c not in frame_final.columns
                    ]

                    if missing:
                        st.error(
                            "Жетіспейтін бағандар: "
                            + ", ".join(missing)
                        )
                        return

                    if frame_final.empty:
                        st.error("CSV файлы бос.")
                        return

                    frame_final = frame_final[columns_final].copy()

                    for column in columns_final:
                        if column not in ["language", "ratio"]:
                            frame_final[column] = pd.to_numeric(
                                frame_final[column],
                                errors="raise"
                            )

                    if model_key_final == "early":
                        invalid = (
                            frame_final["d2_views"].isna()
                            | (frame_final["d2_views"] < 0)
                            | (frame_final["d2_views"] >= 100000)
                        )

                        if invalid.any():
                            st.error(
                                "EARLY режимі D2-де 100 000 "
                                "қаралымға жетпеген видеоларға арналған."
                            )
                            return

                    scores_final = pack["model"].predict_proba(
                        frame_final
                    )[:, 1]

                    result_final = pd.DataFrame({
                        "Модель бағасы": scores_final,
                        "Threshold": threshold_final,
                        "Viral": scores_final >= threshold_final
                    })

                    result_final["Болжам"] = result_final[
                        "Viral"
                    ].map({
                        True: "VIRAL",
                        False: "NOT VIRAL"
                    })

                    table(result_final.round(6))

                    score_final = float(scores_final[0])

                    st.metric(
                        "Бірінші видеоның модель бағасы",
                        f"{score_final:.4f}"
                    )

                    st.progress(
                        min(max(score_final, 0.0), 1.0)
                    )

                    if score_final >= threshold_final:
                        st.success("AI болжамы: VIRAL")
                    else:
                        st.info("AI болжамы: NOT VIRAL")

                    st.download_button(
                        "Болжам нәтижесін жүктеу",
                        result_final.to_csv(index=False),
                        file_name="viral_ai_prediction.csv",
                        mime="text/csv"
                    )

                except Exception as exc:
                    st.error(f"Болжам жасау қатесі: {exc}")

        st.caption(
            "Модель бағасы вирустық таралуға кепілдік бермейді. "
            "Нысана — D7 күні кемінде 100 000 қаралым."
        )

        return

    st.divider()
    st.header("Бастапқы болжам моделі")

    hero("Болжам жасау", "Модельдерді бірдей бейне параметрлерімен тексеруге болады.")
    e12 = research_results("e12")
    e13 = research_results("e13")
    choices = {"Бастапқы LightGBM": "baseline"}
    if e12 and (RESULTS / "e12_model.joblib").exists():
        choices["XGBoost · E12 зерттеу нұсқасы"] = "e12"
    if e13 and e13["joint_target_met"] and (RESULTS / "e13_model.joblib").exists():
        choices[f"{e13['outcomes'][-1]['name']} · E13"] = "e13"
    model_name = st.radio("Болжам моделі", tuple(choices), horizontal=True,
                          index=int("e12" in choices.values() and e12["promoted"]))
    model_key = choices[model_name]
    mode, cohort_metrics, report = model_key, None, None
    if model_key == "e12":
        names = {"Сақтық шегі": "strict", "Теңгерімді шек": "balanced"}
        mode = names[st.radio("XGBoost шегі", tuple(names), horizontal=True)]
        report = e12
        cohort_metrics = report["models"][report["selected"]][mode]
    elif model_key == "e13":
        report = e13
        cohort_metrics = report["outcomes"][-1]
    if cohort_metrics:
        st.caption("Зерттеу режимі · жоғары ұпай бөлек тексеруді қажет ететін сигнал.")
    try:
        bundle = load_model(model_key)
    except (OSError, ImportError, ValueError):
        st.error("Бұл модельді жүктеу мүмкін болмады. Бастапқы LightGBM нұсқасын таңдаңыз.")
        return
    threshold = float(bundle["threshold"] if mode == "baseline" else cohort_metrics["Threshold"])
    left, right = st.columns([1.25, 1])
    with left, st.form("prediction"):
        st.subheader("Бейне параметрлері")
        duration = st.number_input("Бейне ұзақтығы (секунд)", min_value=.001, value=30.0,
                                   step=1.0, format="%.3f")
        caption = st.text_area("Бейне сипаттамасы", placeholder="Мәтін және #хэштегтер", height=120)
        a, b = st.columns(2)
        country = a.text_input("Ел коды", value="AE", help="Мысалы, AE немесе KZ")
        language = b.text_input("Тіл коды", value="en", help="Мысалы, kk, ru, en, ar немесе un")
        day = a.selectbox("Апта күні", range(7), format_func=DAYS.__getitem__)
        hour = b.slider("Жариялау сағаты (UTC)", 0, 23, 18)
        submitted = st.form_submit_button("Болжамды есептеу", type="primary", width="stretch")
    if submitted:
        frame = inference_frame(duration, caption, hour, day, country, language, bundle["features"])
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="X does not have valid feature names, but LGBMClassifier was fitted with feature names")
            score = float(bundle["model"].predict_proba(frame)[0, 1])
        st.session_state["evaluated_forecast"] = (mode, score, frame.iloc[0].to_dict())

    with right, st.container(border=True):
        st.subheader("Болжам нәтижесі")
        forecast = st.session_state.get("evaluated_forecast")
        if forecast and forecast[0] == mode:
            _, score, row = forecast
            cards([("Модель бағасы", f"{score:.4f}"), ("Жіктеу шегі", f"{threshold:.4f}")])
            st.html(f'<div class="va-track" role="img" aria-label="Модель бағасы {score:.4f}, '
                    f'шек {threshold:.4f}"><span style="width:{100 * score:.4f}%"></span>'
                    f'<i style="left:{100 * threshold:.4f}%"></i></div>'
                    '<div class="va-scale"><span>0</span><span>1</span></div>')
            if mode == "baseline":
                if score >= threshold:
                    st.success("Болжанған класс · Viral (1)")
                else:
                    st.info("Болжанған класс · Not Viral (0)")
                if row["country"] != "AE":
                    st.warning("Бастапқы оқыту іріктемесінде БАӘ басым. Бұл елдің сапасы бөлек расталмаған.")
            elif score >= threshold:
                st.warning("Жоғары ұпай · зерттеу сигналы")
            else:
                st.info("Баға таңдалған сигнал шегінен төмен.")
            if model_key == "e12" and not report["subgroups"].get(row["country"], {}).get("n"):
                st.caption("Бұл ел үшін E12-де жеке сапа бағасы берілмеген.")
            with st.expander(f"Модельге берілген {len(row)} белгі"):
                table(pd.DataFrame(list(row.items()), columns=["Белгі", "Мән"]).astype({"Мән": str}))
        else:
            st.write("Параметрлерді енгізіп, болжамды есептеңіз.")
            st.metric("Жіктеу шегі", f"{threshold:.4f}")
        if cohort_metrics:
            st.caption(f"{model_key.upper()} · осы шекте {cohort_metrics['TP']} / {report['positives']} Viral табылды, "
                       f"{cohort_metrics['FP']} жалған дабыл · Precision {cohort_metrics['Precision']:.2%}.")
        else:
            st.caption("Бастапқы тестте LightGBM вирустық бейнелердің 6,03%-ын тапты.")
        st.caption("Модель ұпайы калибрленбеген. Нысана — кемінде 90 күн бақыланған бейненің тіркелген қаралымы.")


    e14 = research_results("e14")
    if e14 and e14["joint_target_met"] and (RESULTS / "e14_model.joblib").exists():
        batch_review()


def batch_review():
    with st.expander("Бірнеше бейнені CSV арқылы бағалау · E14"):
        lock = research_results("e14_selection")
        fraction, threshold = lock["fraction"], lock["reference_policies"]["balanced"]
        st.write(f"Бейнелерді бір топта бағалайды. XGBoost дабылдарының ең көбі {fraction:.0%}-ы "
                 "көлемінде ұпайы жоғары бейнелерді қосымша тексеруге ұсынады.")
        st.caption("post_hour · UTC бойынша 0–23. day_of_week · дүйсенбі 0, жексенбі 6. "
                   "Ел мен тілге KZ және kk сияқты код енгізіңіз.")
        st.download_button("Бос CSV үлгісі", ",".join(BATCH_COLUMNS) + "\n",
                           "viral_ai_batch_template.csv", "text/csv")
        source = st.file_uploader("Бейне параметрлерінің CSV файлы", type=["csv"])
        if not st.button("Топты бағалау", disabled=source is None):
            return
        try:
            rows = pd.read_csv(source, dtype=str, keep_default_na=False, encoding="utf-8-sig")
        except (pd.errors.EmptyDataError, pd.errors.ParserError, UnicodeError):
            st.error("UTF-8 форматындағы, үтірмен бөлінген CSV файлын жүктеңіз.")
            return
        missing = set(BATCH_COLUMNS).difference(rows.columns)
        if missing or rows.empty:
            st.error("CSV файлында барлық үлгі бағандары және кемінде бір бейне болуы керек.")
            return
        features, errors = batch_features(rows)
        if errors:
            st.error(f"Ұзақтықты, сағатты және апта күнін тексеріңіз. Қате жолдар · {', '.join(map(str, errors[:10]))}")
            return
        try:
            reference, candidate = load_model("e12"), load_model("e14")
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", message="X does not have valid feature names")
                scores = review_scores(candidate, features)
                ref_score = reference["model"].predict_proba(features[reference["features"]])[:, 1]
        except (OSError, ImportError, ValueError):
            st.error("Топтық болжам моделін жүктеу немесе іске қосу мүмкін болмады.")
            return
        ranks, flags = review_queue(ref_score, scores, threshold, fraction)
        result = pd.DataFrame({"CSV жолы": range(1, len(rows) + 1), "Реті": ranks,
                               "Модель бағасы": scores, "Тексеруге ұсынылды": flags}).sort_values("Реті")
        cards([("Бағаланған бейне", len(rows)), ("XGBoost дабылы", int((ref_score >= threshold).sum())),
               ("Тексеруге ұсынылды", int(flags.sum()))])
        table(result.head(100).round(5))
        st.download_button("Барлық нәтижені CSV жүктеу", result.to_csv(index=False).encode("utf-8-sig"),
                           "viral_ai_rankings.csv", "text/csv", on_click="ignore")


def dataset():
    st.header("VIRAL-200K — жаңа датасет")

    st.markdown(
        "[Hugging Face дереккөзі](https://huggingface.co/datasets/lingbow/tiktok-video-engagement-200k)"
    )

    cards([
        ("Видеолар", "209 543"),
        ("Авторлар", "1 872"),
        ("Күнделікті реакциялар", "6 068 955")
    ])

    st.subheader("Датасеттің құрылымы")

    table(pd.DataFrame([
        ("videos", "Видеоның метадеректері"),
        ("creator_daily", "Автордың күнделікті статистикасы"),
        ("engagement_daily", "Қаралымдар мен реакциялар")
    ], columns=["Кесте", "Сипаттамасы"]))

    st.subheader("Үш датасетті салыстыру")

    table(pd.DataFrame([
        ("VIRAL-50K", 50000, "Бастапқы метадеректер"),
        ("VIRAL-160K", 160000, "Кеңейтілген метадеректер"),
        ("VIRAL-200K", 209543, "Автор тарихы және реакциялар")
    ], columns=["Датасет", "Жазбалар саны", "Ерекшелігі"]))

    st.subheader("Target — мақсатты айнымалы")

    st.latex(
        r"y=\begin{cases}1,& Views_{D7}\geq100000\\0,& Views_{D7}<100000\end{cases}"
    )

    st.write(
        "Жетінші күнде кемінде 100 000 қаралым жинаған "
        "видео Viral класына жатады."
    )

    st.subheader("Feature Engineering")

    cards([
        ("Метадеректер", "9"),
        ("Жазылушылар", "3"),
        ("Автор тарихы", "24")
    ])

    st.write("PRE-PUBLISH: 36 белгі.")
    st.write("EARLY VIRAL: 44 белгі, оның ішінде D2 статистикасы.")

    st.info(
        "Жаңа датасет автордың тарихын зерттеуге және "
        "бақылау мерзімін жеті күнмен бекітуге мүмкіндік берді."
    )

    st.divider()
    st.header("Алдыңғы датасеттердің зерттеу мұрағаты")

    scale = research_results("e11_dataset")
    hero("VIRAL-160K" if scale else "VIRAL-50K",
         "2025 жылғы қаңтар–мамырдағы жарияланым метадеректерінің зерттеу іріктемесі.")
    st.markdown(f"[Hugging Face · datasocial/tiktok-5.6B-videos]({SOURCE_URL}) · CC BY-NC 4.0")
    if scale:
        st.subheader("VIRAL-160K · E11 оқыту іріктемесі")
        cards([("Жарияланым", f"{scale['raw']:,}"), ("Тазаланған бейне", f"{scale['eligible']:,}"),
               ("Viral", f"{scale['viral']:,}")])
        table(pd.DataFrame([
            ("VIRAL-50K", scale["legacy_raw"], scale["legacy_eligible"]),
            ("Қосымша іріктеме", scale["expansion_raw"], scale["expansion_eligible"]),
            ("Біріктірілген VIRAL-160K", scale["raw"], scale["eligible"]),
        ], columns=["Іріктеме", "Жарияланым", "Тазаланған бейне"]))
        st.caption(f"Viral үлесі · {scale['viral'] / scale['eligible']:.2%}. "
                   f"Train · {scale['train']:,} · Validation · {scale['validation']:,} · "
                   f"Бөлек сақталған Test · {scale['reserved']:,}")
    selection = research_results("e13_selection")
    if selection:
        training = selection["training"]
        st.subheader("E13 · Оқытуға қосылған бейнелер")
        st.write(f"2025 жылғы маусым–тамыздан {training['supplement_raw']:,} жарияланым іріктелді. "
                 f"Сүзгіден кейін {training['supplement_n']:,} нақты бейне қалды. "
                 f"Оның {training['supplement_viral']:,} данасы Viral. "
                 f"Бұрынғы Train бөлігімен бірге {training['n']:,} бейне оқытуға қолданылды.")
    preview_path = RESULTS / "viral160k_preview.csv"
    if preview_path.exists():
        st.subheader("VIRAL-160K · 120 нақты бейне")
        st.caption("Екі іріктемеден әр класқа тең мысал алынды. Класс үлесі толық дерек бойынша жоғарыда көрсетілген.")
        frame = legacy_table("research/results/viral160k_preview.csv")
        source, label = st.columns(2)
        origin = source.selectbox("Іріктеме бөлігі", ["Барлығы", "VIRAL-50K", "Қосымша"])
        target = label.selectbox("Класс", ["Барлығы", "Viral", "Not Viral"])
        if origin != "Барлығы":
            frame = frame.loc[frame["origin"].eq("legacy" if origin == "VIRAL-50K" else "expansion")]
        if target != "Барлығы":
            frame = frame.loc[frame["is_viral"].eq(int(target == "Viral"))]
        table(frame.rename(columns={"origin": "Іріктеме", "posted_at": "Жарияланған уақыт",
                                     "country": "Ел", "language": "Тіл", "duration_ms": "Ұзақтық · мс",
                                     "views": "Қаралым", "is_viral": "Viral"}).replace(
                                         {"Іріктеме": {"legacy": "VIRAL-50K", "expansion": "Қосымша"}}))
        st.download_button("120 мысалды CSV түрінде жүктеу", preview_path.read_bytes(),
                           file_name=preview_path.name, mime="text/csv")
    st.subheader("VIRAL-50K · бастапқы іріктеу және тазалау")
    cards([("Бастапқы жазба", "50 000"), ("Дерек бағаны", "31"), ("Үлгіге жарамды бейне", "46 838")])
    table(pd.DataFrame([
        ("Айына 10 000 жазба, ағындық араластыру", 50000),
        ("Фотоны алып тастау, қайталауды және мәндерді тексеру", 46961),
        ("Статистика кемінде 90 күннен кейін жаңарған", 46838),
    ], columns=["Кезең", "Саны"]))
    st.write("Viral (1) — статистика жаңарған сәтте кемінде 100 000 қаралым. "
             "Not Viral (0) — 100 000-нан аз қаралым. Бақылау ұзақтығы әр бейнеде әртүрлі.")
    charts.bars(pd.DataFrame({"Класс": ["Not Viral (0)", "Viral (1)"], "Саны": [46062, 776]}),
                "Класс", "Саны", height=110)
    st.caption("Оң класс үлесі · 1,657% (776 / 46 838)")
    st.subheader("VIRAL-50K-дан нақты мысалдар")
    path = RESULTS / "viral50k_examples.csv"
    if path.exists():
        table(pd.read_csv(path))
        st.download_button("Мысалдарды CSV түрінде жүктеу", path.read_bytes(),
                           file_name=path.name, mime="text/csv")
    else:
        st.info("Қайта алынған деректер мысалдарының файлы бұл іске қосылымда жоқ.")
    with st.expander("Дереккөздің 31 бағаны"):
        table(pd.DataFrame([(column, dtype) for dtype, columns in SCHEMA.items()
                            for column in columns.split()], columns=["Баған", "Түрі"]))
    with st.expander("Бастапқы 10 белгі және 9 жаңа белгі"):
        table(pd.DataFrame([(name, desc, "Санаттық" if name in CATEGORICAL else "Сандық",
                             "Бастапқы" if name in BASE_FEATURES else "E3")
                            for name, desc in FEATURES.items()],
                           columns=["Белгі", "Мағынасы", "Түрі", "Кезеңі"]))
    data = research_results("dataset")
    if data and "expansion" in data:
        expansion = data["expansion"]
        st.subheader("Кеңейту пилоты")
        st.write(f"Айлық файлдардың әр бөлігінен {expansion['source']['raw_rows']:,} жарияланым "
                 f"алынып, тазалаудан кейін {expansion['n']:,} бейне қалды. "
                 "Географияның өлшемдері «Деректерді талдау» бөлімінде берілген.")


def analysis_page():
  
    st.header("VIRAL-200K — деректерді талдау")

    st.subheader("EDA — Exploratory Data Analysis")

    st.write(
        "Деректерді зерттеушілік талдаудың мақсаты — "
        "деректердің құрылымын, класс теңгерімсіздігін "
        "және белгілердің модельге әсерін анықтау."
    )

    st.subheader("Validation деректеріндегі кластар")

    cards([
        ("Барлық видео", "27 909"),
        ("Viral", "906"),
        ("Not Viral", "27 003")
    ])

    distribution = pd.DataFrame({
        "Класс": ["Viral", "Not Viral"],
        "Саны": [906, 27003]
    })

    pie = alt.Chart(distribution).mark_arc(
        innerRadius=70
    ).encode(
        theta="Саны:Q",
        color="Класс:N",
        tooltip=["Класс", "Саны"]
    ).properties(height=300)

    st.altair_chart(pie, use_container_width=True)

    st.warning(
        "Viral үлесі небәрі 3.25%. "
        "Бұл Class Imbalance мәселесін көрсетеді."
    )

    st.subheader("Feature Engineering")

    features = pd.DataFrame([
        ("Метадеректер", 9),
        ("Жазылушылар", 3),
        ("Автор тарихы", 24),
        ("D2 реакциялары", 8)
    ], columns=["Белгілер тобы", "Саны"])

    st.bar_chart(features.set_index("Белгілер тобы"))
    table(features)

    st.subheader("Автор тарихының модельге әсері")

    history = pd.DataFrame({
        "Эксперимент": ["E27", "E28", "E29"],
        "AP": [0.092947, 0.403824, 0.554405]
    })

    st.line_chart(history.set_index("Эксперимент"))

    table(pd.DataFrame([
        ("E27", "Метадеректер", 9, 0.092947),
        ("E28", "Жазылушылар қосылды", 12, 0.403824),
        ("E29", "Автор тарихы қосылды", 36, 0.554405)
    ], columns=[
        "Эксперимент", "Белгілер", "Саны", "AP"
    ]))

    st.success(
        "Автор туралы тарихи ақпаратты қосу "
        "AP көрсеткішін 5.96 есе арттырды."
    )

    st.subheader("Data Leakage қорғанысы")

    st.markdown("""
- Болашақтағы ақпарат модельге берілмейді.
- Автордың бұрынғы статистикасы ғана қолданылады.
- PRE-PUBLISH режимінде D2 және D7 реакциялары қолданылмайды.
- EARLY режимінде D2-ге дейінгі ақпарат қолданылады.
- D7 қаралымы мақсатты айнымалы ретінде пайдаланылады.
- Деректер уақыт бойынша бөлінеді.
""")

    st.subheader("Контент пен эмоцияларды зерттеу")

    st.write(
        "Видео мазмұнының мәтіндік сипаттамасы "
        "ретроспективті зерттеуде AP көрсеткішін "
        "аздап жақсартты. Эмоциялар мен E5 "
        "мәтіндік векторлары тұрақты өсім бермеді."
    )

    st.info(
        "Контенттік белгілердің алынған уақыты "
        "толық расталмағандықтан, олар финалдық "
        "PRE-PUBLISH моделіне енгізілген жоқ."
    )

    st.divider()
    st.header("Алдыңғы EDA зерттеулерінің мұрағаты")

    hero("Деректерді талдау", "Класс теңгерімсіздігін, географиялық шоғырлануды және белгілердің үлесін қарау.")
    left, right = st.columns(2)
    with left:
        st.subheader("Бастапқы жарияланым түрлері")
        charts.bars(pd.DataFrame({"Түрі": ["Бейне", "Фото"], "Жарияланым": [46961, 3039]}),
                    "Түрі", "Жарияланым", height=140)
        st.caption("VIRAL-50K · 50 000 жарияланым")
    with right:
        st.subheader("Географиялық шоғырлану")
        st.metric("БАӘ · 90 күн сүзгісіне дейін", "96,98%")
        st.caption("45 541 / 46 961 бейне · дереккөздегі AE коды")
    data = research_results("dataset")
    if data:
        summary = data["legacy"]
        histogram = summary["view_histogram"]
        frame = pd.DataFrame({"Төменгі шек": histogram["edges"][:-1],
                              "Жоғарғы шек": histogram["edges"][1:], "Бейне": histogram["counts"]})
        st.subheader("Қаралымдар үлестірімі")
        st.altair_chart(alt.Chart(frame).mark_bar().encode(
            x=alt.X("Төменгі шек:Q", title="log₁₀(қаралым + 1)"),
            x2="Жоғарғы шек:Q", y="Бейне:Q", tooltip=list(frame.columns)
        ).properties(height=220), width="stretch")
        st.caption(f"Медиана · {summary['median_views']:,.0f} қаралым · 90 күн сүзгісінен кейін")
        if "expansion" in data:
            st.subheader("География · бастапқы және кеңейтілген іріктеме")
            items = [("VIRAL-50K", summary), ("Қосымша іріктеме", data["expansion"])]
            scale = research_results("e11_dataset")
            if scale:
                items.append(("VIRAL-160K", {"n": scale["eligible"], "country": scale["country"]}))
            table(pd.DataFrame([{
                "Іріктеме": name, "Бейне": item["n"],
                "Екі әріптік ел коды": item["country"]["two_letter_codes"],
                "Ең жиі код": item["country"]["leading_country"],
                "Ең жиі код үлесі": f"{item['country']['leading_share']:.1%}",
                "Коды белгісіз": item["country"]["unknown"],
            } for name, item in items]))
            top = list(dict.fromkeys(country for _, item in items
                       for country in list(item["country"]["counts"])[:6]))
            rows = [(country, name, count / item["n"]) for name, item in items
                    for country, count in item["country"]["counts"].items() if country in top]
            charts.bars(pd.DataFrame(rows, columns=["Ел", "Іріктеме", "Үлес"]),
                        "Ел", "Үлес", series="Іріктеме:N", height=235)
            st.caption("Дереккөздегі екі әріптік кодтар саналады. VIRAL-160K екі іріктемені біріктіреді.")
    st.subheader("Белгілердің маңыздылығы")
    importance = legacy_table("feature_importance.csv")
    shown = importance.assign(Белгі=importance["Feature"].map(FEATURES)).rename(columns={"Importance": "AP өзгерісі"})
    charts.bars(shown, "Белгі", "AP өзгерісі", height=310)
    st.caption("Permutation importance · бастапқы LightGBM, валидация. Белгіні араластырғандағы AP өзгерісі.")
    with st.expander("Маңыздылық мәндері"):
        table(importance.round(4))
    archive("Бастапқы белгілердің маңыздылығы")


def methodology():
  
    st.header("VIRAL AI — финалдық ML әдістемесі")

    st.subheader("Машиналық оқыту түрі")

    st.write(
        "Supervised Learning — мұғаліммен оқыту. "
        "Binary Classification — екі класқа жіктеу."
    )

    st.graphviz_chart("""
    digraph {
        rankdir=TB;
        node [shape=box, style=rounded];
        Dataset -> Cleaning;
        Cleaning -> Feature_Engineering;
        Feature_Engineering -> Preprocessing;
        Preprocessing -> Train;
        Train -> Calibration;
        Calibration -> Validation;
        Validation -> Model_Selection;
        Model_Selection -> Final_Test;
        Final_Test -> Prediction;
    }
    """)

    st.subheader("Екі болжам режимі")

    table(pd.DataFrame([
        ("PRE-PUBLISH", "CatBoost", 36,
         "Жариялауға дейін"),
        ("EARLY VIRAL", "LightGBM", 44,
         "Жарияланғаннан кейін D2")
    ], columns=[
        "Режим", "Модель", "Белгілер саны", "Болжам уақыты"
    ]))

    st.subheader("Деректерді уақыт бойынша бөлу")

    table(pd.DataFrame([
        ("Train", "25 тамызға дейін", "Модельді оқыту"),
        ("Calibration", "1–15 қыркүйек", "Шекті таңдау"),
        ("Validation", "23 қыркүйек – 12 қазан",
         "Модельді салыстыру"),
        ("Final Test", "20 қазаннан бастап",
         "Тәуелсіз бағалау")
    ], columns=["Кезең", "2024 жыл", "Мақсаты"]))

    st.info(
        "Хронологиялық бөлу және уақыттық аралықтар "
        "болашақ ақпараттың модельге өту қаупін азайтады."
    )

    st.subheader("Preprocessing")

    table(pd.DataFrame([
        ("SimpleImputer", "Бос мәндерді толтыру"),
        ("OneHotEncoder", "Категорияларды санға айналдыру"),
        ("StandardScaler", "Сандық белгілерді стандарттау"),
        ("ColumnTransformer", "Бағандарды бөлек өңдеу"),
        ("Pipeline", "Өңдеу мен модельді біріктіру")
    ], columns=["Әдіс", "Қызметі"]))

    st.latex(r"z=\frac{x-\mu}{\sigma}")

    st.subheader("Модельді оқыту және болжау")

    st.code("""
model = p4_pipeline(estimator, columns)

model.fit(fit[columns], fit.viral)

s_cal = model.predict_proba(
    cal[columns]
)[:, 1]

s_val = model.predict_proba(
    val[columns]
)[:, 1]
""", language="python")

    st.write(
        "fit() — модельді оқыту. "
        "predict_proba() — оң кластың бағасын есептеу."
    )

    st.subheader("Шешім қабылдау шектері")

    cards([
        ("CatBoost Threshold", "0.371171"),
        ("LightGBM Threshold", "0.047169")
    ])

    st.latex(
        r"\hat{y}=\begin{cases}1,&s\geq t\\0,&s<t\end{cases}"
    )

    st.write(
        "Модель бағасы бекітілген шектен жоғары "
        "немесе тең болса, Viral класы таңдалады."
    )

    st.subheader("Data Leakage қорғанысы")

    st.code("""
ASOF LEFT JOIN valid_followers f
ON v.author_id = f.author_id
AND v.day > f.day
""", language="sql")

    st.write(
        "Автордың видео жарияланғанға дейінгі "
        "статистикасы ғана таңдалады."
    )

    st.subheader("Зерттеудің ғылыми қағидалары")

    st.markdown("""
- Модельдер Validation нәтижелері бойынша таңдалады.
- Шешім шектері финалдық тестке дейін бекітіледі.
- Test деректері модельді қайта баптауға қолданылмайды.
- Белгілі және жаңа авторлар бөлек бағаланады.
- Контент пен эмоциялар ретроспективті зерттеледі.
- PRE-PUBLISH және EARLY нәтижелері бөлек түсіндіріледі.
""")

    st.divider()
    st.header("Бастапқы ML әдістемесінің мұрағаты")

    hero("ML әдістемесі", "Метадеректерден бинарлық классификацияға дейінгі зерттеу тәртібі.")
    for start in range(0, len(METHODS), 2):
        for col, (method, reason) in zip(st.columns(2), list(METHODS.items())[start:start + 2]):
            with col, st.container(border=True):
                st.subheader(method)
                st.write(reason)
    st.subheader("Оқыту және бағалау")
    cards([("Train · 70%", "32 786"), ("Validation · 15%", "7 026"), ("Бастапқы Test · 15%", "7 026")])
    st.markdown("""
- Кіріс белгілері жариялау кезіндегі метадеректерден құрылады. Қаралым, реакциялар, бейне идентификаторы және бақылау ұзақтығы X құрамынан алынып тасталды.
- Үш қатпарлы стратификацияланған кросс-валидация тек Train ішінде орындалады. Масштабтау, санаттарды кодтау, TF-IDF сөздігі және теңгерімдеу әр оқыту қатпарында құрылады.
- Параметрлер CV AP арқылы, финалдық кандидат Validation AP арқылы таңдалады. Классификация шегі Validation F1 арқылы бекітіледі.
- E10 — жариялау айы бойынша бөлінген ретроспективті тексеріс. Екі модель бірдей бейнелерді бағалайды. LightGBM бастапқы шегін, зерттеу кандидаты валидацияда бекітілген шегін пайдаланады.
- E11 — VIRAL-160K негізіндегі қайта оқыту. Бастапқы мен қосымша деректер 70/15/15 бойынша бөлек бөлінді. Нәтиже 2025 жылғы желтоқсан мен 2026 жылғы қаңтар–ақпандағы жаңа іріктемеде есептелді.
- E13 — төрт жаңа модель қосымша бейнелермен оқытылды. E11 кандидат таңдауға, E12 шекті есептеуге қолданылды. E13 тесті бөлек Parquet топтарынан жиналды.
- E14 — жоғары ұпайлы бейнелерді топпен тексеру. Топтық квота модельдер бекітілгеннен кейін жаңа деректе бағаланды. Квота тек модель ұпайларынан есептеледі.
""")


def experiments():
    st.header("VIRAL AI — соңғы эксперименттер")

    st.subheader("E15–E35 зерттеу кезеңдері")

    table(pd.DataFrame([
        ("E15–E20", "Белгілер, мәтін, Fine-tuning, Ensemble"),
        ("E21–E25", "Теңгерімдеу, Transformer, тәуелсіз тест"),
        ("E26", "VIRAL-200K датасетінің аудиті"),
        ("E27", "Бастапқы метадеректер"),
        ("E28", "Автордың жазылушылар саны"),
        ("E29", "Автордың тарихи көрсеткіштері"),
        ("E30–E33", "Контент, эмоциялар және модельді баптау"),
        ("E34", "Финалдық тәуелсіз тест"),
        ("E35", "EARLY VIRAL AI — D2 болжамы")
    ], columns=["Эксперимент", "Зерттеу бағыты"]))

    st.subheader("Жаңа белгілердің модельге әсері")

    progress = pd.DataFrame({
        "Эксперимент": ["E27", "E28", "E29"],
        "AP": [0.092947, 0.403824, 0.554405]
    })

    st.bar_chart(progress.set_index("Эксперимент"))

    table(progress)

    cards([
        ("E27 AP", "0.0929"),
        ("E28 AP", "0.4038"),
        ("E29 AP", "0.5544")
    ])

    st.success(
        "Бірдей Validation жиынында автор тарихын қосу "
        "арқылы AP көрсеткіші 5.96 есе артты."
    )

    st.subheader("Финалдық тәуелсіз тест")

    table(pd.DataFrame([
        ("PRE-PUBLISH", "CatBoost", 0.585837, 0.679551, 0.450786),
        ("EARLY VIRAL", "LightGBM", 0.706635, 0.408284, 0.862500)
    ], columns=["Режим", "Модель", "AP", "Precision", "Recall"]))

    st.warning(
        "Екі режим әртүрлі болжам есептерін шешеді. "
        "Олардың нәтижелерін тікелей салыстыруға болмайды."
    )

    st.markdown(
        "[E0–E35 толық зерттеу блокноты](https://colab.research.google.com/github/enkh75/viral-ai-tiktok/blob/main/VIRAL_AI_FINAL_RESEARCH.delivery.ipynb)"
    )

    st.divider()
    st.header("Бастапқы эксперименттердің мұрағаты")

    hero("Эксперименттер", "Бастапқы тәсілдер, теңгерімдеу, жаңа белгілер және уақыттық тексеріс.")
    results = research_results("validation") or []
    trials = research_results("cv_trials") or []
    holdout = research_results("e10")
    scale = research_results("e11")
    scale_selection = research_results("e11_selection")
    refined = research_results("e12")
    alert_quality = research_results("e13")
    budget = research_results("e14")
    if scale_selection:
        results.extend({"eid": "E11", **row} for row in scale_selection["validation"])
    trials.extend(research_results("e11_cv_trials") or [])
    summary = []
    for eid, (label, _) in EXPERIMENTS.items():
        rows = [row for row in results if row["eid"] == eid]
        failed = [row for row in trials if row["eid"] == eid and row["status"] == "failed"]
        ap = max((row["AP"] for row in rows), default=None)
        if eid == "E10" and holdout:
            state, ap = "Аяқталды · Test", holdout["candidate"]["AP"]
        elif eid == "E12" and refined:
            state, ap = "Аяқталды · Test", refined["models"][refined["selected"]]["strict"]["AP"]
        elif eid == "E13" and alert_quality:
            state, ap = "Аяқталды · Test", alert_quality["outcomes"][-1]["AP"]
        elif eid == "E14" and budget:
            state, ap = "Аяқталды · Test", budget["outcomes"][-1]["AP"]
        elif rows or eid == "E0":
            state = "Аяқталды · Validation / Test" if eid == "E11" and scale else "Аяқталды · Validation"
            if ap is None:
                ap = float(legacy_table("model_comparison.csv")["AP"].max())
        else:
            state = "Қате" if failed else "Нәтиже әлі тіркелмеген"
        summary.append((eid, label, state, ap))
    table(pd.DataFrame(summary, columns=["ID", "Тәжірибе", "Күйі", "Үздік AP"]).round(4))
    eid = st.selectbox("Тәжірибені ашу", list(EXPERIMENTS),
                       format_func=lambda value: f"{value} · {EXPERIMENTS[value][0]}")
    st.write(EXPERIMENTS[eid][1])
    selected = [row for row in results if row["eid"] == eid]
    if selected:
        frame = pd.DataFrame(selected).rename(columns={"name": "Нұсқа", "cv_ap": "CV AP"})
        charts.bars(frame, "Нұсқа", "AP", height=max(105, 42 * len(frame)))
        table(frame[["Нұсқа", "CV AP", *METRICS, "Threshold"]].round(4))
        with st.expander("Сыналған параметрлер мен қатпар нәтижелері"):
            st.json([row for row in trials if row["eid"] == eid], expanded=False)
    elif eid == "E10" and holdout:
        show_holdout_table(holdout)
    if eid == "E11" and scale:
        st.subheader("Жаңа уақыттық тест")
        show_score_table(scale["outcomes"])
    if eid == "E12" and refined:
        show_e12(refined)
    if eid == "E13" and alert_quality:
        show_e13(alert_quality)
    if eid == "E14" and budget:
        show_e14(budget)
    st.markdown(f"[Зерттеу коды мен журналы]({GITHUB_URL}/tree/codex/viral-ai-research-dashboard/research)")


def tuning():
    st.header("VIRAL-200K — модельді оңтайландыру")

    st.write(
        "Fine-tuning мақсаты — гиперпараметрлерді "
        "өзгерту арқылы модель сапасын жақсарту."
    )

    st.subheader("Финалдық модельдерді таңдау")

    table(pd.DataFrame([
        ("PRE-PUBLISH", "CatBoost E29", 36, 0.371171),
        ("EARLY VIRAL", "LightGBM", 44, 0.047169)
    ], columns=[
        "Режим", "Алгоритм", "Белгілер саны", "Threshold"
    ]))

    st.subheader("CatBoost — гиперпараметрлері")

    table(pd.DataFrame([
        ("iterations", 180, "Бустинг итерациялары"),
        ("depth", 5, "Ағаштың тереңдігі"),
        ("learning_rate", 0.06, "Оқыту жылдамдығы"),
        ("thread_count", 3, "Есептеу ағындары"),
        ("random_seed", 42, "Нәтиженің қайталануы")
    ], columns=["Параметр", "Мәні", "Мағынасы"]))

    st.code("""
CatBoostClassifier(
    iterations=180,
    depth=5,
    learning_rate=0.06,
    thread_count=3,
    random_seed=42
)
""", language="python")

    st.subheader("Модельді оқыту")

    st.code("""
model.fit(X_train, y_train)
scores = model.predict_proba(X_validation)[:, 1]
""", language="python")

    st.write(
        "fit() — модельді оқытады. "
        "predict_proba() — оң кластың бағасын есептейді."
    )

    st.subheader("Оңтайландыру қорытындысы")

    st.write(
        "E33 кезеңінде жаңа параметрлер зерттелді. "
        "Алайда PRE-PUBLISH үшін бастапқы CatBoost E29 "
        "Validation нәтижесі бойынша сақталды."
    )

    st.info(
        "Fine-tuning әрқашан модельді жақсартпайды. "
        "Сондықтан модель нақты эксперимент "
        "нәтижелері бойынша таңдалады."
    )

    st.subheader("EARLY VIRAL — тәуелсіз тест")

    table(pd.DataFrame([
        ("D2-only", 0.675308, 0.410148, 0.808333),
        ("LightGBM D2 + History", 0.706635, 0.408284, 0.862500)
    ], columns=["Модель", "AP", "Precision", "Recall"]))

    st.caption(
        "Автор тарихын қосқанда Recall артты. "
        "Бірақ AP айырмасының 95% сенімділік аралығы "
        "[-0.0206; 0.0814] нөлді қамтиды."
    )

    st.markdown(
        "[Толық эксперименттер және параметрлер](https://colab.research.google.com/github/enkh75/viral-ai-tiktok/blob/main/VIRAL_AI_FINAL_RESEARCH.delivery.ipynb)"
    )

    st.divider()
    st.header("Алдыңғы Fine-tuning эксперименттері")

    hero("Fine-tuning", "LightGBM, CatBoost және Logistic Regression гиперпараметрлерін CV AP арқылы таңдау.")
    results = research_results("validation") or []
    records = research_results("cv_trials") or []
    st.write("Үш оқыту қатпары · stratified · seed 42. Әр параметр комбинациясы үшін AP орташа мәні және "
             "қатпараралық стандартты ауытқуы сақталады.")
    algorithm = st.selectbox("Алгоритм", ["LightGBM", "CatBoost", "Logistic Regression"])
    eid = dict(zip(["LightGBM", "CatBoost", "Logistic Regression"], ["E5", "E6", "E7"]))[algorithm]
    trials = [row for row in records if row["eid"] == eid]
    if trials:
        frame = pd.DataFrame([{"Нұсқа": t["name"], "CV AP": t.get("cv_ap"), "CV σ": t.get("cv_sd"),
                               "Күйі": "Аяқталды" if t["status"] == "complete" else "Қате",
                               "Параметрлер": json.dumps(t["params"], ensure_ascii=False)}
                              for t in trials]).sort_values("CV AP", ascending=False)
        successful = frame.dropna(subset=["CV AP"])
        if not successful.empty:
            charts.bars(successful, "Нұсқа", "CV AP", height=max(155, 31 * len(frame)))
        table(frame.round(4))
        for record in (r for r in results if r["eid"] == eid):
            st.write(f"Таңдалған нұсқаның Validation AP мәні · **{record['AP']:.4f}**")
            st.json(record["configuration"]["params"], expanded=True)
    else:
        st.info("Тәжірибе нәтижелерінің файлы бұл іске қосылымда жоқ.")
    archive("Жіктеу шегін оңтайландыру")


def comparison():
    st.header("VIRAL-200K — модельдерді салыстыру")

    st.subheader("E29 — бірдей Validation деректері")

    comparison_final = pd.DataFrame({
        "Модель": [
            "Dummy",
            "Logistic Regression",
            "Random Forest",
            "CatBoost",
            "LightGBM",
            "XGBoost"
        ],
        "AP": [
            0.032463,
            0.520111,
            0.547124,
            0.554405,
            0.542192,
            0.540741
        ]
    })

    comparison_final = comparison_final.sort_values(
        "AP", ascending=False
    )

    st.bar_chart(
        comparison_final.set_index("Модель")
    )

    table(comparison_final.round(6))

    st.success(
        "CatBoost — E29 Validation AP бойынша "
        "ең жоғары нәтиже көрсеткен модель."
    )

    st.subheader("Алгоритмдерді таңдау себептері")

    table(pd.DataFrame([
        ("Dummy", "Бастапқы эталон"),
        ("Logistic Regression", "Сызықтық классификация"),
        ("Random Forest", "Шешім ағаштарының ансамблі"),
        ("CatBoost", "Градиенттік бустинг"),
        ("LightGBM", "Тиімді градиенттік бустинг"),
        ("XGBoost", "Регуляризацияланған бустинг")
    ], columns=["Алгоритм", "Қолдану мақсаты"]))

    st.subheader("PRE-PUBLISH — тәуелсіз тест")

    table(pd.DataFrame([
        ("E27 Random Forest", 0.148135, 0.246014, 0.089330),
        ("E29 CatBoost", 0.585837, 0.679551, 0.450786)
    ], columns=["Модель", "AP", "Precision", "Recall"]))

    st.subheader("EARLY VIRAL — тәуелсіз тест")

    table(pd.DataFrame([
        ("D2-only", 0.675308, 0.410148, 0.808333),
        ("LightGBM D2 + History", 0.706635, 0.408284, 0.862500)
    ], columns=["Модель", "AP", "Precision", "Recall"]))

    st.caption(
        "EARLY режимінде Recall жоғарылады, "
        "бірақ AP өсімінің статистикалық "
        "маңыздылығы расталмады."
    )

    st.subheader("Белгілі және жаңа авторлар")

    groups = pd.DataFrame({
        "Режим": ["PRE-PUBLISH", "EARLY VIRAL"],
        "Белгілі авторлар": [0.704482, 0.428922],
        "Жаңа авторлар": [0.477273, 0.323232]
    })

    st.bar_chart(groups.set_index("Режим"))

    st.caption("Графикте Precision көрсетілген.")

    st.warning(
        "Жаңа авторларда модель сапасы төмендейді. "
        "Бұл зерттеудің маңызды шектеуі."
    )

    st.divider()
    st.header("Алдыңғы модельдерді салыстыру")

    hero("Модельдерді салыстыру", "Бастапқы валидация рейтингі және E0–E9 тәжірибелерінің қорытындысы.")
    first = legacy_table("model_comparison.csv").rename(columns={"Model": "Модель"})
    cards([("E0 AP үздігі", "LightGBM"), ("E0 ROC-AUC үздігі", "CatBoost"), ("Іріктеу метрикасы", "AP")])
    a, b = st.columns(2)
    with a:
        st.subheader("Average Precision")
        charts.bars(first, "Модель", "AP", height=190)
    with b:
        st.subheader("Recall және ROC-AUC")
        long = first.melt(id_vars="Модель", value_vars=["Recall", "ROC-AUC"],
                          var_name="Метрика", value_name="Мән")
        charts.bars(long, "Модель", "Мән", series="Метрика:N", height=190)
    table(first.round(4))
    st.caption("Бастапқы Validation метрикалары модельдердің бастапқы жіктеу шектерімен есептелген.")
    archive("Бастапқы модельдерді салыстыру")
    archive("Жіктеу шегін оңтайландыру")
    validation = research_results("validation")
    if validation:
        st.subheader("E0–E9 · ортақ Validation")
        frame = pd.DataFrame(validation).rename(columns={"name": "Нұсқа", "eid": "ID", "cv_ap": "CV AP"})
        table(frame[["ID", "Нұсқа", "CV AP", *METRICS, "Threshold"]].sort_values("AP", ascending=False).round(4))


def show_holdout_table(report):
    show_score_table([report["baseline"], report["candidate"]])


def show_score_table(rows):
    frame = pd.DataFrame(rows).rename(columns={"name": "Модель"})
    table(frame[["Модель", *METRICS, "Threshold", "TN", "FP", "FN", "TP"]].round(4))


def show_e12(report):
    active = report["models"][report["selected"]]
    strict, balanced = active["strict"], active["balanced"]
    st.subheader("E12 · 2026 жылғы наурыз–мамыр")
    st.write(f"Бірдей {report['n']:,} бейне, {report['positives']} Viral. "
             f"Теңгерімді шектегі {balanced['FP']} жалған дабыл сақтық шегінде {strict['FP']}-ке түсті. "
             f"Табылған Viral саны {balanced['TP']} → {strict['TP']}, "
             f"Precision {balanced['Precision']:.2%} → {strict['Precision']:.2%}.")
    rows = [report["baseline"]]
    for key, model in report["models"].items():
        label = f"{model['name']} · сақтық шегі" if key == report["selected"] else model["name"]
        if key == report["selected"]:
            rows.append({"name": f"{model['name']} · теңгерімді шек", **model["balanced"]})
        rows.append({"name": label, **model["strict"]})
    show_score_table(rows)
    counts = pd.DataFrame([
        (label, kind, metrics[value])
        for label, metrics in (("Теңгерімді", balanced), ("Сақтық", strict))
        for kind, value in (("Жалған дабыл", "FP"), ("Табылған Viral", "TP"))
    ], columns=["Шек", "Нәтиже", "Саны"])
    charts.bars(counts, "Шек", "Саны", series="Нәтиже:N", height=130)
    if not report["promoted"]:
        st.caption("XGBoost сақтық режимі әдепкі модельге қойылған Precision және TP талаптарына жетпеді. "
                   "Оны болжам бетінде зерттеу нұсқасы ретінде іске қосуға болады.")
    with st.expander("Ел топтары және 90–180 күндік бақылау"):
        groups = pd.DataFrame([
            {"Топ": group, "Бейне": info["n"], "Viral": info["positives"], "AP": info["AP"],
             "TP": info["true_positives"], "FP": info["false_positives"]}
            for group, info in report["subgroups"].items()
        ])
        table(groups.round(4))
        horizon = report["near_horizon"]
        st.caption(f"90–180 күндік топ: {horizon['n']:,} бейне, {horizon['positives']} Viral. "
                   f"Сақтық шегі: TP {horizon['true_positives']}, FP {horizon['false_positives']}. "
                   "Бұл аралықта соңғы тіркелген қаралым қолданылады.")


def show_alert_charts(outcomes, name):
    labels = ["XGBoost теңгерімді", "XGBoost сақтық", name]
    for col, title, key in zip(st.columns(2), ("Табылған Viral", "Жалған дабыл"), ("TP", "FP")):
        with col:
            st.subheader(title)
            counts = pd.DataFrame({"Нұсқа": labels, "Саны": [row[key] for row in outcomes]})
            charts.bars(counts, "Нұсқа", "Саны", height=130)


def show_e13(report):
    lock = research_results("e13_selection")
    balanced, _, candidate = report["outcomes"]
    st.subheader("E13 · Вирустық бейнелерді табу және жалған дабылды азайту")
    st.write(f"Бірдей {report['n']:,} бейне тексерілді. Оның {report['positives']} бейнесі "
             "100 000 қаралымға жеткен. Тест E12-мен бір кезеңдегі бөлек Parquet топтарынан алынды.")
    cards([("Табылған Viral", f"{balanced['TP']} → {candidate['TP']}"),
           ("Жалған дабыл", f"{balanced['FP']} → {candidate['FP']}"),
           ("Дабыл дәлдігі", f"{balanced['Precision']:.2%} → {candidate['Precision']:.2%}")])
    if report["joint_target_met"]:
        st.success("E13 кандидаты XGBoost теңгерімді шегінен көбірек Viral тауып, жалған дабылды азайтты.")
    else:
        st.warning("E13 кандидаты XGBoost теңгерімді шегімен салыстырғанда екі шартқа бірдей жетпеді.")
    show_alert_charts(report["outcomes"], "E13 кандидаты")
    show_score_table(report["outcomes"])
    with st.expander("Модель таңдау, оқыту дерегі және тест"):
        training = lock["training"]
        st.write(f"Қосымша {training['supplement_n']:,} бейненің {training['supplement_viral']:,} данасы Viral. "
                 f"Жаңа модельдер жиыны {training['n']:,} бейнемен оқытылды. "
                 f"E11-де модельдер ең көбі {lock['selection']['fp_budget']} жалған дабылмен салыстырылды. "
                 f"E12-де таңдалған модель шегін қою үшін {lock['calibration']['fp_budget']} дабылдық шектеу қолданылды.")
        rows = [{"Нұсқа": row["configuration"]["name"], "AP": row["metrics"]["AP"],
                 "Табылған Viral": row["metrics"]["TP"], "Жалған дабыл": row["metrics"]["FP"]}
                for row in lock["candidates"]]
        table(pd.DataFrame(rows).round(4))
        low, high = report["ap_difference_interval"]["percentiles"]
        geo = report["geography"]
        st.caption(f"Ортақ бейне ID және E12-мен ортақ Parquet тобы · 0. "
                   f"Ең үлкен тест тобы · {geo['leading_country']} ({geo['leading_share']:.1%}). "
                   f"AP айырмасының 95% bootstrap аралығы [{low:+.4f}, {high:+.4f}].")
        precision_recall = pd.DataFrame([
            (recall, precision, name)
            for key, name in (("baseline", "XGBoost"), ("candidate", "E13 кандидаты"))
            for recall, precision in report["curves"][key]["pr"]
        ], columns=["Recall", "Precision", "Модель"])
        charts.lines(precision_recall, "Recall", "Precision", series="Модель:N", height=190, st_key="e13-pr")
        st.markdown(f"[E13 зерттеу журналы]({GITHUB_URL}/blob/main/research/E13.md)")


def show_e14(report):
    balanced, _, candidate = report["outcomes"]
    lock = research_results("e14_selection")
    st.subheader("E14 · Топтық тексерудегі дабыл саны")
    st.write(f"Жеке тестте {report['n']:,} бейне, оның ішінде {report['positives']} Viral бағаланды. "
             f"Кандидат XGBoost теңгерімді режимі берген дабыл санының {lock['fraction']:.0%}-ына дейін "
             "жоғары ұпайлы бейнелерді таңдады.")
    cards([("Табылған Viral", f"{balanced['TP']} → {candidate['TP']}"),
           ("Жалған дабыл", f"{balanced['FP']} → {candidate['FP']}"),
           ("Дабыл дәлдігі", f"{balanced['Precision']:.2%} → {candidate['Precision']:.2%}")])
    if report["joint_target_met"]:
        st.success("E14 топтық режимі XGBoost теңгерімді шегінен көбірек Viral тауып, жалған дабылды азайтты.")
    else:
        st.warning("E14 топтық режимі XGBoost теңгерімді шегімен салыстырғанда екі шартқа бірдей жетпеді.")
    show_alert_charts(report["outcomes"], "E14 кандидаты")
    show_score_table(report["outcomes"])
    st.caption("E14 үшін бір сандық шектің орнына бүкіл топқа дабыл саны қойылады.")
    with st.expander("E14 іріктеу нәтижелері мен дерек құрамы"):
        rows = [{"Нұсқа": row["name"], "Іріктеме": item["set"], "TP": item["TP"], "FP": item["FP"],
                 "AP": item["AP"]} for row in lock["candidates"] for item in row["comparisons"]]
        table(pd.DataFrame(rows).round(4))
        geo = report["geography"]
        low, high = report["ap_difference_interval"]["percentiles"]
        st.write(f"Бұрынғы жиындармен ортақ бейне ID және Parquet тобы · 0. "
                 f"Ең үлкен ел тобы · {geo['leading_country']} ({geo['leading_share']:.1%}). "
                 f"AP айырмасының 95% bootstrap аралығы [{low:+.4f}, {high:+.4f}].")
        st.markdown(f"[E14 зерттеу журналы]({GITHUB_URL}/blob/main/research/E14.md)")


def results_page():
    st.header("Финалдық тәуелсіз тест нәтижелері")

    mode = st.radio(
        "Болжам режимі",
        ["PRE-PUBLISH AI", "EARLY VIRAL AI"],
        horizontal=True,
        key="final_result_mode"
    )

    if mode == "PRE-PUBLISH AI":
        model = "CatBoost E29"
        tp, fp, fn, tn = 545, 257, 664, 30933
        ap, auc = 0.585837, 0.940743
        threshold = 0.3711708267371594
        st.write("Видео жарияланғанға дейінгі болжам.")
    else:
        model = "LightGBM D2 + History"
        tp, fp, fn, tn = 207, 300, 33, 30867
        ap, auc = 0.706635, 0.984272
        threshold = 0.047168959329160584
        st.write(
            "Екінші күні 100 000 қаралымға әлі жетпеген "
            "видеолардың D7 нәтижесін болжау."
        )

    n = tp + fp + fn + tn
    precision = tp / (tp + fp)
    recall = tp / (tp + fn)
    accuracy = (tp + tn) / n
    f1 = 2 * tp / (2 * tp + fp + fn)

    st.subheader(model)

    cards([
        ("Precision", f"{precision:.2%}"),
        ("Recall", f"{recall:.2%}"),
        ("F1-score", f"{f1:.2%}")
    ])

    cards([
        ("Average Precision", f"{ap:.4f}"),
        ("ROC-AUC", f"{auc:.2%}"),
        ("Accuracy", f"{accuracy:.2%}")
    ])

    cards([
        ("Test бейнелері", f"{n:,}"),
        ("Нақты Viral", f"{tp + fn:,}"),
        ("Threshold", f"{threshold:.6f}")
    ])

    st.subheader("Confusion Matrix")

    matrix = pd.DataFrame(
        [[tn, fp], [fn, tp]],
        index=["Нақты Not Viral", "Нақты Viral"],
        columns=["Болжам Not Viral", "Болжам Viral"]
    )

    st.dataframe(
        matrix.style.background_gradient(cmap="Blues"),
        width="stretch"
    )

    st.bar_chart(pd.DataFrame({
        "Нәтиже": ["TP", "FP", "FN"],
        "Саны": [tp, fp, fn]
    }).set_index("Нәтиже"))

    st.subheader("Метрикалардың нақты есептелуі")

    st.latex(r"Precision=\frac{TP}{TP+FP}")
    st.write(f"{tp} / ({tp} + {fp}) = {precision:.2%}")

    st.latex(r"Recall=\frac{TP}{TP+FN}")
    st.write(f"{tp} / ({tp} + {fn}) = {recall:.2%}")

    st.latex(r"F1=\frac{2TP}{2TP+FP+FN}")
    st.write(f"F1 = {f1:.2%}")

    st.latex(r"Accuracy=\frac{TP+TN}{TP+TN+FP+FN}")
    st.write(f"Accuracy = {accuracy:.2%}")

    st.subheader("Зерттеудің шектеулері")

    st.warning(
        "Жаңа авторларда модель сапасы төмендейді. "
        "PRE-PUBLISH Precision: 47.73%. "
        "EARLY VIRAL Precision: 32.32%."
    )

    st.caption(
        "Модельдер мен шешім шектері финалдық тестке "
        "дейін бекітілген. Тесттен кейін өзгертілмеген."
    )

    st.divider()
    st.header("Алдыңғы тест нәтижелерінің мұрағаты")

    hero("Модель нәтижелері", "Бастапқы LightGBM тесті және кейінгі айлардағы тәуелсіз салыстыру.")
    budget = research_results("e14")
    if budget:
        show_e14(budget)
        st.divider()
    alert_quality = research_results("e13")
    if alert_quality:
        show_e13(alert_quality)
        st.divider()
    refined = research_results("e12")
    if refined:
        show_e12(refined)
        st.divider()
    scale = research_results("e11")
    if scale:
        st.subheader("E11 · VIRAL-160K · 2025 желтоқсан – 2026 ақпан")
        cards([("Тест бейнелері", f"{scale['n']:,}"), ("Viral", f"{scale['viral']:,}"),
               ("VIRAL-160K-пен ортақ ID", str(scale["development_overlap"]))])
        show_score_table(scale["outcomes"])
        test_leader = max(scale["outcomes"], key=lambda row: row["AP"])
        st.caption(f"Validation AP бойынша таңдалған нұсқа · {scale['selected']}. "
                   f"Тесттегі ең жоғары AP · {test_leader['name']} ({test_leader['AP']:.4f}).")
        plot = pd.DataFrame(scale["outcomes"]).rename(columns={"name": "Модель"})
        charts.bars(plot, "Модель", "AP", height=max(145, len(plot) * 32))
        st.divider()
    report = research_results("e10")
    if report:
        st.subheader("E10 · 2025 жылғы қыркүйек–қараша")
        cards([("Тест бейнелері", f"{report['n']:,}"), ("Viral үлесі", f"{report['positive_fraction']:.2%}"),
               ("AP айырмасы (кандидат − бастапқы)", f"{report['ap_difference']:+.4f}")])
        show_holdout_table(report)
        a, b = st.columns(2)
        with a:
            st.subheader("Precision–Recall")
            charts.curve_view(report, "pr")
        with b:
            st.subheader("ROC")
            charts.curve_view(report, "roc")
        for col, key in zip(st.columns(2), ["baseline", "candidate"]):
            with col:
                st.subheader(report[key]["name"])
                charts.confusion(report[key], key)
        lower, upper = report["ap_difference_interval"]["percentiles"]
        st.caption(f"AP айырмасының 95% жұптық bootstrap аралығы [{lower:+.4f}; {upper:+.4f}]. "
                   "Қайта іріктеу айлар бойынша, Parquet топтары деңгейінде орындалды.")
        st.divider()
    st.subheader("Бастапқы Test · 7 026 бейне")
    original = legacy_table("test_results.csv").iloc[0]
    for step in (0, 3):
        cards([(name, f"{original[name]:.4f}") for name in METRICS[step:step + 3]])
    a, b = st.columns([1.3, 1])
    with a:
        charts.confusion(LEGACY_CM, "legacy")
    with b:
        st.metric("Дұрыс анықталған Viral", "7 / 116")
        st.metric("Өткізілген Viral", "109")
        st.caption("Жіктеу шегі · 0,7303")
    archive("Бастапқы қателер матрицасы")


def metrics_page():
  
    st.header("VIRAL AI — финалдық метрикалар")

    mode = st.radio(
        "Модельді таңдаңыз",
        ["PRE-PUBLISH CatBoost", "EARLY LightGBM"],
        horizontal=True,
        key="final_metrics_mode"
    )

    if mode == "PRE-PUBLISH CatBoost":
        tp, fp, fn, tn = 545, 257, 664, 30933
        ap, auc = 0.585837, 0.940743
    else:
        tp, fp, fn, tn = 207, 300, 33, 30867
        ap, auc = 0.706635, 0.984272

    n = tp + fp + fn + tn

    precision = tp / (tp + fp)
    recall = tp / (tp + fn)
    accuracy = (tp + tn) / n
    f1 = 2 * tp / (2 * tp + fp + fn)
    fpr = fp / (fp + tn)

    st.subheader("Confusion Matrix")

    cards([
        ("TP — дұрыс Viral", str(tp)),
        ("FP — жалған Viral", str(fp))
    ])

    cards([
        ("FN — табылмаған Viral", str(fn)),
        ("TN — дұрыс Not Viral", str(tn))
    ])

    left, right = st.columns(2)

    with left:
        with st.container(border=True):
            st.subheader("Precision")
            st.latex(r"\frac{TP}{TP+FP}")
            st.write(
                "Viral деп болжанған видеолардың "
                "қаншасы шынымен Viral?"
            )
            st.write(f"{tp} / ({tp} + {fp})")
            st.metric("Нәтиже", f"{precision:.2%}")

        with st.container(border=True):
            st.subheader("F1-score")
            st.latex(r"\frac{2TP}{2TP+FP+FN}")
            st.write("Precision және Recall балансы.")
            st.write(
                f"{2*tp} / ({2*tp} + {fp} + {fn})"
            )
            st.metric("Нәтиже", f"{f1:.2%}")

        with st.container(border=True):
            st.subheader("Average Precision")
            st.latex(r"\sum_n (R_n-R_{n-1})P_n")
            st.write(
                "Әртүрлі шектердегі Precision және "
                "Recall нәтижелерін жинақтайды."
            )
            st.metric("Нәтиже", f"{ap:.6f}")

    with right:
        with st.container(border=True):
            st.subheader("Recall")
            st.latex(r"\frac{TP}{TP+FN}")
            st.write(
                "Барлық нақты Viral видеолардың "
                "қаншасын модель анықтады?"
            )
            st.write(f"{tp} / ({tp} + {fn})")
            st.metric("Нәтиже", f"{recall:.2%}")

        with st.container(border=True):
            st.subheader("Accuracy")
            st.latex(r"\frac{TP+TN}{TP+TN+FP+FN}")
            st.write("Барлық дұрыс болжамдардың үлесі.")
            st.write(f"({tp} + {tn}) / {n}")
            st.metric("Нәтиже", f"{accuracy:.2%}")

        with st.container(border=True):
            st.subheader("ROC-AUC")
            st.latex(
                r"\int_0^1 TPR(FPR)\,dFPR"
            )
            st.write(
                "Модельдің екі класты ажырату қабілеті."
            )
            st.metric("Нәтиже", f"{auc:.6f}")

    st.subheader("False Positive Rate")

    st.latex(r"FPR=\frac{FP}{FP+TN}")

    st.write(f"{fp} / ({fp} + {tn})")

    st.metric("FPR", f"{fpr:.2%}")

    st.subheader("Неліктен AP негізгі метрика?")

    baseline_accuracy = (tn + fp) / n

    cards([
        ("Модель Accuracy", f"{accuracy:.2%}"),
        ("Барлығын Not Viral деу", f"{baseline_accuracy:.2%}")
    ])

    st.warning(
        "Кластар теңгерімсіз болғандықтан, жоғары "
        "Accuracy модельдің жақсы жұмыс істейтінін "
        "міндетті түрде білдірмейді."
    )

    st.info(
        "Average Precision сирек кездесетін Viral "
        "класының ранжирлеу сапасын бағалау үшін "
        "негізгі метрика ретінде таңдалды."
    )

    st.caption(
        "Precision, Recall, F1, Accuracy және FPR "
        "қателер матрицасынан есептеледі. AP және "
        "ROC-AUC сақталған тәуелсіз тест нәтижелерінен "
        "алынды."
    )

    st.divider()
    st.header("Бастапқы метрикалардың мұрағаты")

    hero("Метрикалар", "Формулалар, мағынасы және қателер матрицасынан есептелген нақты мәндер.")
    measures = [
        ("Accuracy", r"\frac{TP+TN}{TP+TN+FP+FN}", "Барлық дұрыс болжамдардың үлесі.",
         "6 837 / 7 026 = 0,9731"),
        ("Precision", r"\frac{TP}{TP+FP}", "Viral деп болжанғандардың ішіндегі нақты Viral үлесі.",
         "7 / 87 = 0,0805"),
        ("Recall", r"\frac{TP}{TP+FN}", "Нақты Viral бейнелерінің ішіндегі модель тапқан үлес.",
         "7 / 116 = 0,0603"),
        ("F1-score", r"\frac{2TP}{2TP+FP+FN}", "Precision мен Recall гармониялық ортасы.",
         "14 / 203 = 0,0690"),
        ("ROC-AUC", r"\int_0^1 \mathrm{TPR}(\mathrm{FPR})\,d\mathrm{FPR}",
         "Оң мысалдың бағасы теріс мысалдан жоғары тұруын өлшейді.", "Бастапқы Test · 0,6119"),
        ("Average Precision", r"\sum_n (R_n-R_{n-1})P_n",
         "Recall қадамдарымен өлшенген Precision. Сирек класқа арналған негізгі рангілеу метрикасы.",
         "Бастапқы Test · 0,0359"),
    ]
    for start in range(0, len(measures), 2):
        for col, (name, formula, desc, calculation) in zip(st.columns(2), measures[start:start + 2]):
            with col, st.container(border=True):
                st.subheader(name)
                st.latex(formula)
                st.write(desc)
                st.markdown(f"**{calculation}**")
    st.caption("Бастапқы Test: TN = 6830, FP = 80, FN = 109, TP = 7. Бастапқы AP және ROC-AUC "
               "сақталған тест нәтижесінен алынды. Екеуін есептеуге барлық модель бағалары қажет.")
    report = research_results("e10")
    if report:
        st.subheader("E10 · модель бағаларынан нақты есеп")
        for key in ["baseline", "candidate"]:
            item = report[key]
            pairs = (item["TP"] + item["FN"]) * (item["TN"] + item["FP"])
            st.write(f"**{item['name']}** · Σ ΔRecall × Precision = {item['ap_sum']:.6f}. "
                     f"ROC-AUC = {item['auc_pair_credit']:,.1f} / {pairs:,} = {item['ROC-AUC']:.6f}. "
                     "Тең бағалы жұп жартылай есептеледі.")


def conclusion():
  
    st.header("VIRAL AI — зерттеу қорытындысы")

    st.subheader("Зерттеу мақсаты")

    st.write(
        "TikTok бейнелерінің вирустық таралуын "
        "машиналық оқыту әдістері арқылы болжау."
    )

    st.subheader("Біздің орындаған жұмысымыз")

    st.markdown("""
1. VIRAL-50K және VIRAL-160K датасеттерін қалыптастырдық.
2. VIRAL-200K жаңа дереккөзін зерттедік.
3. Деректерді тазалап, Feature Engineering жүргіздік.
4. Машиналық оқыту алгоритмдерін салыстырдық.
5. E0–E35 эксперименттерін жүргіздік.
6. Fine-tuning және мәтіндік талдау әдістерін зерттедік.
7. Data Leakage қаупін азайтатын әдістеме құрдық.
8. Екі болжам режимін әзірлеп, тәуелсіз тестте бағаладық.
9. Streamlit веб-қосымшасын құрдық.
""")

    st.subheader("Негізгі ғылыми нәтиже")

    cards([
        ("E27 AP", "0.0929"),
        ("E29 AP", "0.5544"),
        ("Жақсару", "5.96 есе")
    ])

    st.success(
        "Бірдей Validation деректерінде автордың "
        "тарихи көрсеткіштерін қосу модельдің "
        "болжам сапасын айтарлықтай жақсартты."
    )

    st.subheader("Финалдық модельдер")

    left, right = st.columns(2)

    with left, st.container(border=True):
        st.subheader("PRE-PUBLISH AI")
        st.write("CatBoost E29")
        st.metric("Precision", "67.96%")
        st.metric("Recall", "45.08%")
        st.metric("AP", "0.5858")
        st.write("Видео жарияланғанға дейінгі болжам.")

    with right, st.container(border=True):
        st.subheader("EARLY VIRAL AI")
        st.write("LightGBM D2 + History")
        st.metric("Precision", "40.83%")
        st.metric("Recall", "86.25%")
        st.metric("AP", "0.7066")
        st.write("Видео жарияланғаннан кейінгі болжам.")

    st.subheader("Мақсатты көрсеткіштердің орындалуы")

    table(pd.DataFrame([
        ("PRE-PUBLISH", "40%", "60%",
         "67.96%", "45.08%", "Ішінара"),
        ("EARLY VIRAL", "40%", "60%",
         "40.83%", "86.25%", "Орындалды")
    ], columns=[
        "Режим",
        "Мақсат Precision",
        "Мақсат Recall",
        "Нақты Precision",
        "Нақты Recall",
        "Нәтиже"
    ]))

    st.subheader("Біздің ғылыми және практикалық үлесіміз")

    st.markdown("""
- Бірнеше датасетті жүйелі зерттеу.
- Автордың тарихи статистикасын есептеу.
- 36 және 44 кіріс белгісін қалыптастыру.
- Алгоритмдер мен гиперпараметрлерді салыстыру.
- Хронологиялық тәуелсіз тестілеу.
- Екі бөлек болжам режимін әзірлеу.
- Қазақ тіліндегі зерттеу веб-платформасын құру.
""")

    st.subheader("Зерттеудің шектеулері")

    st.markdown("""
- Модель вирустық таралуға кепілдік бермейді.
- Жаңа авторларда болжам сапасы төмендейді.
- PRE-PUBLISH Recall мақсатты 60%-ға жетпеді.
- EARLY режимінің AP өсімінің статистикалық
  маңыздылығы толық расталмады.
- Контент пен эмоциялардың алынған уақыты
  расталмағандықтан, олар финалдық
  PRE-PUBLISH моделіне енгізілмеді.
- Нәтижелер зерттелген деректерге қатысты.
""")

    st.subheader("Болашақ даму бағыттары")

    st.markdown("""
- TikTok статистикасын автоматты алу.
- Жаңа авторларға арналған модельді жетілдіру.
- Видео, аудио және мәтінді кешенді талдау.
- Модель бағаларын калибрлеу.
- Жаңа деректерде қайта тестілеу.
""")

    st.info(
        "Зерттеу нәтижелері екі финалдық модельдің "
        "тиімділігін сипаттайды. Веб-болжам формасының "
        "қазіргі нұсқасы бөлек бағаланады."
    )

    st.markdown(
        "[GitHub репозиторийі](https://github.com/enkh75/viral-ai-tiktok)"
    )

    st.markdown(
        "[Толық Google Colab зерттеуі](https://colab.research.google.com/github/enkh75/viral-ai-tiktok/blob/main/VIRAL_AI_FINAL_RESEARCH.delivery.ipynb)"
    )

    st.divider()
    st.header("Алдыңғы зерттеу қорытындылары")

    hero("Қорытынды", "Зерттеу міндеттерінің орындалуы және нәтижені қолдану шектері.")
    st.markdown("""
1. **Іріктеу және тазалау.** 50 000 жарияланымның 46 838 бейнесі модельге жарады. 776 бейне Viral класына кірді.
2. **Салыстыру.** Бастапқы Validation AP бойынша LightGBM үздік болды (0,0732). Бастапқы Test AP — 0,0359, Recall — 0,0603.
3. **Жетілдіру.** Теңгерімдеу, 9 қосымша белгі, мәтіндік векторлау және параметр іздеу нәтижелері «Эксперименттер» бөлімінде көрсетілген.
4. **Тәуелсіз бағалау.** Бастапқы модель мен кандидат E10-ның бірдей бейнелерінде тексерілді.
5. **Веб-қолжетімділік.** Метадеректерді енгізу, болжам және графиктер қазақ тіліндегі панельге біріктірілді.
""")
    report = research_results("e10")
    if report:
        st.write(f"E10-да {report['candidate']['eid']} кандидатының AP мәні **{report['candidate']['AP']:.4f}**, "
                 f"бастапқы LightGBM AP мәні **{report['baseline']['AP']:.4f}** болды. "
                 f"AP айырмасы **{report['ap_difference']:+.4f}**. "
                 "Болжам формасы әдепкіде сақталған бастапқы LightGBM моделін пайдаланады.")
    scale = research_results("e11")
    if scale:
        data = research_results("e11_dataset")
        selected = next(row for row in scale["outcomes"] if row["name"] == scale["selected"])
        st.write(f"E11-де {data['raw']:,} жарияланым біріктіріліп, {data['train']:,} бейнемен "
                 f"{len(scale['outcomes']) - 1} нұсқа оқытылды. Жаңа тестте таңдалған модельдің AP мәні "
                 f"**{selected['AP']:.4f}**, бастапқы модельдің AP мәні **{scale['baseline']['AP']:.4f}**.")
    refined = research_results("e12")
    if refined:
        st.write("E12 шекті күшейтудің салдарын өлшеді. Жалған дабыл саны азайды, "
                 "сонымен бірге модель тапқан вирустық бейнелер саны да азайды. "
                 "Сайтта XGBoost зерттеу режимін бөлек қосуға болады.")
    alert_quality = research_results("e13")
    if alert_quality:
        balanced, _, candidate = alert_quality["outcomes"]
        st.write(f"E13 тестінде XGBoost теңгерімді шегі {balanced['TP']} Viral тауып, {balanced['FP']} жалған дабыл берді. "
                 f"E13 кандидаты {candidate['TP']} Viral тауып, {candidate['FP']} жалған дабыл берді.")
    budget = research_results("e14")
    if budget:
        balanced, _, candidate = budget["outcomes"]
        st.write(f"E14 топтық тестінде табылған Viral саны {balanced['TP']} → {candidate['TP']}, "
                 f"жалған дабыл саны {balanced['FP']} → {candidate['FP']} болды.")
    st.subheader("Зерттеу шектеулері")
    st.markdown("""
- Сирек класс және айлар бойынша өзгеретін база модель сапасына әсер етеді.
- Бастапқы деректерде БАӘ басым. Кейінгі іріктеменің құрамы басқа, сондықтан AP сол іріктемеге қатысты түсіндіріледі.
- Қаралым әр бейнеде әр мерзімде тіркелген. E10 — жариялау айлары бойынша ретроспективті тексеріс; Train мақсатты кластарының бір бөлігі тест бейнелері жарияланғаннан кейін тіркелген қаралым статистикасымен анықталған.
- Видеоны, дыбысты және автор аудиториясын модель талдамайды. Модель бағасы калибрленбеген.
- Келесі зерттеу бағыттары — ел/ай топтары бойынша тұрақтылықты қайталап бағалау, бекітілген бақылау терезесі және калибрлеу.
""")
    with st.expander("Жоба туралы"):
        st.write("Python · pandas · scikit-learn · CatBoost · LightGBM · XGBoost · Streamlit · Altair")
        st.markdown(f"[VIRAL AI GitHub репозиторийі]({GITHUB_URL})")


def main():
    st.set_page_config(page_title="VIRAL AI", page_icon="◈", layout="wide", initial_sidebar_state="auto")
    st.html(ROOT / "dashboard" / "style.css")
    st.sidebar.html('<div class="va-brand"><span class="va-mark" aria-hidden="true">↗</span>'
                    '<div><strong>VIRAL AI</strong><small>TikTok зертханасы</small></div></div>')
    page = st.sidebar.radio("Бөлімдер", PAGES, key="page")
    st.sidebar.divider()
    st.sidebar.caption("Көрініс · ⋮ → Theme → System / Dark / Light")
    pages = (home, prediction, dataset, analysis_page, methodology, experiments, tuning,
             comparison, results_page, metrics_page, conclusion)
    pages[PAGES.index(page)]()


if __name__ == "__main__":
    main()
