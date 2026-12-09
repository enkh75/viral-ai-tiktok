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
    path = ROOT / "tiktok_viral_model.pkl" if key == "baseline" else RESULTS / "e12_model.joblib"
    return joblib.load(path)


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
    hero("Болжам жасау", "Екі модельді бірдей бейне параметрлерімен тексеруге болады.")
    report = research_results("e12")
    experimental = bool(report and (RESULTS / "e12_model.joblib").exists())
    choices = ["Бастапқы LightGBM", "XGBoost · E12 зерттеу нұсқасы"] if experimental else ["Бастапқы LightGBM"]
    model_name = st.radio("Болжам моделі", choices, horizontal=True,
                          index=int(experimental and report["promoted"]))
    mode, cohort_metrics = "baseline", None
    if model_name == choices[-1] and experimental:
        st.caption("Зерттеу режимі · жоғары ұпай бөлек тексеруді қажет ететін сигнал ретінде көрсетіледі.")
        names = {"Сақтық шегі": "strict", "Теңгерімді шек": "balanced"}
        mode = names[st.radio("XGBoost шегі", tuple(names), horizontal=True)]
        cohort_metrics = report["models"][report["selected"]][mode]
    try:
        bundle = load_model("baseline" if mode == "baseline" else "experimental")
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
            if mode != "baseline" and not report["subgroups"].get(row["country"], {}).get("n"):
                st.caption("Бұл ел үшін E12-де жеке сапа бағасы берілмеген.")
            with st.expander(f"Модельге берілген {len(row)} белгі"):
                table(pd.DataFrame(list(row.items()), columns=["Белгі", "Мән"]).astype({"Мән": str}))
        else:
            st.write("Параметрлерді енгізіп, болжамды есептеңіз.")
            st.metric("Жіктеу шегі", f"{threshold:.4f}")
        if cohort_metrics:
            st.caption(f"E12 · осы шекте {cohort_metrics['TP']} / {report['positives']} Viral табылды, "
                       f"{cohort_metrics['FP']} жалған дабыл · Precision {cohort_metrics['Precision']:.2%}.")
        else:
            st.caption("Бастапқы тестте LightGBM вирустық бейнелердің 6,03%-ын тапты.")
        st.caption("Модель ұпайы калибрленбеген. Нысана — кемінде 90 күн бақыланған бейненің тіркелген қаралымы.")


def dataset():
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
""")


def experiments():
    hero("Эксперименттер", "Бастапқы тәсілдер, теңгерімдеу, жаңа белгілер және уақыттық тексеріс.")
    results = research_results("validation") or []
    trials = research_results("cv_trials") or []
    holdout = research_results("e10")
    scale = research_results("e11")
    scale_selection = research_results("e11_selection")
    refined = research_results("e12")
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
    st.markdown(f"[Зерттеу коды мен журналы]({GITHUB_URL}/tree/codex/viral-ai-research-dashboard/research)")


def tuning():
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


def results_page():
    hero("Модель нәтижелері", "Бастапқы LightGBM тесті және кейінгі айлардағы тәуелсіз салыстыру.")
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
