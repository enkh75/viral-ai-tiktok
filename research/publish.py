"""Build the dashboard tables, per-experiment figures and Kazakh study journal."""
import argparse
import json
from pathlib import Path
import shutil

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from dashboard.content import AUTHORS, EXPERIMENTS, METRICS, SOURCE_URL

OBJECTIVES = {
    "E0": ("Төрт тарихи алгоритмді ортақ өлшеммен салыстыру.",
           "E0 CV — қайта оқытылған төрт нұсқа. CatBoost үшін 56 ағаш тарихи ерте тоқтаудың нәтижесі. "
           "Сақталған LightGBM бөлек жүктеліп, Validation AP тарихи CSV мәнімен салыстырылды."),
    "E1": ("Дубликаттау арқылы класс теңгерімін өзгерту.",
           "RandomOverSampler сирек / жиі класс қатынасын 0,25-ке жеткізеді. "
           "LightGBM үшін класс салмағы осы теңгерімдеу тәсілімен ауыстырылды."),
    "E2": ("Категориялық бағандарды сақтайтын синтетикалық үлгілерді тексеру.",
           "Сандар масштабталады, ел мен тіл уақытша ordinal код алады. SMOTENC k=5, "
           "sampling_strategy=0,25. Санаттар теңгерімдеуден кейін one-hot кодталады."),
    "E3": ("Бастапқы 10 белгіге 9 детерминді белгі қосу.",
           "Эмодзи бірліктері, сұрақ пен леп белгілері, сипаттама/хэштег жалаушалары, сөздің орташа "
           "ұзындығы, хэштег қатынасы және UTC сағатының sin/cos мәндері."),
    "E4": ("Сипаттама мәтініндегі қосымша ақпаратты өлшеу.",
           "LightGBM, сөздің 1–2 граммасы, min_df=4, max_features=3500, sublinear_tf=True. "
           "Сөздік пен IDF әр оқыту қатпарының мәтінінен есептеледі."),
    "E5": ("LightGBM ағаш құрылымы мен тұрақтандыру параметрлерін таңдау.",
           "Жапырақ саны, ағаш саны, жапырақтағы минимум, оқу жылдамдығы және L2 торы."),
    "E6": ("CatBoost үшін модель күрделілігін реттеу.",
           "Тереңдік, итерация саны, оқу жылдамдығы және L2 торы. Санаттар CatBoost ішінде өңделеді."),
    "E7": ("Логистикалық регрессияның тұрақтандыру параметрлерін таңдау.",
           "L1/L2 және C торы; liblinear, теңгерілген класс салмақтары, сандық масштабтау, one-hot."),
    "E8": ("Екі балама ағаш ансамблін бағалау.",
           "Random Forest үшін теңгерілген класс салмағы. XGBoost үшін scale_pos_weight әр "
           "оқыту қатпарының теріс/оң класс қатынасынан есептеледі."),
    "E9": ("Жеке тәсілдерден ортақ кандидаттар құру.",
           "CV-де ұтқан LightGBM параметрлері және E0 LightGBM-нен жоғары CV AP берген үйлесімді әдістер. "
           "Екінші нұсқа — Train CV бойынша мықты екі бөлек модель отбасының тең салмақты ансамблі. "
           "SMOTENC-ке мәтін берілмейді."),
}


def fig_trials(rows, selected, dest):
    complete = [row for row in rows if row["status"] == "complete"]
    if not complete:
        return False
    labels = [row["name"] for row in complete]
    pos = np.arange(len(complete))
    fig, ax = plt.subplots(figsize=(9, max(2.4, 1.0 + .42 * len(complete))), layout="constrained")
    fig.patch.set_facecolor("#F7F8FF")
    ax.set_facecolor("#F7F8FF")
    ax.barh(pos, [row["cv_ap"] for row in complete], xerr=[row["cv_sd"] for row in complete],
            color="#7551CF", alpha=.9, capsize=3, height=.58, label="Train CV AP ± σ")
    marked = {row["name"]: row["AP"] for row in selected}
    indices = [i for i, label in enumerate(labels) if label in marked]
    if indices:
        ax.scatter([marked[labels[i]] for i in indices], indices, color="#007799", marker="D",
                   s=38, label="Validation AP", zorder=3)
    ax.set_yticks(pos, labels, fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel("Average Precision")
    ax.legend(loc="lower right", fontsize=8)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="x", alpha=.16)
    ax.set_axisbelow(True)
    fig.savefig(dest, dpi=150)
    plt.close(fig)
    return True


def fig_e10(report, dest):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    fig.patch.set_facecolor("#F7F8FF")
    for ax, curve, xaxis, yaxis in zip(axes, ("pr", "roc"), ("Recall", "FPR"), ("Precision", "TPR")):
        ax.set_facecolor("#F7F8FF")
        for role, label, color in (("baseline", "Бастапқы LightGBM", "#7551CF"),
                                   ("candidate", "Зерттеу кандидаты", "#007799")):
            x, y = np.array(report["curves"][role][curve]).T
            ax.plot(x, y, label=label, color=color)
        x = report["positive_fraction"]
        ax.plot([0, 1], [x, x] if curve == "pr" else [0, 1], color="#696981", linestyle="--")
        ax.set(xlabel=xaxis, ylabel=yaxis, xlim=(0, 1))
        ax.legend(fontsize=8)
        ax.grid(alpha=.16)
        ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(dest, dpi=150)
    plt.close(fig)


def score_table(rows, test=False):
    models = [row.get("name", "") for row in rows]
    fields = [*METRICS, "Threshold"]
    if test:
        fields += ["TN", "FP", "FN", "TP"]
    header = "| Нұсқа | " + " | ".join(fields) + " |"
    lines = [header, "| --- |" + " ---: |" * len(fields)]
    for name, row in zip(models, rows):
        values = [f"{row[key]:.4f}" if not isinstance(row[key], int) else str(row[key]) for key in fields]
        lines.append("| " + " | ".join([name, *values]) + " |")
    return "\n".join(lines)


def publish(run, output):
    output.mkdir(parents=True, exist_ok=True)
    figures = output / "figures"
    figures.mkdir(exist_ok=True)
    public_files = ["cv_trials.json", "validation.json", "locked_selection.json",
                    "dataset.json", "viral50k_examples.csv", "e10.json", "e10_scores.csv.gz"]
    for name in public_files:
        shutil.copyfile(run / name, output / name)
    cv = json.loads((output / "cv_trials.json").read_text())
    validation = json.loads((output / "validation.json").read_text())
    selection = json.loads((output / "locked_selection.json").read_text())
    holdout = json.loads((output / "e10.json").read_text())
    data = json.loads((output / "dataset.json").read_text())
    source_counts = data["legacy"]
    e0_ap = next(row["AP"] for row in validation if row["name"] == "LightGBM")
    e0_cv = next(row["cv_ap"] for row in cv if row["name"] == "LightGBM")
    lines = [
        "# VIRAL AI · Зерттеу журналы", "",
        f'**Орындағандар** · {" және ".join(AUTHORS)}', "",
        "## Жиындар мен нұсқалар", "",
        f"Дереккөз — [datasocial/tiktok-5.6B-videos]({SOURCE_URL}), "
        f"ревизия `{data['source']['revision']}`. Қаңтар–мамыр, әр айға 10 000 жазба, "
        "ағындық араластыру seed 42, буфер 20 000. Бастапқы блокноттағы алғашқы бес ID, "
        "тазалау көлемдері мен оң класс саны қайта алынған деректермен бірдей.", "",
        f"Тазалаудан кейін {source_counts['n']:,} бейне және {source_counts['viral']:,} Viral. "
        "Train 32 786, Validation 7 026, мұрағаттық Test 7 026. E0–E9 CSV және фигуралар жаңа "
        "жіктеу шектерін есепке алады. Мұрағаттық нәтижелер репозиторий түбіріндегі файлдарда.", "",
        "Әр әдіс үш ортақ стратификацияланған Train қатпарында (seed 42) бағаланады. "
        "CV AP мәндері гиперпараметрді таңдайды. Жеке Validation AP соңғы кандидатты таңдайды, "
        "ал Validation F1 оның шегін бекітеді. TF-IDF, кодтау және теңгерімдеу қатпар ішінде үйретіледі.", "",
        f"Сақталған LightGBM қайта құрылған Validation жиынында AP "
        f"**{selection['legacy_validation_ap_verified']:.8f}** көрсетті. Өңдеу мен іріктеу коды "
        "[acquire.py](acquire.py), [features.py](features.py), [train.py](train.py), "
        "[evaluate.py](evaluate.py) файлдарында.", "",
        "## E0–E9 · Тәжірибелер", "",
    ]
    for eid, (objective, method) in OBJECTIVES.items():
        name, hypothesis = EXPERIMENTS[eid]
        tested = [row for row in cv if row["eid"] == eid]
        scored = [row for row in validation if row["eid"] == eid]
        path = figures / f"{eid.lower()}.png"
        has_figure = fig_trials(tested, scored, path)
        lines += [f"### {eid} · {name}", "", f"**Мақсат.** {objective}", "",
                  f"**Гипотеза.** {hypothesis}", "", f"**Әдіс.** {method}", "",
                  "**Код пен параметрлер.** [Оқыту коды](train.py) және "
                  "[әр нұсқаның толық конфигурациясы мен қатпар мәндері](results/cv_trials.json).", "",
                  "| Нұсқа | Train CV AP | σ | Күйі |",
                  "| --- | ---: | ---: | --- |"]
        for row in tested:
            if row["status"] == "complete":
                lines.append(f"| {row['name']} | {row['cv_ap']:.4f} | {row['cv_sd']:.4f} | Аяқталды |")
            else:
                lines.append(f"| {row['name']} |  |  | Қате |")
        lines += ["", score_table(scored) if scored else "Валидация нәтижесі тіркелмеген.", ""]
        if has_figure:
            lines += [f"[{eid} графигі](results/figures/{path.name})", ""]
        if scored:
            best = max(scored, key=lambda row: row["AP"])
            delta = best["AP"] - e0_ap
            cv_delta = max(row["cv_ap"] for row in tested if row["status"] == "complete") - e0_cv
            conclusion = ("Кейінгі E10 сынағы үшін анықтама ретінде қолданылды." if eid == "E0" else
                          "Validation AP бастапқы LightGBM мәнінен жоғары." if delta > 0 else
                          "Validation AP бастапқы LightGBM мәніне тең немесе төмен.")
            lines += [f"**Талдау және қорытынды.** Үздік Validation AP — **{best['AP']:.4f}** "
                      f"({best['name']}). E0 LightGBM-ге қатысты айырма CV-де {cv_delta:+.4f}, "
                      f"Validation жиынында {delta:+.4f}. {conclusion}", ""]
        else:
            lines += ["**Қорытынды.** Нәтиже алу үшін қате журналындағы себепті түзету қажет.", ""]

    fig_e10(holdout, figures / "e10.png")
    lower, upper = holdout["ap_difference_interval"]["percentiles"]
    e10_conclusion = ("Тәуелсіз тест кандидат AP-сының өсуін растамады." if holdout["ap_difference"] <= 0
                      else "Кандидаттың нүктелік AP бағасы жоғары.")
    lines += [
        "## E10 · Жаңа уақыттық тест", "",
        "**Мақсат.** Бастапқы және бекітілген кандидат сапасын бірдей кейінгі бейнелерде тексеру.", "",
        f"**Гипотеза.** {EXPERIMENTS['E10'][1]}", "",
        f"**Әдіс.** 2025 жылғы қыркүйек–қараша, {holdout['source']['raw_rows']:,} бастапқы жазба. "
        f"Тазалаудан кейін {holdout['n']:,} бейне, {holdout['positives']:,} Viral "
        f"({holdout['positive_fraction']:.2%}). VIRAL-50K-пен ортақ ID саны — {holdout['shared_video_ids']}. "
        "Нәтижені есептеу үшін болжамдар екі модельден бірдей ретпен алынды. "
        "E10 — жарияланым мерзімі бойынша ретроспективті сынақ. Кейбір Train нысан белгілері E10 "
        "жарияланымдарынан кейін жаңарған қаралым статистикасынан алынған.", "",
        "**Код және параметрлер.** [E10 бағалау коды](evaluate.py), "
        "[E10-ға дейін бекітілген кандидат](results/locked_selection.json), [E10 хаттамасы](results/e10.json), "
        "[Анонимді нақты бағалар мен кластар](results/e10_scores.csv.gz).", "",
        score_table([holdout["baseline"], holdout["candidate"]], test=True), "",
        "[E10 Precision–Recall және ROC графиктері](results/figures/e10.png)", "",
        f"**Талдау және қорытынды.** AP айырмасы (кандидат − бастапқы) **{holdout['ap_difference']:+.4f}**. "
        f"Айлар бойынша стратификацияланған 500 жұптық row-group bootstrap қайталамасының 95% аралығы "
        f"[{lower:+.4f}; {upper:+.4f}]. Тестте небәрі 12 дерек тобы болғандықтан, аралық бағдарлық. "
        f"{e10_conclusion} "
        "Қолданбадағы болжам сақталған бастапқы модельмен жасалады.", "",
    ]
    expansion = data.get("expansion")
    if expansion:
        initial, extra = source_counts["country"], expansion["country"]
        lines += [
            "## Іріктемені кеңейту пилоты", "",
            f"Қаңтар–мамырдың әр айлық файлын төрт бөлікке бөліп, әр бөліктен бір row group алынды. "
            f"Әр group ішінен кездейсоқ 5 500 жазба таңдалды, барлығы {expansion['source']['raw_rows']:,}. "
            f"VIRAL-50K идентификаторларымен {expansion['duplicate_with_legacy']} сәйкестік алынып тасталды. "
            f"Тазалаудан кейін {expansion['n']:,} бейне және {expansion['viral']:,} Viral қалды.", "",
            f"Екі әріптік ел кодтары {initial['two_letter_codes']}-тен {extra['two_letter_codes']}-ке өзгерді. "
            f"Ең жиі кодтың үлесі {initial['leading_country']} {initial['leading_share']:.2%} → "
            f"{extra['leading_country']} {extra['leading_share']:.2%}. Әр түрлі файл орны әркелкілікті "
            "арттыра алады. Ел коды видео авторының орналасуын тәуелсіз растауға жеткіліксіз. "
            "Кеңейтілген жиын E0–E10 модельдеріне берілмеді.", "",
        ]
    lines += [
        "## Шектеулер және келесі зерттеу", "",
        "Дереккөздегі статистика әр видеода әр уақытта өлшенген. Сондықтан нысана — кемінде 90 күн бақыланған "
        "бейненің соңғы тіркелген 100 000 қаралым шегіне жетуі. UTC және мәтін метадеректері ғана қолданылады. "
        "Дереккөзде автор идентификаторы жоқ, сондықтан автор деңгейіндегі қиылысу тексерілмеді. "
        "Кейін бірнеше уақыттық тест, ел бойынша бөлек тексеріс, тең бақылау терезесі және калибрлеу қажет.", "",
    ]
    (output.parent / "ЖУРНАЛ.md").write_text("\n".join(lines))


if __name__ == "__main__":
    options = argparse.ArgumentParser(description=__doc__)
    options.add_argument("--run", type=Path, default=Path("research_run"))
    options.add_argument("--output", type=Path, default=Path("research/results"))
    args = options.parse_args()
    publish(args.run, args.output)
