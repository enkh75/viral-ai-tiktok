"""Publish the VIRAL-160K comparison and Kazakh E11 study notes."""
import argparse
import json
from pathlib import Path
import shutil

import matplotlib.pyplot as plt

from dashboard.content import AUTHORS, SOURCE_URL
from research.publish import fig_trials, score_table


def bar_comparison(rows, path):
    ordered = sorted(rows, key=lambda row: row["AP"])
    fig, ax = plt.subplots(figsize=(10.5, 4.5), layout="constrained")
    fig.patch.set_facecolor("#F7F8FF")
    ax.set_facecolor("#F7F8FF")
    bars = ax.barh([row["name"] for row in ordered], [row["AP"] for row in ordered],
                   color=["#7551CF" if row["scores"] == "baseline_score" else "#007799"
                          for row in ordered], height=.62)
    ax.bar_label(bars, fmt="%.4f", padding=4, fontsize=9)
    ax.set_xlim(0, max(row["AP"] for row in rows) * 1.22)
    ax.set(xlabel="Average Precision", title="E11 · Бірдей тәуелсіз тест бейнелері")
    ax.grid(axis="x", alpha=.2)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def publish(run, output):
    files = {
        "dataset.json": "e11_dataset.json",
        "locked_selection.json": "e11_selection.json",
        "cv_trials.json": "e11_cv_trials.json",
        "e11.json": "e11.json",
        "e11_scores.csv.gz": "e11_scores.csv.gz",
    }
    for source, target in files.items():
        shutil.copyfile(run / source, output / target)
    data, selection, trials, test = [
        json.loads((run / name).read_text())
        for name in ("dataset.json", "locked_selection.json", "cv_trials.json", "e11.json")
    ]
    figures = output / "figures"
    figures.mkdir(exist_ok=True)
    if not fig_trials(trials, selection["validation"], figures / "e11_validation.png"):
        raise ValueError("No completed E11 trials")
    bar_comparison(test["outcomes"], figures / "e11_test.png")
    candidate = next(row for row in test["outcomes"] if row["name"] == test["selected"])
    leader = max(test["outcomes"], key=lambda row: row["AP"])
    delta = next(row for row in test["intervals"] if row["name"] == test["selected"])
    low, high = delta["percentiles"]
    codes_before = data["legacy_country"]["two_letter_codes"]
    codes_after = data["country"]["two_letter_codes"]
    cv = ["| Нұсқа | Train CV AP | Validation AP | Күйі |", "| --- | ---: | ---: | --- |"]
    comparison = {row["name"]: row for row in selection["validation"]}
    for trial in trials:
        if trial["status"] == "complete":
            row = comparison[trial["name"]]
            cv.append(f"| {trial['name']} | {trial['cv_ap']:.4f} | {row['AP']:.4f} | Аяқталды |")
        else:
            cv.append(f"| {trial['name']} |  |  | Қате |")

    lines = [
        "# VIRAL AI · VIRAL-160K және E11", "",
        f"**Орындағандар** · {' және '.join(AUTHORS)}", "",
        "## Мақсат және гипотеза", "",
        "Жарияланым саны мен географиялық қамтуды ұлғайтып, әртүрлі модельдерді бірдей деректе "
        "оқыту, валидациялау және тәуелсіз бағалау. Үлкен іріктеме кейінгі кезеңдегі AP-ны "
        "арттыруы мүмкін, ал алгоритм таңдауы Validation AP арқылы тексеріледі.", "",
        "## Деректер және бөлініс", "",
        f"[Hugging Face дереккөзі]({SOURCE_URL}), бекітілген ревизия. "
        f"{data['legacy_raw']:,} бастапқы жарияланым мен {data['expansion_raw']:,} қосымша жазба "
        f"біріктіріліп, **{data['raw']:,} жарияланым** алынды. Тазаланған **{data['eligible']:,} бейненің "
        f"{data['viral']:,}** жазбасы Viral. Бастапқы іріктемемен қайталанған ID саны — "
        f"{data['duplicate_with_legacy']}. Екі әріптік ел кодтарының саны {codes_before}-тен "
        f"{codes_after}-ке өсті.", "",
        f"Екі дерек көзінің бөлуі бөлек стратификацияланды. Ортақ Train — **{data['train']:,}** "
        f"({data['train_viral']:,} Viral), Validation — **{data['validation']:,}** "
        f"({data['validation_viral']:,} Viral), бөлек сақталған Test — **{data['reserved']:,}**.",
        "",
        "## Әдіс, параметрлер және нәтижелер", "",
        "Dummy, Logistic Regression, CatBoost, LightGBM, Random Forest және XGBoost, сондай-ақ "
        "SMOTENC қосылған LightGBM бірдей бөліністе оқытылды. Logistic Regression мен "
        "CatBoost параметрлері E7 және E6-дан алынды. Сақталған LightGBM-ді тура салыстыру "
        "үшін E11-де сол негізгі конфигурация да қайта үйретілді. Үш қатпарлы CV тек Train "
        "ішінде орындалды. Кандидат Validation AP бойынша бекітіліп, жіктеу шегі Validation F1-мен "
        "есептелді. Dummy үшін шек 0,5.", "",
        "[Іріктеу коды](acquire.py) · [Оқыту және тест коды](scale.py) · "
        "[Барлық конфигурациялар мен қатпарлар](results/e11_cv_trials.json) · "
        "[Бекітілген тәсіл және модель хэштері](results/e11_selection.json)", "",
        *cv, "",
        "[CV және Validation салыстыру графигі](results/figures/e11_validation.png)", "",
        "## Жаңа тәуелсіз E11 тесті", "",
        f"Жариялау мерзімі — 2025 желтоқсан – 2026 ақпан. {test['raw']:,} жүктелген жазбадан "
        f"тазалаудан кейін **{test['n']:,} бейне**, оның ішінде **{test['viral']:,} Viral** қалды. "
        f"VIRAL-160K жиынымен ортақ ID — {test['development_overlap']}, "
        f"E10 жиынымен ортақ ID — {test['e10_overlap']}. "
        "Бұл жариялау мерзімі бойынша ретроспективті тест.", "",
        score_table(test["outcomes"], test=True), "",
        "[Барлық E11 метрикалары](results/e11.json) · [Нақты болжам бағалары](results/e11_scores.csv.gz) · "
        "[Тест AP графигі](results/figures/e11_test.png)", "",
        "## Талдау және қорытынды", "",
        f"Validation арқылы таңдалған нұсқа — **{candidate['name']}**. Оның тәуелсіз AP мәні "
        f"**{candidate['AP']:.4f}**, бастапқы LightGBM-де **{test['baseline']['AP']:.4f}**. "
        f"Айырма **{delta['ap_difference']:+.4f}**, 95% айлық кластерлік bootstrap аралығы "
        f"[{low:+.4f}; {high:+.4f}]. Кластерлер саны аз болғандықтан, интервал бағдарлық.", "",
        f"E11 тестіндегі ең жоғары нүктелік AP — **{leader['name']} · {leader['AP']:.4f}**. "
        "Бұл көрілген тесттің сипаттамалық нәтижесі. Кандидатты таңдау валидацияда бекітілді. "
        "Қолданба болжамы сақталған бастапқы LightGBM арқылы беріледі.", "",
    ]
    (output.parent / "VIRAL-160K.md").write_text("\n".join(lines), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=Path("research_run/scale"))
    parser.add_argument("--output", type=Path, default=Path("research/results"))
    args = parser.parse_args()
    publish(args.run, args.output)


if __name__ == "__main__":
    main()
