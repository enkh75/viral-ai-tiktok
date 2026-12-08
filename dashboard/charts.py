"""Native Vega-Lite charts inherit the selected Streamlit theme."""
import altair as alt
import pandas as pd
import streamlit as st


def bars(data, label, value, *, height=250, series=None, horizontal=True):
    value_axis = alt.X(f"{value}:Q", title=value) if horizontal else alt.Y(f"{value}:Q", title=value)
    label_axis = alt.Y(f"{label}:N", sort="-x", title=None) if horizontal else alt.X(
        f"{label}:N", sort=None, title=None, axis=alt.Axis(labelAngle=0))
    encodings = {"x": value_axis if horizontal else label_axis,
                 "y": label_axis if horizontal else value_axis,
                 "tooltip": [label, alt.Tooltip(f"{value}:Q", format=".4~f")]}
    if series:
        encodings["color"] = alt.Color(series, title=None)
        encodings["yOffset" if horizontal else "xOffset"] = series
        encodings["tooltip"].append(series)
    chart = alt.Chart(data).mark_bar(cornerRadiusEnd=4).encode(**encodings).properties(height=height)
    st.altair_chart(chart, width="stretch")


def lines(data, x, y, *, horizontal_label=None, series=None, height=275, st_key=None):
    encodings = {"x": alt.X(f"{x}:Q", title=horizontal_label or x),
                 "y": alt.Y(f"{y}:Q", title=y),
                 "tooltip": [alt.Tooltip(f"{x}:Q", format=".4f"),
                             alt.Tooltip(f"{y}:Q", format=".4f")]}
    if series:
        encodings["color"] = alt.Color(series, title=None)
        encodings["tooltip"].append(series)
    chart = alt.Chart(data).mark_line(strokeWidth=2.3).encode(**encodings).properties(height=height)
    st.altair_chart(chart, width="stretch", key=st_key)


def curve_view(report, curve):
    axis_x, axis_y = ("Recall", "Precision") if curve == "pr" else ("FPR", "TPR")
    rows = [[x, y, name] for key, name in (("baseline", "Бастапқы LightGBM"),
            ("candidate", "Зерттеу кандидаты")) for x, y in report["curves"][key][curve]]
    if curve == "pr":
        rows.extend([[0, report["positive_fraction"], "Оң класс үлесі"],
                     [1, report["positive_fraction"], "Оң класс үлесі"]])
    else:
        rows.extend([[0, 0, "Кездейсоқ ранг"], [1, 1, "Кездейсоқ ранг"]])
    lines(pd.DataFrame(rows, columns=[axis_x, axis_y, "Модель"]),
          axis_x, axis_y, series="Модель:N", st_key=f"e10-{curve}")


def confusion(counts, key):
    rows = [
        ("Not Viral", "Not Viral", counts["TN"]), ("Not Viral", "Viral", counts["FP"]),
        ("Viral", "Not Viral", counts["FN"]), ("Viral", "Viral", counts["TP"]),
    ]
    frame = pd.DataFrame(rows, columns=["Нақты", "Болжанған", "Саны"])
    encoded = alt.Chart(frame).encode(
        x=alt.X("Болжанған:N", sort=["Not Viral", "Viral"], axis=alt.Axis(labelAngle=0)),
        y=alt.Y("Нақты:N", sort=["Not Viral", "Viral"]),
        tooltip=["Нақты", "Болжанған", "Саны"])
    matrix = encoded.mark_rect(cornerRadius=4).encode(
        color=alt.Color("Саны:Q", scale=alt.Scale(type="symlog", scheme="purples"), legend=None))
    numbers = encoded.mark_text(size=16, fontWeight="bold").encode(
        text="Саны:Q", color=alt.condition("datum['Саны'] >= 100", alt.value("#ffffff"),
                                          alt.value("#201936")))
    st.altair_chart((matrix + numbers).properties(height=185), width="stretch", key=key)
