import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

BASELINE = "Базовая"
CURRENT = "Новая"


def read_predictions(uploaded, key):
    if uploaded is None:
        return None

    try:
        table = pd.read_csv(uploaded)
    except (pd.errors.EmptyDataError, pd.errors.ParserError, UnicodeDecodeError):
        st.error("Не удалось прочитать CSV. Проверьте кодировку UTF-8 и разделитель-запятую.")
        return None

    column = "prediction"
    if column not in table.columns:
        column = st.selectbox("Столбец с предсказаниями", table.columns, key=key)

    predictions = pd.to_numeric(table[column], errors="coerce")
    valid = predictions[np.isfinite(predictions)]
    if valid.empty:
        st.error("В выбранном столбце нет числовых предсказаний.")
        return None

    dropped = len(predictions) - len(valid)
    if dropped:
        st.warning(f"Пропущено строк без корректного прогноза: {dropped}.")
    return valid


def summarize(datasets):
    rows = []
    for label, predictions in datasets.items():
        rows.append(
            {
                "Выборка": label,
                "Объектов": len(predictions),
                "Среднее": predictions.mean(),
                "Медиана": predictions.median(),
                "Минимум": predictions.min(),
                "90-й перцентиль": predictions.quantile(0.9),
                "Максимум": predictions.max(),
            }
        )
    return pd.DataFrame(rows).round(2)


def distribution_chart(datasets, color):
    edges = np.histogram_bin_edges(pd.concat(datasets.values()), bins=20)
    rows = []
    for label, predictions in datasets.items():
        counts, _ = np.histogram(predictions, bins=edges)
        rows.append(
            pd.DataFrame(
                {
                    "Выборка": label,
                    "От": edges[:-1],
                    "До": edges[1:],
                    "Доля": counts / len(predictions),
                }
            )
        )
    return (
        alt.Chart(pd.concat(rows, ignore_index=True))
        .mark_bar(opacity=0.45)
        .encode(
            x=alt.X("От:Q", bin="binned", title="Прогноз цены"),
            x2="До:Q",
            y=alt.Y("Доля:Q", stack=None, axis=alt.Axis(format=".0%")),
            color=color,
            tooltip=["Выборка:N", alt.Tooltip("От:Q", format=".2f"),
                     alt.Tooltip("До:Q", format=".2f"), alt.Tooltip("Доля:Q", format=".1%")],
        )
    )


def percentile_chart(datasets, color):
    levels = np.linspace(0, 1, 101)
    rows = []
    for label, predictions in datasets.items():
        rows.append(
            pd.DataFrame(
                {
                    "Выборка": label,
                    "Перцентиль": levels,
                    "Прогноз цены": predictions.quantile(levels).to_numpy(),
                }
            )
        )
    return (
        alt.Chart(pd.concat(rows, ignore_index=True))
        .mark_line()
        .encode(
            x=alt.X("Перцентиль:Q", axis=alt.Axis(format=".0%")),
            y=alt.Y("Прогноз цены:Q", scale=alt.Scale(zero=False)),
            color=color,
            tooltip=["Выборка:N", alt.Tooltip("Перцентиль:Q", format=".0%"),
                     alt.Tooltip("Прогноз цены:Q", format=".2f")],
        )
    )


def main():
    st.set_page_config(page_title="Сравнение прогнозов аренды", layout="wide")
    st.title("Сравнение прогнозов аренды")

    baseline_column, current_column = st.columns(2)
    with baseline_column:
        baseline_file = st.file_uploader("Базовый CSV", type="csv", key="baseline_csv")
        baseline = read_predictions(baseline_file, "baseline_prediction")
    with current_column:
        current_file = st.file_uploader("Новый CSV", type="csv", key="current_csv")
        current = read_predictions(current_file, "current_prediction")

    datasets = {
        label: values
        for label, values in ((BASELINE, baseline), (CURRENT, current))
        if values is not None
    }
    if not datasets:
        return

    st.dataframe(summarize(datasets), hide_index=True)
    color = alt.Color(
        "Выборка:N",
        scale=alt.Scale(domain=[BASELINE, CURRENT], range=["#216099", "#b65120"]),
    )

    st.subheader("Распределение прогнозов")
    st.caption("Интервалы одинаковы для двух выборок. Высота столбца показывает долю прогнозов в интервале.")
    st.altair_chart(distribution_chart(datasets, color), width="stretch")

    st.subheader("Прогнозы по перцентилям")
    st.caption("В точке 50% показана медиана, в точке 90% — граница для нижних 90% прогнозов.")
    st.altair_chart(percentile_chart(datasets, color), width="stretch")


if __name__ == "__main__":
    main()
