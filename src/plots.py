import altair as alt
import pandas as pd

COLORS = alt.Scale(domain=["Обычные", "Аномалии"], range=["#4388D6", "#E05252"])


def counts_chart(n_total, n_anomalies):
    counts = pd.DataFrame({
        "Тип": ["Обычные", "Аномалии"],
        "Количество": [n_total - n_anomalies, n_anomalies],
    })
    return alt.Chart(counts).mark_bar().encode(
        x=alt.X("Тип:N"), y=alt.Y("Количество:Q"),
        color=alt.Color("Тип:N", scale=COLORS, legend=None),
        tooltip=["Тип", "Количество"],
    ).properties(title="Обычные транзакции и аномалии", height=300)


def amount_chart(data):
    return alt.Chart(data).mark_circle(opacity=0.6, size=45).encode(
        x=alt.X("Amount:Q", title="Сумма транзакции", scale=alt.Scale(zero=False)),
        y=alt.Y("jitter:Q", axis=None),
        color=alt.Color("Тип:N", scale=COLORS),
        tooltip=["Amount:Q", "Тип:N"],
    ).transform_calculate(jitter="random()").properties(
        title="Распределение сумм транзакций", height=300)


def metrics_chart(table):
    """Precision / Recall / F1 по алгоритмам. None, если метрик в таблице нет."""
    metric_cols = ["Precision", "Recall", "F1-score"]
    if not all(c in table.columns for c in metric_cols):
        return None
    melted = table.melt(id_vars="Алгоритм", value_vars=metric_cols,
                        var_name="Метрика", value_name="Значение")
    return alt.Chart(melted).mark_bar().encode(
        x="Алгоритм:N", xOffset="Метрика:N",
        y=alt.Y("Значение:Q", scale=alt.Scale(domain=[0, 1])),
        color="Метрика:N",
        tooltip=["Алгоритм", "Метрика", "Значение"],
    ).properties(title="Качество на проверочной выборке", height=350)


def pr_chart(curves, baseline):
    lines = alt.Chart(curves).mark_line().encode(
        x=alt.X("Recall:Q", title="Recall (полнота)", scale=alt.Scale(domain=[0, 1])),
        y=alt.Y("Precision:Q", title="Precision (точность)", scale=alt.Scale(domain=[0, 1])),
        color="Алгоритм:N",
        order="Recall:Q",
        tooltip=["Алгоритм", "Recall:Q", "Precision:Q"],
    )
    base = alt.Chart(pd.DataFrame({"y": [baseline]})).mark_rule(
        strokeDash=[4, 4], color="gray"
    ).encode(y="y:Q")
    return (lines + base).properties(height=400)