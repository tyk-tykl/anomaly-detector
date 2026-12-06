import altair as alt
import pandas as pd

from .comparison import combos_long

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


def overlap_heatmap(jaccard, counts):
    """Матрица пересечений: цвет - доля общих записей (Jaccard), число - сколько общих."""
    rows = [{"A": a, "B": b, "Jaccard": float(jaccard.loc[a, b]), "Общих": int(counts.loc[a, b])}
            for a in jaccard.index for b in jaccard.columns]
    base = alt.Chart(pd.DataFrame(rows)).encode(
        x=alt.X("B:N", title=None, sort=list(jaccard.columns), axis=alt.Axis(labelAngle=-20)),
        y=alt.Y("A:N", title=None, sort=list(jaccard.index)))
    rect = base.mark_rect().encode(
        color=alt.Color("Jaccard:Q", scale=alt.Scale(domain=[0, 1], scheme="blues"),
                        title="Jaccard"),
        tooltip=["A", "B", alt.Tooltip("Jaccard:Q", format=".2f"), "Общих:Q"])
    text = base.mark_text().encode(
        text="Общих:Q",
        color=alt.condition(alt.datum.Jaccard > 0.5, alt.value("white"), alt.value("black")))
    return (rect + text).properties(height=300, title="Сколько записей нашли оба метода")


def combos_chart(combos):
    """Сколько записей нашла каждая комбинация методов; с метками - сколько из них настоящие."""
    long = combos_long(combos)
    order = list(dict.fromkeys(long["Кто нашёл"]))
    if long["Тип"].nunique() > 1:
        color = alt.Color("Тип:N", scale=alt.Scale(
            domain=["Настоящие аномалии", "Остальные"], range=["#E05252", "#9AA5B1"]))
    else:
        color = alt.Color("Тип:N", legend=None)
    return alt.Chart(long).mark_bar().encode(
        y=alt.Y("Кто нашёл:N", sort=order, title=None),
        x=alt.X("Записей:Q"), color=color,
        tooltip=["Кто нашёл", "Тип", "Записей"],
    ).properties(title="Кто какие записи нашёл (самые частые комбинации)", height=320)