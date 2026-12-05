"""Один запуск анализа: вся «тяжёлая» логика, не зависящая от Streamlit."""
import time

import pandas as pd

from .evaluate import calc_metrics, confusion_table, detect_anomalies, get_labels
from .export import to_csv
from .models import format_params, resolve_params

MAX_POINTS = 2000  # сколько точек каждого типа рисовать на графике сумм


def _amount_sample(result, max_points=MAX_POINTS):
    """Выборка сумм для графика: не больше max_points точек каждого типа."""
    if "Amount" not in result.columns:
        return None
    d = result[["Amount", "Anomaly"]].copy()
    d["Тип"] = d["Anomaly"].map({0: "Обычные", 1: "Аномалии"})
    return pd.concat([
        g.sample(min(len(g), max_points), random_state=42)
        for _, g in d.groupby("Anomaly")
    ])


def run_analysis(df, method, use_log=True, feature_cols=None,
                 label_col=None, top_frac=None, params=None, extra=None):
    """Запускает алгоритм и возвращает готовый к показу результат (словарь).

    params - параметры выбранного метода (например {"nu": 0.1}); то, что не указано,
    берётся из DEFAULT_PARAMS. Использованные значения возвращаются в результате.

    extra - ExtraFeatures (временные и клиентские признаки) или None.

    Excel здесь намеренно не формируется: он медленный и делается по кнопке.
    """
    resolved = resolve_params(method, params)  # проверка значений до тяжёлого расчёта
    start = time.perf_counter()
    result = detect_anomalies(df, method, use_log, feature_cols, label_col, top_frac, resolved, extra)
    seconds = time.perf_counter() - start

    sorted_all = result.sort_values("Score", ascending=False)
    anomalies = sorted_all[sorted_all["Anomaly"] == 1]

    y = get_labels(df, label_col)
    return {
        "method": method,
        "params": resolved,
        "params_text": format_params(method, resolved),
        "extra_text": extra.describe() if extra is not None else "нет",
        "seconds": seconds,
        "top_frac": top_frac,
        "n_total": len(result),
        "anomalies": anomalies,
        "anomalies_csv": to_csv(anomalies),
        "anomalies_xlsx": None,  # заполняется по кнопке в интерфейсе
        "amount_sample": _amount_sample(result),
        "metrics": calc_metrics(y, result["Anomaly"]) if y is not None else None,
        "confusion": confusion_table(y, result["Anomaly"]) if y is not None else None,
    }