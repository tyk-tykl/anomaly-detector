import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split

from .features import CustomerStats, time_features
from .models import METHODS, fit_predict_score, format_params
from .preprocessing import add_features, build_features, clean_and_scale

MAX_TEST = 100000
MAX_CURVE_POINTS = 500
SEEDS = [42, 43, 44, 45, 46]  # пять запусков с разным разбиением
TOP_FRAC = 0.01               # доля транзакций для Precision@K / Recall@K
RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"

MEAN_COLS = ["Precision", "Recall", "F1-score", "Avg Precision",
             "ROC-AUC", "Precision@1%", "Recall@1%"]
STD_COLS = ["F1-score", "Avg Precision", "ROC-AUC", "Recall@1%"]


def get_labels(df, label_col="Class"):
    if not label_col or label_col not in df.columns:
        return None
    y = pd.to_numeric(df[label_col], errors="coerce")
    if y.isna().any() or not y.isin([0, 1]).all() or y.nunique() < 2:
        return None
    return y.astype(int)


def calc_metrics(y_true, y_pred):
    return {
        "Precision": precision_score(y_true, y_pred, zero_division=0),
        "Recall": recall_score(y_true, y_pred, zero_division=0),
        "F1-score": f1_score(y_true, y_pred, zero_division=0),
    }


def confusion_table(y_true, y_pred):
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return pd.DataFrame(
        [[tn, fp], [fn, tp]],
        index=["Факт: обычная", "Факт: аномалия"],
        columns=["Найдена как обычная", "Найдена как аномалия"],
    )


def prepare_X(df, feature_cols=None, label_col="Class", use_log=True, extra=None):
    """Базовые признаки + временные (extra.time_col). Клиентские признаки сюда не входят:
    они требуют fit по обучающей части и добавляются позже, см. _add_customer_stats."""
    cols = feature_cols
    if extra is not None and extra.enabled and extra.customer_col:
        base = list(feature_cols) if feature_cols is not None else list(df.columns)
        cols = [c for c in base if c != extra.customer_col]  # идентификатор - не признак
    X = build_features(df, cols, label_col)
    X = add_features(X, "log" if use_log else "base")
    if extra is not None and extra.uses_time:
        X = pd.concat([X, time_features(df, extra)], axis=1)
    return X


def _add_customer_stats(df, extra, X_train, X_test):
    """Клиентские признаки: статистики считаются ТОЛЬКО по строкам X_train."""
    if extra is None or not extra.uses_customer_stats:
        return X_train, X_test
    train_rows = df.loc[X_train.index]
    stats = CustomerStats(extra.customer_col, extra.cat_cols).fit(train_rows)
    f_train = stats.transform(train_rows)
    f_test = stats.transform(df.loc[X_test.index])
    return (pd.concat([X_train, f_train], axis=1),
            pd.concat([X_test, f_test], axis=1))


def _explain(test, columns, rows, top=3):
    sub = test[rows]
    order = np.argsort(-np.abs(sub), axis=1)[:, :top]
    return [
        ", ".join(f"{columns[j]} ({row[j]:+.1f}σ)" for j in o)
        for row, o in zip(sub, order)
    ]

def top_fraction_labels(score, frac):
    """Помечает аномалиями долю frac записей с самым высоким Score."""
    k = max(1, int(round(len(score) * frac)))
    top = np.argsort(score)[::-1][:k]
    pred = np.zeros(len(score), dtype=int)
    pred[top] = 1
    return pred

def detect_anomalies(df, method, use_log=True, feature_cols=None,
                     label_col="Class", top_frac=None, params=None, extra=None):
    """params - параметры именно этого метода (например {"n_neighbors": 30}).
    extra - ExtraFeatures (временные и клиентские признаки) или None.
    Здесь модель видит весь файл, поэтому статистики клиента считаются по нему же."""
    X = prepare_X(df, feature_cols, label_col, use_log, extra)
    X, _ = _add_customer_stats(df, extra, X, X)
    train, test = clean_and_scale(X, X)
    pred, score = fit_predict_score(method, train, test, params=params)
    if top_frac is not None:
        pred = top_fraction_labels(score, top_frac)

    result = df.copy()  # метка остаётся в таблице, в признаки она не попадает
    result["Score"] = score
    result["Anomaly"] = pred
    result["Почему аномально"] = ""

    rows = np.flatnonzero(pred == 1)
    if len(rows):
        col = result.columns.get_loc("Почему аномально")
        result.iloc[rows, col] = _explain(test, list(X.columns), rows)
    return result


def _pr_curve(y_true, score):
    precision, recall, _ = precision_recall_curve(y_true, score)
    if len(precision) > MAX_CURVE_POINTS:
        idx = np.linspace(0, len(precision) - 1, MAX_CURVE_POINTS).astype(int)
        precision, recall = precision[idx], recall[idx]
    return pd.DataFrame({"Recall": recall, "Precision": precision})


def _top_k_metrics(y_true, score, frac=TOP_FRAC):
    y = np.asarray(y_true)
    k = max(1, int(len(y) * frac))
    top = np.argsort(score)[::-1][:k]
    hits = int(y[top].sum())
    return {
        "Precision@1%": hits / k,
        "Recall@1%": hits / max(1, int(y.sum())),
    }


def split_holdout(X, y, seed):
    """Разбиение 80/20 (со стратификацией, если классов достаточно). Проверочная часть
    при необходимости уменьшается до MAX_TEST записей. Возвращает X_train, X_test, y_test."""
    strat = y if y.value_counts().min() >= 2 else None
    X_tr, X_te, _, y_te = train_test_split(
        X, y, test_size=0.2, random_state=seed, stratify=strat
    )
    if len(X_te) > MAX_TEST:
        strat = y_te if y_te.value_counts().min() >= 2 else None
        X_te, _, y_te, _ = train_test_split(
            X_te, y_te, train_size=MAX_TEST, random_state=seed, stratify=strat
        )
    return X_tr, X_te, y_te


def evaluate_holdout(df, method, seed=42, use_log=True,
                     feature_cols=None, label_col="Class", params=None, extra=None):
    y = get_labels(df, label_col)
    if y is None:
        raise ValueError("Для оценки нужен столбец с меткой 0/1 (оба класса).")

    X = prepare_X(df, feature_cols, label_col, use_log, extra)
    X_tr, X_te, y_te = split_holdout(X, y, seed)
    X_tr, X_te = _add_customer_stats(df, extra, X_tr, X_te)  # fit только по X_tr
    train, test = clean_and_scale(X_tr, X_te)
    pred, score = fit_predict_score(method, train, test, seed, params=params)

    metrics = {
        **calc_metrics(y_te, pred),
        "Avg Precision": average_precision_score(y_te, score),
        "ROC-AUC": roc_auc_score(y_te, score),
        **_top_k_metrics(y_te, score),
        "Проверочных записей": len(y_te),
        "Найдено аномалий": int(pred.sum()),
    }
    return metrics, _pr_curve(y_te, score)


def compare_methods(df, seeds=SEEDS, use_log=True,
                    feature_cols=None, label_col="Class", params=None, extra=None):
    """extra - ExtraFeatures или None. params - словарь {название метода: {параметр: значение}}; для методов,
    которых в нём нет, используются значения по умолчанию."""
    params = params or {}
    extra_text = extra.describe() if extra is not None else "нет"
    y = get_labels(df, label_col)
    rows, curves = [], []
    for m in METHODS:
        mp = params.get(m)
        start = time.perf_counter()
        if y is not None:
            runs, curve = [], None
            for seed in seeds:
                metrics, c = evaluate_holdout(df, m, seed, use_log, feature_cols, label_col, mp, extra)
                runs.append(metrics)
                if curve is None:
                    curve = c  # PR-кривая берётся из первого запуска
            runs_df = pd.DataFrame(runs)
            row = {"Алгоритм": m, "Параметры": format_params(m, mp),
                   "Доп. признаки": extra_text, **runs_df[MEAN_COLS].mean().to_dict()}
            for c in STD_COLS:
                row[f"{c} ±"] = runs_df[c].std()
            row["Проверочных записей"] = int(runs_df["Проверочных записей"].iloc[0])
            row["Найдено аномалий"] = int(round(runs_df["Найдено аномалий"].mean()))
            row["Время (сек.)"] = round((time.perf_counter() - start) / len(seeds), 2)
            curves.append(curve.assign(Алгоритм=m))
        else:
            found = int(detect_anomalies(df, m, use_log, feature_cols, label_col,
                                         params=mp, extra=extra)["Anomaly"].sum())
            row = {"Алгоритм": m, "Параметры": format_params(m, mp),
                   "Доп. признаки": extra_text, "Найдено аномалий": found}
            row["Время (сек.)"] = round(time.perf_counter() - start, 2)
        rows.append(row)

    table = pd.DataFrame(rows)
    curves_df = pd.concat(curves, ignore_index=True) if curves else pd.DataFrame()
    baseline = float(y.mean()) if y is not None else None
    return table, curves_df, baseline


def save_comparison(table):
    RESULTS_DIR.mkdir(exist_ok=True)
    path = RESULTS_DIR / "comparison.csv"
    table.round(4).to_csv(path, index=False, encoding="utf-8-sig")
    return path