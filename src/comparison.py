"""Сравнение методов друг с другом: пересечения, ансамбль, записи «только одного метода».

Все методы запускаются на одной и той же проверочной выборке, поэтому их Score
относятся к одним и тем же записям. Шкалы Score у методов разные, сравнивать их
напрямую нельзя, поэтому везде используются либо «топ-N по Score каждого метода»,
либо ранги внутри метода.
"""
from collections import Counter
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from .evaluate import (RESULTS_DIR, SEEDS, TOP_FRAC, _add_customer_stats, _top_k_metrics,
                       get_labels, prepare_X, split_holdout, top_fraction_labels)
from .models import METHODS, fit_predict_score
from .preprocessing import clean_and_scale

ENSEMBLE_ALL = "Ансамбль (среднее рангов)"


@dataclass
class MethodScores:
    scores: pd.DataFrame      # строки - записи (индекс как в исходной таблице), столбцы - методы
    y: pd.Series | None       # метки тех же записей (None, если метки нет)
    test: np.ndarray          # масштабированные признаки тех же записей (для объяснений)
    columns: list             # названия признаков
    seed: int
    holdout: bool             # True: проверочная выборка, False: весь файл (метки нет)


def ensemble_name(methods):
    methods = list(methods)
    if set(methods) == set(METHODS):
        return ENSEMBLE_ALL
    return f"{ENSEMBLE_ALL}: {' + '.join(methods)}"


def collect_scores(df, methods=METHODS, use_log=True, feature_cols=None,
                   label_col="Class", params=None, extra=None, seed=42):
    """Score всех методов на одних и тех же записях.

    Есть метка: проверочная часть разбиения 80/20 (модели учатся на обучающей).
    Метки нет: весь файл, как при обычном анализе.
    """
    params = params or {}
    y = get_labels(df, label_col)
    X = prepare_X(df, feature_cols, label_col, use_log, extra)
    if y is None:
        X_tr, X_te, y_te = X, X, None
    else:
        X_tr, X_te, y_te = split_holdout(X, y, seed)
    X_tr, X_te = _add_customer_stats(df, extra, X_tr, X_te)
    train, test = clean_and_scale(X_tr, X_te)

    scores = pd.DataFrame(
        {m: fit_predict_score(m, train, test, seed, params=params.get(m))[1] for m in methods},
        index=X_te.index)
    return MethodScores(scores, y_te, test, list(X_te.columns), seed, y is not None)


# ---------- Ансамбль ----------
def rank_average(scores, methods=None):
    """Среднее процентных рангов Score. Ранг внутри метода: 1 - самая необычная запись.
    Так методы с разными шкалами Score вносят одинаковый вклад."""
    cols = list(methods) if methods is not None else list(scores.columns)
    return scores[cols].rank(pct=True).mean(axis=1)


def _metrics(y, score):
    return {"Avg Precision": average_precision_score(y, score),
            "ROC-AUC": roc_auc_score(y, score),
            **_top_k_metrics(y, score)}


def ensemble_verdict(per_seed, ens_name):
    """Выигрывает ли ансамбль у лучшего одиночного метода (по среднему Avg Precision)?"""
    ap = per_seed.pivot(index="seed", columns="Алгоритм", values="Avg Precision")
    singles = [c for c in ap.columns if c != ens_name]
    best = ap[singles].mean().idxmax()
    gap = ap[ens_name] - ap[best]
    return {"best_method": best, "best_ap": float(ap[best].mean()),
            "ensemble_ap": float(ap[ens_name].mean()),
            "mean_gap": float(gap.mean()), "wins": int((gap > 0).sum()), "n": int(len(gap))}


def run_method_comparison(df, methods=METHODS, seeds=SEEDS, use_log=True, feature_cols=None,
                          label_col="Class", params=None, extra=None, ensemble_methods=None):
    """Главный запуск. Возвращает словарь:
      scores    MethodScores первого разбиения (для пересечений);
      table     метрики методов и ансамбля (среднее по seeds), None если нет метки;
      per_seed  те же метрики по каждому разбиению;
      verdict   сравнение ансамбля с лучшим одиночным методом;
      ens_name  название ансамбля в таблице;
      ens_methods  методы, вошедшие в ансамбль.
    """
    ens_methods = list(ensemble_methods) if ensemble_methods else list(methods)
    ens_name = ensemble_name(ens_methods)
    y = get_labels(df, label_col)

    if y is None:  # без метки качество не считается, остаются только пересечения
        first = collect_scores(df, methods, use_log, feature_cols, label_col, params, extra, seeds[0])
        return {"scores": first, "table": None, "per_seed": None, "verdict": None,
                "ens_name": ens_name, "ens_methods": ens_methods}

    first, rows = None, []
    for seed in seeds:
        ms = collect_scores(df, methods, use_log, feature_cols, label_col, params, extra, seed)
        first = first or ms
        ens = rank_average(ms.scores, ens_methods)
        for name, sc in [*ms.scores.items(), (ens_name, ens)]:
            rows.append({"seed": seed, "Алгоритм": name, **_metrics(ms.y, sc)})
    per_seed = pd.DataFrame(rows)

    order = [*methods, ens_name]
    g = per_seed.drop(columns="seed").groupby("Алгоритм")
    mean, std = g.mean(), g.std()
    table = mean.copy()
    for c in ("Avg Precision", "ROC-AUC", "Recall@1%"):
        table[f"{c} ±"] = std[c]
    table = table.loc[order].reset_index()
    return {"scores": first, "table": table, "per_seed": per_seed,
            "verdict": ensemble_verdict(per_seed, ens_name), "ens_name": ens_name,
            "ens_methods": ens_methods}


def save_ensemble(table):
    RESULTS_DIR.mkdir(exist_ok=True)
    path = RESULTS_DIR / "ensemble_comparison.csv"
    table.round(4).to_csv(path, index=False, encoding="utf-8-sig")
    return path


# ---------- Пересечения ----------
def overlap_analysis(ms, frac=TOP_FRAC, include_ensemble=False, ensemble_methods=None):
    """Какие записи нашли какие методы, если каждый метод помечает долю frac записей
    с самым высоким Score (так списки всех методов одной длины).

    Возвращает словарь: flags, k, pair_jaccard, pair_counts, by_count, combos, only_one.
    Если задан y, в таблицах есть число настоящих аномалий среди найденных.
    """
    scores = ms.scores.copy()
    if include_ensemble:
        scores[ensemble_name(ensemble_methods or ms.scores.columns)] = rank_average(
            ms.scores, ensemble_methods)
    methods = list(scores.columns)
    flags = pd.DataFrame(
        {m: top_fraction_labels(scores[m].to_numpy(), frac).astype(bool) for m in methods},
        index=scores.index)
    k = int(flags.iloc[:, 0].sum())
    y = ms.y

    inter = flags.T.astype(int) @ flags.astype(int)
    union = pd.DataFrame(
        {b: {a: int((flags[a] | flags[b]).sum()) for a in methods} for b in methods})
    jaccard = inter / union
    n_found = flags.sum(axis=1)
    true = y.reindex(flags.index).astype(bool) if y is not None else None

    def true_in(mask):
        return int(true[mask].sum()) if true is not None else None

    by_count = pd.DataFrame([
        {"Найдено методами": c, "Записей": int((n_found == c).sum()),
         "Настоящих аномалий": true_in(n_found == c)}
        for c in range(1, len(methods) + 1)])

    # комбинации: каждая запись кодируется числом (бит на метод), затем группировка
    code = sum(flags[m].to_numpy().astype(int) << i for i, m in enumerate(methods))
    tmp = pd.DataFrame({"code": code, "true": true.to_numpy() if true is not None else 0})
    grouped = tmp[tmp["code"] > 0].groupby("code")["true"].agg(["size", "sum"])
    combos = pd.DataFrame([
        {"Кто нашёл": " + ".join(m for i, m in enumerate(methods) if c >> i & 1),
         "Методов": bin(c).count("1"), "Записей": int(r["size"]),
         "Настоящих аномалий": int(r["sum"]) if true is not None else None}
        for c, r in grouped.iterrows()
    ]).sort_values(["Записей", "Методов"], ascending=[False, False], ignore_index=True)

    only_one = pd.DataFrame([
        {"Алгоритм": m, "Только он": int((flags[m] & (n_found == 1)).sum()),
         "Из них настоящих аномалий": true_in(flags[m] & (n_found == 1)),
         "Всего нашёл": int(flags[m].sum())}
        for m in methods])

    if true is not None:
        for t in (by_count, combos, only_one):
            col = next(c for c in t.columns if "аномал" in c)
            tot = next(c for c in t.columns if c in ("Записей", "Только он"))
            t["Доля настоящих"] = (t[col] / t[tot].where(t[tot] > 0)).round(3)

    return {"scores": scores, "flags": flags, "k": k, "pair_jaccard": jaccard,
            "pair_counts": inter, "by_count": by_count, "combos": combos, "only_one": only_one}


def combos_long(combos, top=12):
    """Данные для столбчатой диаграммы комбинаций: строки (Кто нашёл, Тип, Записей).
    С метками делится на «Настоящие аномалии» и «Остальные», без меток - один тип."""
    d = combos.head(top)
    if d["Настоящих аномалий"].notna().all():
        real = d["Настоящих аномалий"].astype(int)
        parts = [("Настоящие аномалии", real), ("Остальные", d["Записей"] - real)]
    else:
        parts = [("Найдено", d["Записей"])]
    return pd.concat([
        pd.DataFrame({"Кто нашёл": d["Кто нашёл"].to_numpy(), "Тип": name,
                      "Записей": vals.to_numpy()})
        for name, vals in parts], ignore_index=True)


# ---------- Записи, найденные только одним методом ----------
def _top_feature_names(test, columns, rows, top=3):
    order = np.argsort(-np.abs(test[rows]), axis=1)[:, :top]
    return [[columns[j] for j in o] for o in order]


def only_one_mask(flags, method):
    return flags[method] & (flags.sum(axis=1) == 1)


def only_one_records(ms, ov, method, df, n=100):
    """Записи, которые нашёл только method: исходные поля, Score метода, ранг и
    три признака с наибольшим отклонением. Сначала самые необычные для этого метода."""
    mask = only_one_mask(ov["flags"], method)
    ids = ov["scores"].index[mask.to_numpy()]
    sc = ov["scores"].loc[ids, method].sort_values(ascending=False).head(n)
    pos = ms.scores.index.get_indexer(sc.index)
    names = _top_feature_names(ms.test, ms.columns, pos)
    out = df.loc[sc.index].copy()
    out.insert(0, "Score метода", sc.to_numpy())
    out.insert(1, "Главные отклонения", [", ".join(x) for x in names])
    return out


def feature_profile(ms, ov, method, top=3):
    """Как часто каждый признак входит в тройку главных отклонений у записей,
    найденных только этим методом. Доля записей, от большей к меньшей."""
    mask = only_one_mask(ov["flags"], method)
    pos = ms.scores.index.get_indexer(ov["scores"].index[mask.to_numpy()])
    if len(pos) == 0:
        return pd.Series(dtype=float, name="Доля записей")
    cnt = Counter(f for names in _top_feature_names(ms.test, ms.columns, pos, top) for f in names)
    return pd.Series({f: c / len(pos) for f, c in cnt.most_common()}, name="Доля записей")