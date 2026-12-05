"""Дополнительные признаки: временные и клиентские (этап 3).

Временные признаки используют только прошлые записи и не «обучаются» на данных,
поэтому считаются сразу на всём файле, это не утечка.

Клиентские признаки опираются на статистики клиента (медиана суммы, обычные страна
и категория). Их нужно «обучить» только на обучающей части: класс CustomerStats
делает fit по обучающим строкам и transform для любых других, поэтому в режиме
сравнения информация из проверочной выборки в статистики не попадает.
"""
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .preprocessing import _to_datetime

MIN_HISTORY = 3                 # меньше записей в истории клиента - признак не считается
STD_FLOOR = 0.2                 # нижняя граница std (в логарифмах), чтобы z-score не взрывался
CUSTOMER_WINDOW = 24 * 3600     # окно для «операций клиента за сутки»
NIGHT_HOURS = 6                 # ночь: с 0:00 до 6:00

COL_INTERVAL = "Интервал от предыдущей операции (лог)"
COL_NIGHT = "Ночная операция"
COL_CUST_INTERVAL = "Клиент: интервал от его предыдущей операции (лог)"
COL_CUST_DEV = "Клиент: отклонение суммы от медианы"
COL_CUST_Z = "Клиент: z-score суммы"


def fmt_window(sec):
    sec = int(sec)
    if sec % 3600 == 0:
        return f"{sec // 3600} ч"
    if sec >= 60:
        return f"{round(sec / 60)} мин"
    return f"{sec} с"


def count_col(sec):
    return f"Операций за {fmt_window(sec)}"


def cust_count_col(sec):
    return f"Клиент: операций за {fmt_window(sec)}"


def cust_cat_col(col):
    return f"Клиент: обычность «{col}»"


@dataclass(frozen=True)
class ExtraFeatures:
    """Настройки дополнительных признаков. Ничего не включено - прежнее поведение.

    time_col        столбец времени (число секунд или дата) - включает временные признаки;
    customer_col    столбец клиента: временные признаки считаются и по клиенту,
                    а при customer_stats=True добавляются признаки по истории клиента;
    cat_cols        столбцы (страна, категория), для которых считается «обычность для клиента»;
    window_sec      окно для числа операций, в секундах (время должно быть в секундах).
    """
    time_col: str | None = None
    customer_col: str | None = None
    customer_stats: bool = False
    cat_cols: tuple = ()
    window_sec: int = 3600

    @property
    def uses_time(self):
        return self.time_col is not None

    @property
    def uses_customer_stats(self):
        return bool(self.customer_stats and self.customer_col is not None)

    @property
    def enabled(self):
        return self.uses_time or self.uses_customer_stats

    def describe(self):
        parts = []
        if self.uses_time:
            s = f"время «{self.time_col}», окно {fmt_window(self.window_sec)}"
            if self.customer_col is not None:
                s += ", в том числе по клиенту"
            parts.append(s)
        if self.uses_customer_stats:
            s = f"история клиента «{self.customer_col}»"
            if self.cat_cols:
                s += " + " + ", ".join(self.cat_cols)
            parts.append(s)
        return "; ".join(parts) if parts else "нет"


# ---------- Временные признаки ----------
def _to_seconds(s):
    """Время в секундах (float) и, если столбец был датой, сами даты."""
    if pd.api.types.is_numeric_dtype(s):
        return pd.to_numeric(s, errors="coerce").astype(float), None
    dt = _to_datetime(s)
    return (dt - dt.min()).dt.total_seconds(), dt


def _interval_and_count(t, groups, window):
    """Для каждой записи: интервал до предыдущей записи той же группы и число записей
    группы за последние window секунд (саму запись не считаем). Только прошлое."""
    n = len(t)
    if groups is None:
        groups = np.zeros(n, dtype=int)
    order = np.lexsort((t, groups))            # сначала по группе, внутри - по времени
    ts, gs = t[order], groups[order]
    starts = np.flatnonzero(np.r_[True, gs[1:] != gs[:-1]])
    ends = np.r_[starts[1:], n]

    interval = np.full(n, np.nan)
    count = np.zeros(n)
    for s, e in zip(starts, ends):
        seg = ts[s:e]
        interval[s + 1:e] = np.diff(seg)
        left = np.searchsorted(seg, seg - window, side="right")
        count[s:e] = np.arange(e - s) - left

    out_i, out_c = np.empty(n), np.empty(n)
    out_i[order], out_c[order] = interval, count
    return out_i, out_c


def time_features(df, extra):
    """Временные признаки. Порядок строк в df не важен: внутри всё сортируется по времени."""
    if extra is None or not extra.uses_time:
        return pd.DataFrame(index=df.index)
    if extra.time_col not in df.columns:
        raise ValueError(f"Нет столбца времени «{extra.time_col}».")

    sec, dt = _to_seconds(df[extra.time_col])
    valid = sec.notna().to_numpy()
    if not valid.any():
        raise ValueError(f"Не удалось разобрать столбец времени «{extra.time_col}».")
    t = sec.to_numpy(float)[valid]

    out = {}

    def put(name, values):
        col = np.full(len(df), np.nan)
        col[valid] = values
        out[name] = col

    interval, count = _interval_and_count(t, None, extra.window_sec)
    put(COL_INTERVAL, np.log1p(interval))
    put(count_col(extra.window_sec), count)

    if dt is not None:
        out[COL_NIGHT] = (dt.dt.hour < NIGHT_HOURS).astype(float).where(dt.notna()).to_numpy()

    if extra.customer_col is not None:
        if extra.customer_col not in df.columns:
            raise ValueError(f"Нет столбца клиента «{extra.customer_col}».")
        codes = pd.factorize(df[extra.customer_col])[0][valid]
        c_interval, c_count = _interval_and_count(t, codes, CUSTOMER_WINDOW)
        put(COL_CUST_INTERVAL, np.log1p(c_interval))
        put(cust_count_col(CUSTOMER_WINDOW), c_count)

    return pd.DataFrame(out, index=df.index)


# ---------- Клиентские признаки (требуют fit по обучающей части) ----------
def _log_amount(df):
    if "Amount" not in df.columns:
        raise ValueError("Для клиентских признаков нужен столбец Amount.")
    return np.log1p(pd.to_numeric(df["Amount"], errors="coerce").clip(lower=0))


class CustomerStats:
    """Статистики клиента, посчитанные по обучающим строкам.

    fit(train_df) запоминает историю клиентов, transform(df) считает признаки для
    любых строк по этой истории. Клиент без истории (нет в обучающей части или меньше
    MIN_HISTORY записей) даёт пропуск, он заполняется медианой при подготовке.
    """

    def __init__(self, customer_col, cat_cols=()):
        self.customer_col = customer_col
        self.cat_cols = tuple(cat_cols)

    def fit(self, df):
        keys = df[self.customer_col]
        la = _log_amount(df)
        g = la.groupby(keys)
        self.stats_ = pd.DataFrame({
            "n": g.count(), "median": g.median(), "mean": g.mean(), "std": g.std(ddof=0),
        })
        self.shares_ = {}
        for c in self.cat_cols:
            counts = df.groupby([keys, df[c]]).size()
            self.shares_[c] = counts / counts.groupby(level=0).transform("sum")
        return self

    def transform(self, df):
        keys = df[self.customer_col]
        la = _log_amount(df)
        has = keys.map(self.stats_["n"]) >= MIN_HISTORY      # NaN -> False
        med = keys.map(self.stats_["median"])
        mean = keys.map(self.stats_["mean"])
        std = keys.map(self.stats_["std"])

        out = {
            COL_CUST_DEV: (la - med).where(has),
            COL_CUST_Z: ((la - mean) / np.maximum(std, STD_FLOOR)).where(has),
        }
        for c in self.cat_cols:
            idx = pd.MultiIndex.from_arrays([keys, df[c]])
            share = self.shares_[c].reindex(idx).to_numpy()
            # значение, которого у клиента раньше не было, - это «обычность 0»
            out[cust_cat_col(c)] = pd.Series(
                np.where(np.isnan(share), 0.0, share), index=df.index).where(has)
        return pd.DataFrame(out, index=df.index)
