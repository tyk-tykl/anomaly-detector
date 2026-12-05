import numpy as np
import pandas as pd
import pytest

import src.features as F
from src.analysis import run_analysis
from src.evaluate import compare_methods, evaluate_holdout, prepare_X
from src.features import (COL_CUST_DEV, COL_CUST_INTERVAL, COL_CUST_Z, COL_INTERVAL,
                          COL_NIGHT, CustomerStats, ExtraFeatures, count_col,
                          cust_cat_col, cust_count_col, time_features)
from src.models import METHODS
from sklearn.model_selection import train_test_split


@pytest.fixture
def tx():
    """20 клиентов по 15 обычных операций + 12 подозрительных (крупно, ночью, чужая страна)."""
    rng = np.random.default_rng(5)
    n = 300
    cust = np.repeat(np.arange(1, 21), 15)
    base = rng.normal(4.0, 0.4, 20)
    normal = pd.DataFrame({
        "Time": (pd.Timestamp("2026-01-01") + pd.to_timedelta(
            rng.integers(0, 10 * 24 * 3600, n), unit="s")).strftime("%Y-%m-%d %H:%M:%S"),
        "Amount": np.exp(rng.normal(base[cust - 1], 0.3)).round(2),
        "Country": rng.choice(["RU", "KZ"], n, p=[0.95, 0.05]),
        "Category": rng.choice(["a", "b", "c"], n),
        "CustomerID": cust, "is_fraud": 0,
    })
    bad = pd.DataFrame({
        "Time": ["2026-01-05 03:00:00"] * 12,
        "Amount": rng.uniform(3000, 9000, 12).round(2),
        "Country": "CN", "Category": "z",
        "CustomerID": rng.integers(1, 21, 12), "is_fraud": 1,
    })
    return pd.concat([normal, bad], ignore_index=True)


FULL = ExtraFeatures(time_col="Time", customer_col="CustomerID", customer_stats=True,
                     cat_cols=("Country", "Category"))
COLS = ["Time", "Amount", "Country", "Category"]


# ---------- временные признаки ----------
def test_time_features_hand_computed():
    df = pd.DataFrame({"Time": [0, 10, 20, 4000, 4010]})
    X = time_features(df, ExtraFeatures(time_col="Time", window_sec=100))
    assert np.allclose(X[COL_INTERVAL].to_numpy(),
                       np.log1p([np.nan, 10, 10, 3980, 10]), equal_nan=True)
    assert X[count_col(100)].tolist() == [0, 1, 2, 0, 1]
    assert COL_NIGHT not in X.columns                  # для секунд час суток неизвестен


def test_time_features_order_independent():
    df = pd.DataFrame({"Time": [0, 10, 20, 4000, 4010]})
    shuffled = df.sample(frac=1, random_state=1)
    a = time_features(df, ExtraFeatures(time_col="Time", window_sec=100))
    b = time_features(shuffled, ExtraFeatures(time_col="Time", window_sec=100)).loc[df.index]
    assert np.allclose(a.to_numpy(), b.to_numpy(), equal_nan=True)


def test_time_features_per_customer():
    df = pd.DataFrame({"Time": [0, 5, 10, 20, 30], "C": ["a", "b", "a", "b", "a"]})
    X = time_features(df, ExtraFeatures(time_col="Time", customer_col="C"))
    assert np.allclose(X[COL_CUST_INTERVAL].to_numpy(),
                       np.log1p([np.nan, np.nan, 10, 15, 20]), equal_nan=True)
    assert X[cust_count_col(86400)].tolist() == [0, 0, 1, 1, 2]


def test_time_features_datetime_has_night_flag():
    df = pd.DataFrame({"Time": ["2026-01-01 03:00:00", "2026-01-01 12:00:00", "oops"]})
    X = time_features(df, ExtraFeatures(time_col="Time"))
    assert X[COL_NIGHT].iloc[:2].tolist() == [1.0, 0.0]
    assert np.isnan(X[COL_NIGHT].iloc[2]) and np.isnan(X[COL_INTERVAL].iloc[2])


def test_time_features_bad_column():
    df = pd.DataFrame({"Time": ["a", "b"]})
    with pytest.raises(ValueError):
        time_features(df, ExtraFeatures(time_col="Time"))
    with pytest.raises(ValueError):
        time_features(df, ExtraFeatures(time_col="нет_такого"))


# ---------- клиентские признаки ----------
def _hist():
    return pd.DataFrame({
        "C": ["A"] * 4 + ["B"] * 2,
        "Amount": [np.e - 1, np.e - 1, np.e - 1, np.exp(3) - 1, 10, 10],  # логарифмы: 1,1,1,3
        "Country": ["RU", "RU", "RU", "KZ", "RU", "RU"],
    })


def test_customer_stats_hand_computed():
    h = _hist()
    st = CustomerStats("C", ("Country",)).fit(h)
    new = pd.DataFrame({"C": ["A", "A", "B", "Z"], "Amount": [np.e - 1, np.exp(5) - 1, 10, 10],
                        "Country": ["RU", "CN", "RU", "RU"]})
    X = st.transform(new)
    # у A: логарифмы 1,1,1,3 -> медиана 1, среднее 1.5, std (ddof=0) = sqrt(0.75)
    assert np.isclose(X[COL_CUST_DEV].iloc[0], 0.0)
    assert np.isclose(X[COL_CUST_DEV].iloc[1], 4.0)
    assert np.isclose(X[COL_CUST_Z].iloc[0], (1 - 1.5) / np.sqrt(0.75))
    assert np.isclose(X[cust_cat_col("Country")].iloc[0], 0.75)   # RU у A: 3 из 4
    assert X[cust_cat_col("Country")].iloc[1] == 0.0              # CN у A не было
    # у B всего 2 записи (< MIN_HISTORY), клиент Z вообще не известен
    assert X.iloc[2:].isna().all().all()


def test_customer_stats_nan_keys_do_not_crash():
    h = _hist()
    st = CustomerStats("C", ("Country",)).fit(h)
    new = pd.DataFrame({"C": [np.nan, "A"], "Amount": [5.0, 5.0], "Country": ["RU", np.nan]})
    X = st.transform(new)
    assert X.iloc[0].isna().all()
    assert X[cust_cat_col("Country")].iloc[1] == 0.0


def test_stats_depend_only_on_fit_rows():
    h = _hist()
    st = CustomerStats("C").fit(h.iloc[:4])
    a = st.transform(h.iloc[4:])
    h2 = h.copy(); h2.loc[4:, "Amount"] = 1e6          # меняем «проверочные» строки
    b = CustomerStats("C").fit(h2.iloc[:4]).transform(h.iloc[4:])
    assert a.equals(b)


def test_holdout_fits_customer_stats_on_train_only(tx):
    """Утечка: при сравнении статистики клиента не должны видеть проверочные строки."""
    seen = []
    orig = F.CustomerStats.fit

    def spy(self, d):
        seen.append(set(d.index))
        return orig(self, d)

    F.CustomerStats.fit = spy
    try:
        evaluate_holdout(tx, "Z-score", seed=3, feature_cols=COLS, label_col="is_fraud", extra=FULL)
    finally:
        F.CustomerStats.fit = orig
    train_idx, test_idx = train_test_split(tx.index, test_size=0.2, random_state=3,
                                           stratify=tx["is_fraud"])
    assert len(seen) == 1
    assert seen[0] == set(train_idx)
    assert seen[0].isdisjoint(set(test_idx))


# ---------- интеграция ----------
def test_prepare_X_adds_time_and_drops_customer_id(tx):
    X = prepare_X(tx, COLS + ["CustomerID"], "is_fraud", True, FULL)
    assert "CustomerID" not in X.columns
    assert {COL_INTERVAL, COL_NIGHT, count_col(3600), COL_CUST_INTERVAL} <= set(X.columns)
    assert COL_CUST_DEV not in X.columns               # клиентские - позже, после split


def test_disabled_extra_changes_nothing(tx):
    a = run_analysis(tx, "Isolation Forest", True, COLS, "is_fraud")
    b = run_analysis(tx, "Isolation Forest", True, COLS, "is_fraud", extra=ExtraFeatures())
    assert np.allclose(a["anomalies"]["Score"], b["anomalies"]["Score"])
    assert b["extra_text"] == "нет"


@pytest.mark.parametrize("method", METHODS)
def test_run_analysis_with_extra_features(tx, method):
    res = run_analysis(tx, method, True, COLS, "is_fraud", extra=FULL)
    assert res["n_total"] == len(tx)
    assert "CustomerID" in res["extra_text"] and "Time" in res["extra_text"]


def test_explanation_can_name_customer_feature(tx):
    res = run_analysis(tx, "Z-score", True, COLS, "is_fraud", extra=FULL)
    assert res["anomalies"]["Почему аномально"].str.contains("Клиент:").any()


def test_compare_methods_reports_extra(tx):
    table, _, _ = compare_methods(tx, seeds=[1], feature_cols=COLS, label_col="is_fraud", extra=FULL)
    assert table["Доп. признаки"].eq(FULL.describe()).all()
    table0, _, _ = compare_methods(tx, seeds=[1], feature_cols=COLS, label_col="is_fraud")
    assert table0["Доп. признаки"].eq("нет").all()
