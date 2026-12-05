import numpy as np
import pandas as pd
import pytest

from src.analysis import run_analysis
from src.evaluate import compare_methods, get_labels, top_fraction_labels
from src.export import to_csv
from src.models import (DEFAULT_PARAMS, METHODS, MODELS, fit_predict_score,
                        format_params, resolve_params)
from src.preprocessing import build_features


@pytest.fixture
def df():
    """Небольшая синтетика: 400 обычных записей и 10 явных выбросов."""
    rng = np.random.default_rng(0)
    normal = pd.DataFrame({
        "Amount": rng.lognormal(4, 0.5, 400),
        "Country": rng.choice(["RU", "KZ"], 400, p=[0.95, 0.05]),
        "Time": pd.date_range("2026-01-01", periods=400, freq="h").astype(str),
        "is_fraud": 0,
    })
    outliers = pd.DataFrame({
        "Amount": rng.uniform(20000, 50000, 10),
        "Country": "CN",
        "Time": pd.date_range("2026-02-01 03:00", periods=10, freq="h").astype(str),
        "is_fraud": 1,
    })
    return pd.concat([normal, outliers], ignore_index=True)


@pytest.fixture
def data():
    """Числовая матрица для прямых проверок моделей."""
    rng = np.random.default_rng(1)
    X = rng.normal(size=(300, 3))
    X[:5] += 6  # несколько выбросов
    return X


def test_top_fraction_labels_counts():
    score = np.arange(100, dtype=float)
    pred = top_fraction_labels(score, 0.05)
    assert pred.sum() == 5
    assert set(np.flatnonzero(pred)) == {95, 96, 97, 98, 99}


def test_top_fraction_labels_at_least_one():
    assert top_fraction_labels(np.array([1.0, 2.0, 3.0]), 0.0001).sum() == 1


def test_get_labels_validation(df):
    assert get_labels(df, "is_fraud") is not None
    assert get_labels(df, "Amount") is None        # не 0/1
    assert get_labels(df, None) is None            # метка не выбрана
    assert get_labels(df, "нет_такого") is None


def test_build_features_excludes_label_and_encodes(df):
    X = build_features(df, ["Amount", "Country", "Time", "is_fraud"], label_col="is_fraud")
    assert "is_fraud" not in X.columns
    assert {"Amount", "Country: частота", "Time: час", "Time: день недели"} <= set(X.columns)
    assert X["Country: частота"].between(0, 1).all()


@pytest.mark.parametrize("method", METHODS)
def test_run_analysis_structure(df, method):
    res = run_analysis(df, method, True, ["Amount", "Country", "Time"], "is_fraud")
    assert res["n_total"] == len(df)
    assert res["anomalies"]["Anomaly"].eq(1).all()
    assert res["anomalies"]["Score"].is_monotonic_decreasing
    assert set(res["metrics"]) == {"Precision", "Recall", "F1-score"}
    assert res["anomalies_xlsx"] is None           # Excel по кнопке, не при анализе
    assert isinstance(res["anomalies_csv"], bytes)


def test_run_analysis_finds_obvious_outliers(df):
    res = run_analysis(df, "Isolation Forest", True, ["Amount", "Country"], "is_fraud")
    assert res["metrics"]["Recall"] > 0.8


def test_run_analysis_top_frac_exact_count(df):
    res = run_analysis(df, "Z-score", True, ["Amount"], "is_fraud", top_frac=0.05)
    assert len(res["anomalies"]) == round(len(df) * 0.05)


def test_run_analysis_without_label(df):
    res = run_analysis(df, "Z-score", True, ["Amount"], None)
    assert res["metrics"] is None and res["confusion"] is None


def test_to_csv_roundtrip(df):
    raw = to_csv(df.head(3))
    assert raw.startswith(b"\xef\xbb\xbf")         # BOM для Excel


# ---------- Параметры алгоритмов (этап 2) ----------
def test_defaults_match_previous_hardcoded_values():
    assert DEFAULT_PARAMS["Z-score"] == {"threshold": 3.0}
    assert DEFAULT_PARAMS["LOF"] == {"n_neighbors": 20}
    assert DEFAULT_PARAMS["One-Class SVM"] == {"nu": 0.05}
    assert DEFAULT_PARAMS["Isolation Forest"] == {"n_estimators": 100, "contamination": "auto"}


@pytest.mark.parametrize("method", METHODS)
def test_explicit_defaults_reproduce_implicit(data, method):
    """Явно переданные значения по умолчанию дают тот же результат, что params=None."""
    p0, s0 = fit_predict_score(method, data, data, seed=7)
    p1, s1 = fit_predict_score(method, data, data, seed=7,
                               params=DEFAULT_PARAMS[method])
    assert np.array_equal(p0, p1) and np.allclose(s0, s1)


def test_zscore_threshold_changes_flags(data):
    few, _ = fit_predict_score("Z-score", data, data, params={"threshold": 5})
    many, _ = fit_predict_score("Z-score", data, data, params={"threshold": 1.5})
    assert few.sum() < many.sum()


def test_params_reach_models():
    p = resolve_params("Isolation Forest", {"n_estimators": 50, "contamination": 0.02})
    m = MODELS["Isolation Forest"](0, p)
    assert m.n_estimators == 50 and m.contamination == 0.02
    assert MODELS["LOF"](0, resolve_params("LOF", {"n_neighbors": 35})).n_neighbors == 35
    assert MODELS["One-Class SVM"](0, resolve_params("One-Class SVM", {"nu": 0.2})).nu == 0.2


def test_lof_n_neighbors_changes_score(data):
    _, s1 = fit_predict_score("LOF", data, data, params={"n_neighbors": 5})
    _, s2 = fit_predict_score("LOF", data, data, params={"n_neighbors": 50})
    assert not np.allclose(s1, s2)


def test_svm_nu_changes_flagged_share(data):
    low, _ = fit_predict_score("One-Class SVM", data, data, params={"nu": 0.02})
    high, _ = fit_predict_score("One-Class SVM", data, data, params={"nu": 0.3})
    assert high.sum() > low.sum()


def test_isolation_forest_contamination_changes_flagged_share(data):
    low, _ = fit_predict_score("Isolation Forest", data, data, params={"contamination": 0.01})
    high, _ = fit_predict_score("Isolation Forest", data, data, params={"contamination": 0.2})
    assert high.sum() > low.sum()


def test_unknown_params_ignored_and_invalid_rejected():
    assert resolve_params("LOF", {"nu": 0.5}) == {"n_neighbors": 20}
    for method, bad in [("Z-score", {"threshold": 0}),
                        ("Isolation Forest", {"contamination": 0.9}),
                        ("Isolation Forest", {"n_estimators": 0}),
                        ("LOF", {"n_neighbors": 0}),
                        ("One-Class SVM", {"nu": 0}),
                        ("One-Class SVM", {"nu": 1.5})]:
        with pytest.raises(ValueError):
            resolve_params(method, bad)


def test_format_params():
    assert format_params("LOF") == "n_neighbors=20"
    assert format_params("Z-score", {"threshold": 2.5}) == "порог=2.5"


def test_run_analysis_reports_params(df):
    res = run_analysis(df, "LOF", True, ["Amount", "Country"], "is_fraud",
                       params={"n_neighbors": 10})
    assert res["params"] == {"n_neighbors": 10}
    assert res["params_text"] == "n_neighbors=10"


def test_run_analysis_invalid_params_fail_fast(df):
    with pytest.raises(ValueError):
        run_analysis(df, "One-Class SVM", True, ["Amount"], "is_fraud", params={"nu": 5})


def test_run_analysis_zscore_threshold(df):
    res = run_analysis(df, "Z-score", True, ["Amount"], "is_fraud", params={"threshold": 50})
    assert len(res["anomalies"]) == 0


def test_compare_methods_shows_params(df):
    table, _, _ = compare_methods(
        df, seeds=[1], feature_cols=["Amount", "Country"], label_col="is_fraud",
        params={"LOF": {"n_neighbors": 10}, "Z-score": {"threshold": 2.5}})
    got = dict(zip(table["Алгоритм"], table["Параметры"]))
    assert got["LOF"] == "n_neighbors=10"
    assert got["Z-score"] == "порог=2.5"
    assert got["One-Class SVM"] == "nu=0.05"       # по умолчанию