import numpy as np
import pandas as pd
import pytest

from src.analysis import run_analysis
from src.evaluate import get_labels, top_fraction_labels
from src.export import to_csv
from src.models import METHODS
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