import numpy as np
import pandas as pd
import pytest

from src.comparison import (ENSEMBLE_ALL, MethodScores, collect_scores, combos_long, ensemble_name,
                            feature_profile, only_one_mask, only_one_records, overlap_analysis,
                            rank_average, run_method_comparison)
from src.evaluate import split_holdout
from src.models import METHODS


@pytest.fixture
def hand():
    """10 записей, три метода. При frac=0.3 каждый метод помечает 3 записи:
    A: {0,1,2}, B: {1,2,3}, C: {2,3,4}. Настоящие аномалии: {2,3}."""
    def sc(top):
        s = np.zeros(10)
        for rank, i in enumerate(top):
            s[i] = 10 - rank
        return s
    scores = pd.DataFrame({"A": sc([0, 1, 2]), "B": sc([1, 2, 3]), "C": sc([2, 3, 4])},
                          index=range(100, 110))
    y = pd.Series([0, 0, 1, 1, 0, 0, 0, 0, 0, 0], index=range(100, 110))
    test = np.random.default_rng(0).normal(size=(10, 4))
    return MethodScores(scores, y, test, ["f1", "f2", "f3", "f4"], 0, True)


@pytest.fixture
def sample():
    rng = np.random.default_rng(0)
    normal = pd.DataFrame({"Amount": rng.lognormal(4, 0.5, 400),
                           "Country": rng.choice(["RU", "KZ"], 400, p=[0.95, 0.05]),
                           "is_fraud": 0})
    out = pd.DataFrame({"Amount": rng.uniform(20000, 50000, 10), "Country": "CN", "is_fraud": 1})
    return pd.concat([normal, out], ignore_index=True)


def test_rank_average_hand():
    s = pd.DataFrame({"a": [1.0, 2.0, 3.0], "b": [3.0, 2.0, 1.0]})
    assert np.allclose(rank_average(s), [2 / 3, 2 / 3, 2 / 3])
    s2 = pd.DataFrame({"a": [1.0, 2.0, 30.0], "b": [100.0, 200.0, 3000.0]})   # разные шкалы
    r = rank_average(s2)
    assert r.idxmax() == 2 and r.is_monotonic_increasing
    assert np.allclose(rank_average(s2, ["a"]), rank_average(s2[["a"]]))


def test_ensemble_name():
    assert ensemble_name(METHODS) == ENSEMBLE_ALL
    assert "LOF" in ensemble_name(["LOF", "Z-score"]) and ensemble_name(["LOF"]) != ENSEMBLE_ALL


def test_overlap_hand_computed(hand):
    ov = overlap_analysis(hand, frac=0.3)
    f = ov["flags"]
    assert ov["k"] == 3
    assert set(f.index[f["A"]]) == {100, 101, 102}
    assert set(f.index[f["B"]]) == {101, 102, 103}
    assert set(f.index[f["C"]]) == {102, 103, 104}
    assert ov["pair_counts"].loc["A", "B"] == 2 and ov["pair_counts"].loc["A", "A"] == 3
    assert np.isclose(ov["pair_jaccard"].loc["A", "B"], 2 / 4)
    assert np.isclose(ov["pair_jaccard"].loc["A", "C"], 1 / 5)
    bc = ov["by_count"].set_index("Найдено методами")
    assert bc["Записей"].tolist() == [2, 2, 1]                 # по 1, 2 и 3 метода
    assert bc["Настоящих аномалий"].tolist() == [0, 1, 1]      # запись 103 (2 метода), 102 (3)
    combos = ov["combos"].set_index("Кто нашёл")
    assert combos.loc["A + B + C", "Записей"] == 1 and combos.loc["A + B + C", "Настоящих аномалий"] == 1
    assert combos.loc["B + C", "Записей"] == 1 and combos.loc["B + C", "Настоящих аномалий"] == 1
    assert combos["Записей"].sum() == 5                        # 5 разных записей помечено
    one = ov["only_one"].set_index("Алгоритм")
    assert one["Только он"].to_dict() == {"A": 1, "B": 0, "C": 1}
    assert one["Из них настоящих аномалий"].to_dict() == {"A": 0, "B": 0, "C": 0}


def test_overlap_without_labels(hand):
    hand.y = None
    ov = overlap_analysis(hand, frac=0.3)
    assert ov["by_count"]["Настоящих аномалий"].isna().all()
    assert "Доля настоящих" not in ov["by_count"].columns


def test_overlap_with_ensemble_column(hand):
    ov = overlap_analysis(hand, frac=0.3, include_ensemble=True)
    name = ensemble_name(["A", "B", "C"])          # не все настоящие методы - имя с перечнем
    assert name in ov["flags"].columns and ov["flags"].shape[1] == 4
    assert ov["flags"][name].sum() == 3


def test_only_one_records_and_profile(hand):
    df = pd.DataFrame({"Amount": np.arange(10.0)}, index=range(100, 110))
    ov = overlap_analysis(hand, frac=0.3)
    assert only_one_mask(ov["flags"], "A").sum() == 1
    rec = only_one_records(hand, ov, "A", df)
    assert list(rec.index) == [100]
    assert {"Score метода", "Главные отклонения", "Amount"} <= set(rec.columns)
    assert len(rec["Главные отклонения"].iloc[0].split(", ")) == 3
    prof = feature_profile(hand, ov, "A")
    assert len(prof) == 3 and (prof == 1.0).all()               # одна запись, три признака
    assert feature_profile(hand, ov, "B").empty                 # B ничего не нашёл «в одиночку»


def test_collect_scores_uses_holdout_split(sample):
    ms = collect_scores(sample, methods=["Z-score", "LOF"], feature_cols=["Amount", "Country"],
                        label_col="is_fraud", seed=3)
    y = sample["is_fraud"]
    _, X_te, y_te = split_holdout(sample[["Amount"]], y, 3)
    assert ms.holdout and list(ms.scores.index) == list(X_te.index)
    assert list(ms.y.index) == list(ms.scores.index) and ms.test.shape[0] == len(ms.scores)
    assert list(ms.scores.columns) == ["Z-score", "LOF"]


def test_collect_scores_without_label_uses_all_rows(sample):
    ms = collect_scores(sample, methods=["Z-score"], feature_cols=["Amount"], label_col=None)
    assert not ms.holdout and ms.y is None and len(ms.scores) == len(sample)


def test_run_method_comparison_table_and_verdict(sample):
    res = run_method_comparison(sample, seeds=[1, 2], feature_cols=["Amount", "Country"],
                                label_col="is_fraud")
    t = res["table"]
    assert list(t["Алгоритм"]) == [*METHODS, ENSEMBLE_ALL]
    assert {"Avg Precision", "ROC-AUC", "Recall@1%", "Avg Precision ±"} <= set(t.columns)
    assert t.loc[t["Алгоритм"] == ENSEMBLE_ALL, "Avg Precision"].iloc[0] > 0.5   # явные выбросы
    v = res["verdict"]
    assert v["n"] == 2 and 0 <= v["wins"] <= 2 and v["best_method"] in METHODS
    assert len(res["per_seed"]) == 2 * (len(METHODS) + 1)


def test_ensemble_subset_name_and_no_label(sample):
    res = run_method_comparison(sample, seeds=[1], feature_cols=["Amount", "Country"],
                                label_col="is_fraud", ensemble_methods=["Z-score", "Isolation Forest"])
    assert res["ens_name"] in set(res["table"]["Алгоритм"]) and res["ens_name"] != ENSEMBLE_ALL
    nolab = run_method_comparison(sample, seeds=[1], feature_cols=["Amount"], label_col=None)
    assert nolab["table"] is None and nolab["verdict"] is None and nolab["scores"].y is None


def test_combos_long_with_and_without_labels(hand):
    ov = overlap_analysis(hand, frac=0.3)
    long = combos_long(ov["combos"])
    assert list(long.columns) == ["Кто нашёл", "Тип", "Записей"]
    assert set(long["Тип"]) == {"Настоящие аномалии", "Остальные"}
    assert long["Записей"].sum() == ov["combos"]["Записей"].sum()
    real = long[long["Тип"] == "Настоящие аномалии"]["Записей"].sum()
    assert real == ov["combos"]["Настоящих аномалий"].sum()
    hand.y = None
    long0 = combos_long(overlap_analysis(hand, frac=0.3)["combos"])
    assert set(long0["Тип"]) == {"Найдено"} and long0["Записей"].sum() == 5