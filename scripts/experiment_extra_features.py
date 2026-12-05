"""Эффект временных и клиентских признаков на демонстрационном файле.

Запуск (из любой папки):  python scripts/experiment_extra_features.py
Сначала создайте демо-файл:  python scripts/make_demo.py
Результат: results/experiment_extra_features.csv
"""
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.evaluate import compare_methods
from src.features import ExtraFeatures

df = pd.read_csv(ROOT / "data" / "demo" / "transactions_demo.csv")
FEATURES = ["Time", "Amount", "Country", "Merchant", "Category"]

time_only = ExtraFeatures(time_col="Time", window_sec=3600)
customer_only = ExtraFeatures(customer_col="CustomerID", customer_stats=True,
                              cat_cols=("Country", "Category"))
both = ExtraFeatures(time_col="Time", customer_col="CustomerID", customer_stats=True,
                     cat_cols=("Country", "Category"), window_sec=3600)

CONFIGS = [
    ("без доп. признаков", None),
    ("+ временные", time_only),
    ("+ клиентские", customer_only),
    ("+ временные и клиентские", both),
]

rows = []
for name, extra in CONFIGS:
    table, _, _ = compare_methods(df, feature_cols=FEATURES, label_col="is_fraud", extra=extra)
    for _, r in table.iterrows():
        rows.append({
            "Набор признаков": name, "Алгоритм": r["Алгоритм"],
            "Avg Precision": r["Avg Precision"], "Avg Precision ±": r["Avg Precision ±"],
            "Recall@1%": r["Recall@1%"], "Recall@1% ±": r["Recall@1% ±"],
            "ROC-AUC": r["ROC-AUC"],
        })
    print(f"готово: {name}")

out = pd.DataFrame(rows).round(4)
(ROOT / "results").mkdir(exist_ok=True)
out.to_csv(ROOT / "results" / "experiment_extra_features.csv", index=False, encoding="utf-8-sig")
print(out.pivot(index="Алгоритм", columns="Набор признаков", values="Avg Precision").round(3))
print()
print(out.pivot(index="Алгоритм", columns="Набор признаков", values="Recall@1%").round(3))
