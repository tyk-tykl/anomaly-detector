import numpy as np
from joblib import Parallel, delayed
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor
from sklearn.svm import OneClassSVM

MAX_TRAIN = 5000
SVM_TRAIN = 2500

# Значения по умолчанию совпадают с теми, на которых получены результаты в README.
DEFAULT_PARAMS = {
    "Z-score": {"threshold": 3.0},
    "Isolation Forest": {"n_estimators": 100, "contamination": "auto"},
    "LOF": {"n_neighbors": 20},
    "One-Class SVM": {"nu": 0.05},
}

PARAM_LABELS = {
    "threshold": "порог",
    "n_estimators": "деревьев",
    "contamination": "contamination",
    "n_neighbors": "n_neighbors",
    "nu": "nu",
}

MODELS = {
    "Isolation Forest": lambda seed, p: IsolationForest(
        n_estimators=p["n_estimators"], contamination=p["contamination"], random_state=seed),
    "LOF": lambda seed, p: LocalOutlierFactor(
        n_neighbors=p["n_neighbors"], novelty=True, n_jobs=-1),
    "One-Class SVM": lambda seed, p: OneClassSVM(
        kernel="rbf", gamma="scale", nu=p["nu"]),
}
METHODS = ["Z-score", *MODELS]


def _base_method(method):
    """Варианты Z-score из экспериментов используют параметры базового Z-score."""
    return "Z-score" if method.startswith("Z-score") else method


def resolve_params(method, params=None):
    """Параметры метода: значения по умолчанию + переданные пользователем.

    Неизвестные ключи игнорируются (в params можно передавать общий словарь),
    некорректные значения вызывают ValueError с понятным сообщением.
    """
    base = _base_method(method)
    if base not in DEFAULT_PARAMS:
        raise ValueError("Неизвестный алгоритм.")
    p = dict(DEFAULT_PARAMS[base])
    p.update({k: v for k, v in (params or {}).items() if k in p})

    if base == "Z-score":
        if not p["threshold"] > 0:
            raise ValueError("Порог Z-score должен быть больше 0.")
    elif base == "Isolation Forest":
        if int(p["n_estimators"]) < 1:
            raise ValueError("Число деревьев должно быть не меньше 1.")
        p["n_estimators"] = int(p["n_estimators"])
        c = p["contamination"]
        if c != "auto" and not 0 < c <= 0.5:
            raise ValueError("contamination должен быть «auto» или числом от 0 до 0.5.")
    elif base == "LOF":
        if int(p["n_neighbors"]) < 1:
            raise ValueError("n_neighbors должен быть не меньше 1.")
        p["n_neighbors"] = int(p["n_neighbors"])
    elif base == "One-Class SVM":
        if not 0 < p["nu"] <= 1:
            raise ValueError("nu должен быть в диапазоне (0; 1].")
    return p


def format_params(method, params=None):
    """Строка вида «n_neighbors=20» для показа в интерфейсе и таблицах."""
    p = resolve_params(method, params)
    return ", ".join(f"{PARAM_LABELS[k]}={v:g}" if isinstance(v, float) else f"{PARAM_LABELS[k]}={v}"
                     for k, v in p.items())


def _subsample(X, size=MAX_TRAIN, seed=42):
    if len(X) <= size:
        return X
    idx = np.random.RandomState(seed).choice(len(X), size, replace=False)
    return X[idx]


def _parallel(func, X, chunk=20000):
    parts = np.array_split(X, max(1, len(X) // chunk))
    results = Parallel(n_jobs=-1)(delayed(func)(p) for p in parts)
    return np.concatenate(results)


def fit_predict_score(method, train, test, seed=42, amount_idx=None, params=None):
    p = resolve_params(method, params)

    if method == "Z-score":
        score = np.abs(test).max(axis=1)
        return (score > p["threshold"]).astype(int), score

    if method == "Z-score (Amount)":
        if amount_idx is None:
            raise ValueError("Не найден столбец Amount.")
        score = np.abs(test[:, amount_idx])
        return (score > p["threshold"]).astype(int), score

    if method == "Z-score (робастный)":
        med = np.median(train, axis=0)
        mad = np.median(np.abs(train - med), axis=0)
        mad = np.where(mad == 0, 1e-9, mad)
        score = (np.abs(test - med) / (1.4826 * mad)).max(axis=1)
        return (score > p["threshold"]).astype(int), score

    if method not in MODELS:
        raise ValueError("Неизвестный алгоритм.")

    model = MODELS[method](seed, p)

    if method == "Isolation Forest":
        model.fit(train)
    elif method == "One-Class SVM":
        model.fit(_subsample(train, SVM_TRAIN, seed))
    else:
        model.fit(_subsample(train, MAX_TRAIN, seed))

    if method == "One-Class SVM":
        dec = _parallel(model.decision_function, test)
    else:
        dec = model.decision_function(test)

    return (dec < 0).astype(int), -dec


def fit_predict(method, train, test, params=None):
    return fit_predict_score(method, train, test, params=params)[0]