import pandas as pd
import streamlit as st

from src.analysis import run_analysis
from src.comparison import (feature_profile, only_one_records, overlap_analysis,
                            run_method_comparison, save_ensemble)
from src.evaluate import SEEDS, compare_methods, save_comparison
from src.export import to_xlsx
from src.features import ExtraFeatures
from src.models import DEFAULT_PARAMS, METHODS
from src.plots import (amount_chart, combos_chart, counts_chart, metrics_chart,
                       overlap_heatmap, pr_chart)

SHOW_ROWS = 200     # сколько аномалий показывать в таблице
EXPORT_MAX = 20000  # максимум строк в Excel-выгрузке (CSV выгружается целиком)
XLSX_MIME = "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"


# ---------- Показ результатов ----------
def show_quality(res):
    metrics = res["metrics"]
    if not metrics:
        st.info("Для оценки качества выберите в боковой панели столбец с меткой (значения 0 и 1).")
        return
    st.subheader("Оценка качества")
    st.caption("Метрики на всём файле (модель видела эти данные при обучении). "
               "Честную оценку смотрите в «Сравнить все алгоритмы».")
    c1, c2, c3 = st.columns(3)
    c1.metric("Precision", f"{metrics['Precision']:.4f}")
    c2.metric("Recall", f"{metrics['Recall']:.4f}")
    c3.metric("F1-score", f"{metrics['F1-score']:.4f}")
    if res.get("confusion") is not None:
        st.write("Матрица ошибок")
        st.dataframe(res["confusion"], width="stretch")


def show_anomalies_table(anomalies):
    st.subheader("Найденные аномалии")
    st.caption("Отсортированы по Score: чем выше, тем необычнее запись. Шкала Score у разных "
               "алгоритмов своя, сравнивать её между ними нельзя. В «Почему аномально» указаны "
               "три признака, сильнее всего отклонившихся от среднего (в стандартных отклонениях σ). "
               "Это приближённое объяснение, а не внутренняя логика модели.")
    if len(anomalies) > SHOW_ROWS:
        st.caption(f"Показаны первые {SHOW_ROWS} из {len(anomalies)} записей. "
                   "Полный список можно скачать ниже.")

    first = ["Score", "Почему аномально"]
    preferred = [c for c in ("ID", "Time", "Amount", "Country", "Merchant",
                             "Category", "Class", "is_fraud") if c in anomalies.columns]
    rest = [c for c in anomalies.columns if c not in first]
    brief = first + (preferred if preferred else rest[:6])

    show_all = st.toggle("Показать все столбцы", value=False,
                         help="Все признаки (например V1–V28) делают таблицу тяжёлой.")
    cols = first + rest if show_all else brief
    st.dataframe(anomalies[cols].head(SHOW_ROWS), width="stretch")


def show_downloads(res):
    anomalies = res["anomalies"]
    st.subheader("Скачать результаты")

    st.download_button(
        f"Скачать все найденные аномалии (CSV, {len(anomalies)} строк)",
        res["anomalies_csv"], file_name="anomalies.csv", mime="text/csv", key="dl_csv",
    )

    # Excel медленный: только по кнопке и с ограничением по строкам
    n_exp = min(len(anomalies), EXPORT_MAX)
    if len(anomalies) > EXPORT_MAX:
        st.caption(f"В Excel попадут первые {EXPORT_MAX} аномалий с самым высоким Score. "
                   "Полный список - в CSV.")
    if st.button(f"Подготовить Excel ({n_exp} строк)", key="prep_xlsx"):
        with st.spinner("Формирую Excel..."):
            res["anomalies_xlsx"] = to_xlsx(anomalies.head(EXPORT_MAX))
    if res.get("anomalies_xlsx"):
        st.download_button("Скачать Excel", res["anomalies_xlsx"],
                           file_name="anomalies.xlsx", mime=XLSX_MIME, key="dl_anomalies")


def show_single_result(res):
    anomalies, n_total = res["anomalies"], res["n_total"]

    st.success(f"Анализ завершён: {res['method']} (расчёт занял {res['seconds']:.1f} сек.)")
    st.caption(f"Параметры запуска: {res['params_text']}. "
               f"Дополнительные признаки: {res['extra_text']}.")
    if res.get("top_frac"):
        st.caption(f"Режим заданной доли: помечено {res['top_frac'] * 100:.1f}% записей "
                   "с самым высоким Score.")

    show_quality(res)

    c1, c2, c3 = st.columns(3)
    c1.metric("Всего транзакций", n_total)
    c2.metric("Найдено аномалий", len(anomalies))
    c3.metric("Доля аномалий", f"{len(anomalies) / n_total * 100:.2f}%")

    show_anomalies_table(anomalies)

    st.subheader("Визуализация")
    st.altair_chart(counts_chart(n_total, len(anomalies)), width="stretch")
    if res["amount_sample"] is not None:
        st.altair_chart(amount_chart(res["amount_sample"]), width="stretch")

    show_downloads(res)


def show_comparison(comp):
    table, curves, baseline = comp

    st.subheader("Сравнение алгоритмов")
    st.dataframe(table, width="stretch")
    st.caption("В столбцах «Параметры» и «Доп. признаки» указаны настройки, "
               "с которыми запускался каждый алгоритм.")

    if "F1-score ±" in table.columns:
        st.caption("Метрики усреднены по 5 запускам с разным разбиением данных, "
                   "столбцы со знаком ± показывают стандартное отклонение. "
                   "Precision@1% и Recall@1%: качество среди 1% транзакций "
                   "с самым высоким score.")

    st.download_button("Скачать таблицу сравнения (Excel)", to_xlsx(table.round(4)),
                       file_name="comparison.xlsx", mime=XLSX_MIME, key="dl_comparison")

    st.subheader("Время работы")
    st.bar_chart(table.set_index("Алгоритм")["Время (сек.)"])

    chart = metrics_chart(table)
    if chart is not None:
        st.altair_chart(chart, width="stretch")

    if not curves.empty:
        st.subheader("PR-кривая")
        st.caption(
            "Чем выше и правее кривая, тем лучше алгоритм ранжирует транзакции: "
            "самые подозрительные у него действительно чаще оказываются мошенническими. "
            "Пунктир показывает долю мошенничества в данных, то есть качество "
            "случайного угадывания. Avg Precision в таблице - площадь под кривой."
        )
        st.altair_chart(pr_chart(curves, baseline), width="stretch")


def show_ensemble(res):
    table, v = res["table"], res["verdict"]
    st.markdown("**Ансамбль и отдельные методы**")
    st.caption("Ансамбль: у каждого метода записи ранжируются по Score, затем ранги усредняются. "
               "Так методы с разными шкалами Score вносят одинаковый вклад. Метрики усреднены по "
               f"{len(SEEDS)} разбиениям, ± - стандартное отклонение. В ансамбль входят: "
               + ", ".join(res["ens_methods"]) + ".")
    st.dataframe(table.round(4), width="stretch")
    st.bar_chart(table.set_index("Алгоритм")["Avg Precision"])
    if v["mean_gap"] > 0:
        verdict = "лучше"
    else:
        verdict = "не лучше"
    st.info(f"По Avg Precision ансамбль {verdict} лучшего одиночного метода ({v['best_method']}): "
            f"{v['ensemble_ap']:.3f} против {v['best_ap']:.3f}. "
            f"В отдельных разбиениях ансамбль впереди в {v['wins']} из {v['n']}.")
    st.download_button("Скачать таблицу ансамбля (Excel)", to_xlsx(table.round(4)),
                       file_name="ensemble_comparison.xlsx", mime=XLSX_MIME, key="dl_ensemble")


def show_overlaps(res, df):
    ms = res["scores"]
    st.markdown("**Пересечения: кто какие записи нашёл**")
    if ms.holdout:
        st.caption(f"Считается на проверочной выборке одного разбиения ({len(ms.scores)} записей, "
                   f"seed={ms.seed}).")
    else:
        st.caption(f"Метки нет, поэтому считается на всём файле ({len(ms.scores)} записей).")

    c1, c2 = st.columns(2)
    pct = c1.slider("Доля записей, которые помечает каждый метод, %", 0.1, 10.0, 1.0, 0.1,
                    key="ov_frac",
                    help="Каждый метод помечает записи с самым высоким Score, поэтому списки "
                         "всех методов одной длины и их можно сравнивать.")
    incl = c2.checkbox("Добавить ансамбль как ещё один метод", value=False, key="ov_ens")
    ov = overlap_analysis(ms, pct / 100, include_ensemble=incl, ensemble_methods=res["ens_methods"])
    flags = ov["flags"]

    m1, m2, m3 = st.columns(3)
    m1.metric("Помечает каждый метод", ov["k"])
    m2.metric("Нашёл хотя бы один", int(flags.any(axis=1).sum()))
    m3.metric("Нашли все", int(flags.all(axis=1).sum()))

    h1, h2 = st.columns(2)
    h1.altair_chart(overlap_heatmap(ov["pair_jaccard"], ov["pair_counts"]), width="stretch")
    h2.altair_chart(combos_chart(ov["combos"]), width="stretch")

    st.write("Сколько методов нашло запись")
    st.dataframe(ov["by_count"], width="stretch")
    if ms.y is not None:
        st.caption("Чем больше методов согласны, тем выше доля настоящих аномалий: "
                   "согласие нескольких методов - хороший признак.")
    st.write("Все комбинации методов")
    st.dataframe(ov["combos"], width="stretch")

    st.markdown("**Записи, которые нашёл только один метод**")
    st.dataframe(ov["only_one"], width="stretch")
    method = st.selectbox("Показать записи, найденные только методом", list(flags.columns),
                          key="ov_method")
    prof = feature_profile(ms, ov, method)
    if prof.empty:
        st.info("Этот метод не нашёл ничего, чего не нашли бы другие.")
        return
    st.caption("Какие признаки чаще всего входят в тройку главных отклонений у этих записей "
               "(доля записей). Это показывает, в чём метод «видит» необычность.")
    st.bar_chart(prof.head(8))
    rec = only_one_records(ms, ov, method, df)
    first = ["Score метода", "Главные отклонения"]
    preferred = [c for c in ("ID", "Time", "Amount", "Country", "Merchant", "Category",
                             "Class", "is_fraud") if c in rec.columns]
    st.dataframe(rec[first + (preferred or [c for c in rec.columns if c not in first][:6])],
                 width="stretch")


def show_method_comparison(res, df):
    if res["table"] is not None:
        show_ensemble(res)
    else:
        st.info("Метки нет, поэтому качество ансамбля посчитать нельзя: показаны только пересечения.")
    show_overlaps(res, df)


# ---------- Боковая панель ----------
def sidebar_params():
    """Параметры всех алгоритмов: {название: {параметр: значение}}.

    Значения по умолчанию совпадают с DEFAULT_PARAMS, поэтому, пока ничего не
    тронуто, результаты те же, что в README.
    """
    d = DEFAULT_PARAMS
    params = {}
    with st.sidebar.expander("Параметры алгоритмов"):
        st.caption("«Запустить анализ» использует параметры выбранного алгоритма, "
                   "«Сравнить все алгоритмы» - параметры всех четырёх.")

        st.markdown("**Z-score**")
        params["Z-score"] = {"threshold": st.slider(
            "Порог |z|", 1.0, 6.0, d["Z-score"]["threshold"], 0.1,
            help="Запись аномальна, если хотя бы один признак отклоняется "
                 "от среднего больше чем на столько стандартных отклонений.")}

        st.markdown("**Isolation Forest**")
        n_trees = st.slider("Число деревьев", 50, 500,
                            d["Isolation Forest"]["n_estimators"], 50)
        auto = st.checkbox("contamination: автоматически", value=True,
                           help="Автоматически - порог по умолчанию из scikit-learn. "
                                "Иначе можно задать ожидаемую долю аномалий.")
        if auto:
            contamination = "auto"
        else:
            contamination = st.slider("Ожидаемая доля аномалий, %", 0.1, 20.0, 1.0, 0.1) / 100
        params["Isolation Forest"] = {"n_estimators": n_trees, "contamination": contamination}

        st.markdown("**LOF**")
        params["LOF"] = {"n_neighbors": st.slider(
            "Число соседей (n_neighbors)", 5, 100, d["LOF"]["n_neighbors"], 1,
            help="Больше соседей - сглаженнее оценка плотности, меньше - чувствительнее "
                 "к мелким локальным группам.")}

        st.markdown("**One-Class SVM**")
        params["One-Class SVM"] = {"nu": st.slider(
            "nu", 0.01, 0.5, d["One-Class SVM"]["nu"], 0.01,
            help="Верхняя граница доли записей, которые модель допускает считать выбросами.")}
    return params


def sidebar_settings():
    method = st.sidebar.selectbox("Выберите алгоритм", METHODS)
    use_log = st.sidebar.checkbox(
        "Логарифм суммы (log1p)", value=True,
        help="Суммы распределены асимметрично, логарифм делает их ближе к симметричным.")
    params = sidebar_params()
    budget_mode = st.sidebar.radio(
        "Сколько записей помечать",
        ["По умолчанию алгоритма", "Заданная доля"],
        help="По умолчанию каждый алгоритм сам решает, что считать аномалией, и помечает "
             "разное число записей. «Заданная доля» берёт записи с самым высоким Score: "
             "так все алгоритмы дают список одинаковой длины.")
    top_frac = None
    if budget_mode == "Заданная доля":
        pct = st.sidebar.slider("Доля помечаемых записей, %", 0.1, 10.0, 1.0, 0.1)
        top_frac = pct / 100
    return method, use_log, top_frac, params


def sidebar_columns(df):
    st.sidebar.subheader("Столбцы")
    all_cols = list(df.columns)
    label_options = ["— нет —"] + all_cols
    guess = next((c for c in all_cols
                  if c.lower() in ("class", "is_fraud", "fraud", "label", "anomaly", "target")), None)
    label_choice = st.sidebar.selectbox(
        "Столбец с меткой (необязательно)", label_options,
        index=label_options.index(guess) if guess else 0,
        help="Столбец, где 1 — аномалия, 0 — норма. Нужен только для подсчёта метрик, "
             "в признаки он не попадает.")
    label_col = None if label_choice == "— нет —" else label_choice

    candidates = [c for c in all_cols if c != label_col]
    default_feats = [c for c in candidates if not c.lower().endswith("id")]
    feature_cols = st.sidebar.multiselect(
        "Признаки для анализа", candidates, default=default_feats,
        key=f"features_{label_col}",
        help="Числа берутся как есть, даты превращаются в час и день недели, "
             "текстовые столбцы — в частоту встречаемости. Столбцы-идентификаторы лучше убрать.")
    return label_col, feature_cols


def sidebar_extra(df, label_col):
    """Временные и клиентские признаки. По умолчанию выключены: результаты как в README."""
    st.sidebar.subheader("Время и клиенты")
    cols = [c for c in df.columns if c != label_col]

    def guess(names):
        return next((c for c in cols if c.lower() in names), None)

    time_guess = guess(("time", "timestamp", "datetime", "date"))
    cust_guess = guess(("customerid", "customer_id", "customer", "clientid",
                        "client_id", "client", "userid", "user_id"))

    time_col, window_sec = None, 3600
    if st.sidebar.checkbox(
            "Временные признаки", value=False,
            help="Интервал от предыдущей операции, число операций за окно, ночная операция. "
                 "Если выбран столбец клиента - то же самое по клиенту. Используют только "
                 "прошлые записи."):
        time_col = st.sidebar.selectbox(
            "Столбец времени", cols, index=cols.index(time_guess) if time_guess else 0,
            help="Число секунд (как в Kaggle-датасете) или дата и время.")
        window_sec = 60 * st.sidebar.slider("Окно для числа операций, минут", 1, 1440, 60)

    options = ["— нет —"] + cols
    cust_choice = st.sidebar.selectbox(
        "Столбец клиента (необязательно)", options,
        index=options.index(cust_guess) if cust_guess else 0,
        help="Нужен для признаков «на клиента». В открытом Kaggle-датасете такого столбца нет.")
    customer_col = None if cust_choice == "— нет —" else cust_choice

    customer_stats, cat_cols = False, ()
    if customer_col is not None and "Amount" in df.columns:
        customer_stats = st.sidebar.checkbox(
            "Признаки по истории клиента", value=False,
            help="Отклонение суммы от обычных трат клиента, z-score суммы внутри клиента, "
                 "насколько страна и категория обычны для него. При сравнении алгоритмов "
                 "история считается только по обучающей части, при обычном анализе - по всему файлу.")
        if customer_stats:
            cands = [c for c in cols if c not in (customer_col, "Amount")]
            defaults = [c for c in cands if c.lower() in ("country", "category")]
            cat_cols = tuple(st.sidebar.multiselect(
                "Столбцы для «обычности» у клиента", cands, default=defaults,
                key=f"cust_cats_{customer_col}"))
    elif customer_col is not None:
        st.sidebar.caption("Для признаков по истории клиента нужен столбец Amount.")

    extra = ExtraFeatures(time_col=time_col, customer_col=customer_col,
                          customer_stats=customer_stats, cat_cols=cat_cols,
                          window_sec=window_sec)
    return extra if extra.enabled else None


# ---------- Загрузка файла ----------
def load_file():
    uploaded = st.file_uploader("Выберите CSV-файл с транзакциями", type=["csv"])
    if uploaded is None:
        st.session_state.clear()
        st.info("Загрузите CSV-файл, чтобы начать работу.")
        st.stop()

    if st.session_state.get("file_id") != uploaded.file_id:
        st.session_state.clear()
        try:
            with st.spinner("Читаю файл..."):
                st.session_state["df"] = pd.read_csv(uploaded)
            st.session_state["file_id"] = uploaded.file_id
        except Exception as e:
            st.error(f"Не удалось прочитать файл: {e}")
            st.stop()
    return st.session_state["df"]


# ---------- Страница ----------
st.set_page_config(page_title="Детектор аномалий", page_icon="🔎", layout="wide")
st.title("Детектор аномалий")
st.write("Обнаружение необычных транзакций статистическими методами и машинным обучением.")
st.divider()

method, use_log, top_frac, params = sidebar_settings()
df = load_file()
label_col, feature_cols = sidebar_columns(df)
extra = sidebar_extra(df, label_col)
if not feature_cols:
    st.warning("Выберите хотя бы один признак в боковой панели.")
    st.stop()

st.success("Файл успешно загружен!")
c1, c2 = st.columns(2)
c1.metric("Строк", len(df))
c2.metric("Столбцов", len(df.columns))
with st.expander("Показать первые 10 строк файла"):
    st.dataframe(df.head(10), width="stretch")

tab_one, tab_algos, tab_methods = st.tabs(
    ["Анализ", "Сравнение алгоритмов", "Методы друг с другом"])

# ---------- Вкладка 1: один алгоритм ----------
with tab_one:
    st.write(f"Запускает выбранный в боковой панели алгоритм (**{method}**) и показывает "
             "найденные аномалии с объяснением.")
    if st.button("Запустить анализ"):
        try:
            with st.spinner("Идёт анализ..."):
                st.session_state["single"] = run_analysis(
                    df, method, use_log, feature_cols, label_col, top_frac, params[method],
                    extra=extra)
        except Exception as e:
            st.error(f"Ошибка при анализе: {e}")
    if "single" in st.session_state:
        show_single_result(st.session_state["single"])

# ---------- Вкладка 2: сравнение алгоритмов по качеству ----------
with tab_algos:
    st.write("Запускает все четыре алгоритма на отложенной выборке (5 разбиений) и сравнивает "
             "качество и время работы. Нужен столбец с меткой 0/1; без него покажет только "
             "число найденных аномалий.")
    if st.button("Сравнить все алгоритмы"):
        try:
            with st.spinner("Сравниваю алгоритмы..."):
                comp = compare_methods(df, use_log=use_log, feature_cols=feature_cols,
                                       label_col=label_col, params=params, extra=extra)
                save_comparison(comp[0])
                st.session_state["comparison"] = comp
        except Exception as e:
            st.error(f"Ошибка при сравнении: {e}")
    if "comparison" in st.session_state:
        show_comparison(st.session_state["comparison"])

# ---------- Вкладка 3: методы друг с другом ----------
with tab_methods:
    st.write("Чем методы отличаются: какие записи находят сразу несколько методов, какие только "
             "один, и даёт ли выигрыш ансамбль. Все методы запускаются на одних и тех же данных.")
    ens_methods = st.multiselect("Методы в ансамбле", METHODS, default=METHODS)
    if st.button("Сравнить методы друг с другом"):
        if len(ens_methods) < 2:
            st.warning("Для ансамбля выберите хотя бы два метода.")
        else:
            try:
                with st.spinner("Запускаю все методы..."):
                    res = run_method_comparison(
                        df, METHODS, SEEDS, use_log, feature_cols, label_col, params, extra,
                        ensemble_methods=ens_methods)
                    if res["table"] is not None:
                        save_ensemble(res["table"])
                    st.session_state["methods_compare"] = res
            except Exception as e:
                st.error(f"Ошибка при сравнении методов: {e}")
    if "methods_compare" in st.session_state:
        show_method_comparison(st.session_state["methods_compare"], df)