import pandas as pd
import streamlit as st

from portfolio import (
    DE_MAXITER, DE_POPSIZE, DE_RECOMBINATION, TICKERS, annual_stats, equal_weights, evaluate, growth_curve,
    load_prices, random_weights, run_evolutionary, run_gradient, sharpe_ratio, split_returns,
)

SPLIT_OPTIONS = ["2022-01-01", "2023-01-01", "2024-01-01", "2025-01-01"]
DEFAULT_SEED = 42
START_OPTIONS = ["Рівні частки", "Випадкові частки"]
METRIC_NAMES = {
    "train_sharpe": "Sharpe (навчання)", "return_pct": "Дохідність, % річних", "volatility_pct": "Волатильність, %",
    "sharpe": "Sharpe (перевірка)", "max_drawdown_pct": "Макс. просідання, %", "growth": "Зростання вартості, разів",
    "seconds": "Час, с", "evaluations": "Обчислень функції",
}


@st.cache_data
def cached_prices() -> pd.DataFrame:
    return load_prices()


def read_settings() -> dict:
    sidebar = st.sidebar
    sidebar.header("Дані")
    tickers = sidebar.multiselect("Активи", TICKERS, default=TICKERS)
    split = sidebar.select_slider("Початок періоду перевірки", SPLIT_OPTIONS, value="2024-01-01")
    sidebar.header("Еволюційний метод (DE)")
    popsize = sidebar.slider("Розмір популяції (× кількість активів)", 5, 50, DE_POPSIZE)
    mutation = sidebar.slider("Сила мутації F", 0.1, 1.9, (0.5, 1.0))
    recombination = sidebar.slider("Ймовірність схрещування CR", 0.0, 1.0, DE_RECOMBINATION)
    maxiter = sidebar.number_input("Максимум поколінь", 10, 5000, DE_MAXITER, step=10)
    seed = sidebar.number_input("Seed", 0, 10_000, DEFAULT_SEED)
    sidebar.header("Градієнтний метод (SLSQP)")
    start = sidebar.radio("Початкова точка", START_OPTIONS)
    return {"tickers": tickers, "split": split, "popsize": popsize, "mutation": mutation,
            "recombination": recombination, "maxiter": int(maxiter), "seed": int(seed), "start": start}


@st.cache_data
def optimize(settings: dict) -> tuple[dict, pd.DataFrame]:
    train, test = split_returns(cached_prices()[settings["tickers"]], settings["split"])
    mean_returns, covariance = annual_stats(train)
    size = len(settings["tickers"])
    start_weights = equal_weights(size) if settings["start"] == START_OPTIONS[0] else random_weights(size, settings["seed"])
    runs = {
        "Рівні частки": {"weights": equal_weights(size), "history": [], "seconds": 0.0, "evaluations": 0},
        "Еволюційний (DE)": run_evolutionary(mean_returns, covariance, settings["seed"], settings["popsize"],
                                             settings["mutation"], settings["recombination"], settings["maxiter"]),
        "Градієнтний (SLSQP)": run_gradient(mean_returns, covariance, start_weights),
    }
    for run in runs.values():
        run["train_sharpe"] = sharpe_ratio(run["weights"], mean_returns, covariance)
    return runs, test


def metrics_table(runs: dict, test: pd.DataFrame) -> pd.DataFrame:
    rows = {
        name: {"train_sharpe": run["train_sharpe"], **evaluate(run["weights"], test),
               "seconds": run["seconds"], "evaluations": run["evaluations"]}
        for name, run in runs.items()
    }
    return pd.DataFrame(rows).rename(index=METRIC_NAMES).round(4)


def show_results(runs: dict, test: pd.DataFrame, tickers: list[str]) -> None:
    st.subheader("Порівняння методів")
    st.dataframe(metrics_table(runs, test))
    weights = pd.DataFrame({name: run["weights"] * 100 for name, run in runs.items()}, index=tickers).round(2)
    left, right = st.columns(2)
    left.subheader("Частки активів, %")
    left.dataframe(weights, height=35 * len(tickers) + 40)
    right.subheader("Частки на діаграмі")
    right.bar_chart(weights, stack=False)
    st.download_button("Завантажити частки (CSV)", weights.to_csv().encode("utf-8"), "weights.csv", "text/csv")
    st.subheader("Вартість портфеля на періоді перевірки (початок = 1)")
    st.line_chart(pd.DataFrame({name: growth_curve(run["weights"], test) for name, run in runs.items()}))
    st.subheader("Збіжність на навчальному періоді (Sharpe)")
    left, right = st.columns(2)
    left.caption("Еволюційний (DE): найкращий у поколінні")
    left.line_chart(pd.Series(runs["Еволюційний (DE)"]["history"], name="Sharpe"))
    right.caption("Градієнтний (SLSQP): після кожної ітерації")
    right.line_chart(pd.Series(runs["Градієнтний (SLSQP)"]["history"], name="Sharpe"))


def main() -> None:
    st.set_page_config(page_title="Оптимізація інвестиційного портфеля", layout="wide")
    st.title("Оптимізація інвестиційного портфеля")
    st.write("Еволюційний і градієнтний методи шукають частки активів з найбільшим коефіцієнтом Sharpe "
             "на навчальному періоді (з 2019 року). Результат перевіряється на пізнішому періоді, якого методи не бачили.")
    settings = read_settings()
    if len(settings["tickers"]) < 2:
        st.warning("Оберіть щонайменше два активи.")
        return
    with st.spinner("Оптимізація..."):
        runs, test = optimize(settings)
    show_results(runs, test, settings["tickers"])


main()
