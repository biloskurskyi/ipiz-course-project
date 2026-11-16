import json
import platform
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.figure import Figure

from portfolio import (
    SPLIT, TICKERS, annual_stats, equal_weights, evaluate, growth_curve, load_prices,
    run_evolutionary, run_gradient, sharpe_ratio, split_returns,
)

SEED = 42
RESULTS = Path(__file__).parent / "results"
RANDOM_PORTFOLIOS = 5000
METHOD_NAMES = {"equal": "Рівні частки", "evolutionary": "Еволюційний (DE)", "gradient": "Градієнтний (SLSQP)"}


def save_table(table: pd.DataFrame, name: str, floatfmt: str = ".4f") -> None:
    table.to_csv(RESULTS / f"{name}.csv")
    (RESULTS / f"{name}.md").write_text(table.to_markdown(floatfmt=floatfmt) + "\n", encoding="utf-8")


def run_main_methods(mean_returns, covariance) -> dict:
    size = len(mean_returns)
    equal = {"weights": equal_weights(size), "history": [], "seconds": 0.0, "evaluations": 0}
    return {
        "equal": equal,
        "evolutionary": run_evolutionary(mean_returns, covariance, SEED),
        "gradient": run_gradient(mean_returns, covariance, equal_weights(size)),
    }


def comparison_table(runs, mean_returns, covariance, test) -> pd.DataFrame:
    rows = {}
    for key, run in runs.items():
        rows[METHOD_NAMES[key]] = {
            "train_sharpe": sharpe_ratio(run["weights"], mean_returns, covariance),
            **{f"test_{name}": value for name, value in evaluate(run["weights"], test).items()},
            "evaluations": run["evaluations"],
            "seconds": run["seconds"],
        }
    return pd.DataFrame(rows).T


def asset_table(train, test) -> pd.DataFrame:
    mean_returns, covariance = annual_stats(train)
    return pd.DataFrame({
        "train_return_pct": mean_returns * 100,
        "train_volatility_pct": np.sqrt(np.diag(covariance)) * 100,
        "test_growth": (1 + test).prod(),
    }, index=train.columns)


def plot_weights(runs, tickers) -> None:
    figure = Figure(figsize=(10, 4.5))
    axes = figure.subplots()
    positions = np.arange(len(tickers))
    for offset, (key, run) in zip((-0.27, 0, 0.27), runs.items()):
        axes.bar(positions + offset, run["weights"] * 100, width=0.27, label=METHOD_NAMES[key])
    axes.set_xticks(positions, tickers, rotation=45)
    axes.set_ylabel("Частка, %")
    axes.legend()
    axes.grid(axis="y", alpha=0.3)
    figure.tight_layout()
    figure.savefig(RESULTS / "weights.png", dpi=150)


def plot_growth(runs, test) -> None:
    figure = Figure(figsize=(10, 4.5))
    axes = figure.subplots()
    for key, run in runs.items():
        axes.plot(growth_curve(run["weights"], test), label=METHOD_NAMES[key])
    axes.set_ylabel("Вартість портфеля (початок = 1)")
    axes.legend()
    axes.grid(alpha=0.3)
    figure.tight_layout()
    figure.savefig(RESULTS / "test_growth.png", dpi=150)


def plot_convergence(runs) -> None:
    figure = Figure(figsize=(10, 4))
    left, right = figure.subplots(1, 2)
    left.plot(runs["evolutionary"]["history"])
    left.set_title("Еволюційний (DE)")
    left.set_xlabel("Покоління")
    right.plot(runs["gradient"]["history"], marker="o")
    right.set_title("Градієнтний (SLSQP)")
    right.set_xlabel("Ітерація")
    for axes in (left, right):
        axes.set_ylabel("Sharpe на навчанні")
        axes.grid(alpha=0.3)
    figure.tight_layout()
    figure.savefig(RESULTS / "convergence.png", dpi=150)


def plot_risk_return(runs, mean_returns, covariance) -> None:
    rng = np.random.default_rng(SEED)
    samples = rng.dirichlet(np.ones(len(mean_returns)), RANDOM_PORTFOLIOS)
    volatility = np.sqrt(np.einsum("ij,jk,ik->i", samples, covariance, samples)) * 100
    returns = samples @ mean_returns * 100
    figure = Figure(figsize=(8, 5))
    axes = figure.subplots()
    axes.scatter(volatility, returns, c=returns / volatility, s=4, cmap="viridis", alpha=0.5)
    for (key, run), (marker, size, face) in zip(runs.items(), (("s", 160, "tab:blue"), ("*", 220, "tab:orange"), ("o", 520, "none"))):
        weights = run["weights"]
        axes.scatter(np.sqrt(weights @ covariance @ weights) * 100, weights @ mean_returns * 100,
                     marker=marker, s=size, facecolor=face, edgecolor="black", linewidth=1.5, label=METHOD_NAMES[key])
    axes.set_xlabel("Ризик (річна волатильність), %")
    axes.set_ylabel("Очікувана річна дохідність, %")
    axes.legend()
    axes.grid(alpha=0.3)
    figure.tight_layout()
    figure.savefig(RESULTS / "risk_return.png", dpi=150)


def machine_info() -> dict:
    return {"platform": platform.platform(), "processor": platform.processor(), "python": platform.python_version()}


def main() -> None:
    RESULTS.mkdir(exist_ok=True)
    train, test = split_returns(load_prices(), SPLIT)
    mean_returns, covariance = annual_stats(train)
    runs = run_main_methods(mean_returns, covariance)
    comparison = comparison_table(runs, mean_returns, covariance, test)
    save_table(comparison, "comparison")
    save_table(pd.DataFrame({METHOD_NAMES[key]: run["weights"] * 100 for key, run in runs.items()}, index=TICKERS), "weights")
    save_table(asset_table(train, test), "assets")
    plot_weights(runs, TICKERS)
    plot_growth(runs, test)
    plot_convergence(runs)
    plot_risk_return(runs, mean_returns, covariance)
    print(comparison.round(4).to_string())


if __name__ == "__main__":
    main()
