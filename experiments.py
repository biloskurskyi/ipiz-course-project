import json
import platform
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.figure import Figure

from portfolio import (
    SPLIT, TICKERS, annual_stats, equal_weights, evaluate, growth_curve, load_prices, random_weights,
    run_evolutionary, run_gradient, sharpe_ratio, split_returns,
)

SEED = 42
RESULTS = Path(__file__).parent / "results"
STABILITY_RUNS = 10
SENSITIVITY_SEEDS = 5
RANDOM_PORTFOLIOS = 5000
POPSIZE_GRID = [5, 10, 15, 30, 50]
MUTATION_GRID = [0.3, 0.5, 0.8, 1.2, (0.5, 1.0)]
RECOMBINATION_GRID = [0.1, 0.3, 0.7, 0.9]
MAXITER_GRID = [10, 30, 100, 300, 1000]
TOL_GRID = [1e-2, 1e-4, 1e-6]
FTOL_GRID = [1e-2, 1e-4, 1e-6, 1e-9]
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


def stability_table(mean_returns, covariance) -> pd.DataFrame:
    size = len(mean_returns)
    evolutionary = [run_evolutionary(mean_returns, covariance, SEED + run) for run in range(STABILITY_RUNS)]
    gradient = [run_gradient(mean_returns, covariance, random_weights(size, SEED + run)) for run in range(STABILITY_RUNS)]
    rows = {}
    for key, runs in (("evolutionary", evolutionary), ("gradient", gradient)):
        sharpes = [sharpe_ratio(run["weights"], mean_returns, covariance) for run in runs]
        rows[METHOD_NAMES[key]] = {
            "sharpe_mean": round(np.mean(sharpes), 6), "sharpe_std": round(np.std(sharpes), 6),
            "sharpe_min": np.min(sharpes), "sharpe_max": np.max(sharpes),
            "evaluations_mean": np.mean([run["evaluations"] for run in runs]),
            "max_weight_difference": np.max(np.ptp([run["weights"] for run in runs], axis=0)),
        }
    return pd.DataFrame(rows).T


def de_sweep(mean_returns, covariance, parameter, grid) -> pd.DataFrame:
    rows = []
    for value in grid:
        runs = [run_evolutionary(mean_returns, covariance, SEED + run, **{parameter: value}) for run in range(SENSITIVITY_SEEDS)]
        sharpes = [sharpe_ratio(run["weights"], mean_returns, covariance) for run in runs]
        rows.append({
            "parameter": parameter, "value": str(value),
            "sharpe_mean": round(np.mean(sharpes), 6), "sharpe_std": round(np.std(sharpes), 6),
            "evaluations_mean": np.mean([run["evaluations"] for run in runs]),
            "generations_mean": np.mean([len(run["history"]) for run in runs]),
        })
    return pd.DataFrame(rows)


def ftol_sweep(mean_returns, covariance) -> pd.DataFrame:
    rows = []
    size = len(mean_returns)
    for ftol in FTOL_GRID:
        runs = [run_gradient(mean_returns, covariance, random_weights(size, SEED + run), ftol) for run in range(SENSITIVITY_SEEDS)]
        sharpes = [sharpe_ratio(run["weights"], mean_returns, covariance) for run in runs]
        rows.append({
            "parameter": "ftol", "value": str(ftol),
            "sharpe_mean": round(np.mean(sharpes), 6), "sharpe_std": round(np.std(sharpes), 6),
            "evaluations_mean": np.mean([run["evaluations"] for run in runs]),
            "iterations_mean": np.mean([len(run["history"]) - 1 for run in runs]),
        })
    return pd.DataFrame(rows)


def checks_table(runs, mean_returns, covariance, train, test) -> pd.DataFrame:
    repeat = run_evolutionary(mean_returns, covariance, SEED)
    rows = [
        {"check": f"{METHOD_NAMES[key]}: сума часток = 1", "passed": answer(abs(run["weights"].sum() - 1) < 1e-9)}
        for key, run in runs.items()
    ] + [
        {"check": f"{METHOD_NAMES[key]}: усі частки >= 0", "passed": answer((run["weights"] >= 0).all())}
        for key, run in runs.items()
    ] + [
        {"check": "Періоди навчання і перевірки не перетинаються", "passed": answer(train.index.max() < test.index.min())},
        {"check": "Пропусків у цінах немає", "passed": answer(not train.isna().any().any() and not test.isna().any().any())},
        {"check": "Повторний запуск DE з тим самим seed дає ті самі частки", "passed": answer(np.array_equal(repeat["weights"], runs["evolutionary"]["weights"]))},
        {"check": "DE і SLSQP знаходять портфель з Sharpe не нижче рівних часток",
         "passed": answer(min(sharpe_ratio(runs[key]["weights"], mean_returns, covariance) for key in ("evolutionary", "gradient"))
                        >= sharpe_ratio(runs["equal"]["weights"], mean_returns, covariance))},
    ]
    return pd.DataFrame(rows).set_index("check")


def answer(passed) -> str:
    return "так" if passed else "ні"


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


def plot_sensitivity(sweeps: dict[str, pd.DataFrame]) -> None:
    figure = Figure(figsize=(16, 3.6))
    for axes, (title, sweep) in zip(figure.subplots(1, len(sweeps), sharey=True), sweeps.items()):
        axes.errorbar(sweep["value"], sweep["sharpe_mean"], yerr=sweep["sharpe_std"], marker="o", capsize=4)
        axes.set_title(title)
        axes.set_ylabel("Sharpe на навчанні")
        axes.grid(alpha=0.3)
    figure.tight_layout()
    figure.savefig(RESULTS / "sensitivity.png", dpi=150)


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
    save_table(stability_table(mean_returns, covariance), "stability", "g")
    sweeps = {
        "DE: popsize": de_sweep(mean_returns, covariance, "popsize", POPSIZE_GRID),
        "DE: mutation": de_sweep(mean_returns, covariance, "mutation", MUTATION_GRID),
        "DE: recombination": de_sweep(mean_returns, covariance, "recombination", RECOMBINATION_GRID),
        "DE: maxiter": de_sweep(mean_returns, covariance, "maxiter", MAXITER_GRID),
        "DE: tol": de_sweep(mean_returns, covariance, "tol", TOL_GRID),
        "SLSQP: ftol": ftol_sweep(mean_returns, covariance),
    }
    save_table(pd.concat(list(sweeps.values())[:-1], ignore_index=True), "sensitivity_de", "g")
    save_table(sweeps["SLSQP: ftol"], "sensitivity_slsqp", "g")
    save_table(checks_table(runs, mean_returns, covariance, train, test), "checks")
    plot_weights(runs, TICKERS)
    plot_growth(runs, test)
    plot_convergence(runs)
    plot_risk_return(runs, mean_returns, covariance)
    plot_sensitivity(sweeps)
    metrics = {
        "train_days": len(train), "test_days": len(test),
        "train_period": [str(train.index.min().date()), str(train.index.max().date())],
        "test_period": [str(test.index.min().date()), str(test.index.max().date())],
        "machine": machine_info(),
        "comparison": comparison.drop(columns="seconds").round(6).to_dict(orient="index"),
    }
    (RESULTS / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    print(comparison.round(4).to_string())


if __name__ == "__main__":
    main()
