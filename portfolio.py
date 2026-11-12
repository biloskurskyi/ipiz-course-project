import time
from pathlib import Path

import numpy as np
import pandas as pd
import yfinance as yf
from scipy.optimize import differential_evolution

TICKERS = ["AAPL", "MSFT", "NVDA", "AMZN", "GOOGL", "JPM", "JNJ", "PG", "KO", "XOM", "WMT", "UNH", "GLD", "TLT", "VNQ"]
START = "2019-01-01"
SPLIT = "2024-01-01"
END = "2026-01-01"
DATA_FILE = Path(__file__).parent / "data" / "prices.csv"
TRADING_DAYS = 252
RISK_FREE = 0.0
DE_POPSIZE = 15
DE_MUTATION = (0.5, 1.0)
DE_RECOMBINATION = 0.7
DE_MAXITER = 1000
DE_TOL = 1e-6
SLSQP_MAXITER = 500


def load_prices() -> pd.DataFrame:
    if not DATA_FILE.exists():
        DATA_FILE.parent.mkdir(exist_ok=True)
        prices = yf.download(TICKERS, start=START, end=END, auto_adjust=True, progress=False)["Close"]
        prices[TICKERS].to_csv(DATA_FILE)
    return pd.read_csv(DATA_FILE, index_col="Date", parse_dates=True)


def split_returns(prices: pd.DataFrame, split: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    returns = prices.pct_change().dropna()
    return returns[returns.index < split], returns[returns.index >= split]


def annual_stats(returns: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    return returns.mean().to_numpy() * TRADING_DAYS, returns.cov().to_numpy() * TRADING_DAYS


def sharpe_ratio(weights: np.ndarray, mean_returns: np.ndarray, covariance: np.ndarray) -> float:
    return (weights @ mean_returns - RISK_FREE) / np.sqrt(weights @ covariance @ weights)


def negative_sharpe(weights: np.ndarray, mean_returns: np.ndarray, covariance: np.ndarray) -> float:
    return -sharpe_ratio(weights, mean_returns, covariance)


def negative_sharpe_of_shares(shares: np.ndarray, mean_returns: np.ndarray, covariance: np.ndarray) -> float:
    return negative_sharpe(shares / shares.sum(), mean_returns, covariance)


def equal_weights(size: int) -> np.ndarray:
    return np.full(size, 1 / size)


def run_evolutionary(mean_returns, covariance, seed, popsize=DE_POPSIZE, mutation=DE_MUTATION,
                     recombination=DE_RECOMBINATION, maxiter=DE_MAXITER) -> dict:
    history = []
    started = time.perf_counter()
    result = differential_evolution(
        negative_sharpe_of_shares, bounds=[(0, 1)] * len(mean_returns), args=(mean_returns, covariance),
        popsize=popsize, mutation=mutation, recombination=recombination, maxiter=maxiter, tol=DE_TOL,
        polish=False, rng=seed, callback=lambda intermediate_result: history.append(-intermediate_result.fun),
    )
    return {
        "weights": result.x / result.x.sum(),
        "history": history,
        "seconds": time.perf_counter() - started,
        "evaluations": result.nfev,
    }


def growth_curve(weights: np.ndarray, returns: pd.DataFrame) -> pd.Series:
    return (1 + returns @ weights).cumprod()


def evaluate(weights: np.ndarray, returns: pd.DataFrame) -> dict:
    daily = returns @ weights
    growth = (1 + daily).cumprod()
    return {
        "return_pct": (growth.iloc[-1] ** (TRADING_DAYS / len(daily)) - 1) * 100,
        "volatility_pct": daily.std() * np.sqrt(TRADING_DAYS) * 100,
        "sharpe": (daily.mean() * TRADING_DAYS - RISK_FREE) / (daily.std() * np.sqrt(TRADING_DAYS)),
        "max_drawdown_pct": (growth / growth.cummax() - 1).min() * 100,
        "growth": growth.iloc[-1],
    }
