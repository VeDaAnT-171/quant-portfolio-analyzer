"""Return calculations: simple, log, cumulative, CAGR, arithmetic mean, and rolling windows."""

from __future__ import annotations

from dataclasses import dataclass
from typing import overload

import numpy as np
import pandas as pd

from quant_analyzer.config import TRADING_DAYS


@dataclass(frozen=True)
class ReturnSummary:
    """Summary statistics describing a return series."""

    cumulative_return: float
    cagr: float
    annualized_mean: float
    rolling_60d: pd.Series
    rolling_252d: pd.Series
    n_observations: int


def daily_risk_free_rate(rf: float, trading_days: int = TRADING_DAYS) -> float:
    """Convert an annualised risk-free rate into its daily linear equivalent."""
    if trading_days <= 0:
        raise ValueError(f"trading_days must be positive, got {trading_days}.")
    return float(rf) / float(trading_days)


def _has_non_positive(prices: pd.DataFrame | pd.Series) -> bool:
    """Return True if any element in a Series or DataFrame is <= 0."""
    if isinstance(prices, pd.DataFrame):
        return bool((prices <= 0.0).any().any())
    return bool((prices <= 0.0).any())


@overload
def compute_simple_returns(prices: pd.Series) -> pd.Series: ...


@overload
def compute_simple_returns(prices: pd.DataFrame) -> pd.DataFrame: ...


def compute_simple_returns(prices: pd.DataFrame | pd.Series) -> pd.DataFrame | pd.Series:
    """Compute simple percentage returns from strictly positive asset prices."""
    if prices.empty or len(prices) < 2:
        raise ValueError("prices must contain at least 2 observations.")
    ordered = prices.sort_index()
    if _has_non_positive(ordered):
        raise ValueError("All prices must be strictly positive to compute returns.")
    returns = ordered.div(ordered.shift(1)).sub(1.0).iloc[1:]
    return returns


@overload
def compute_log_returns(prices: pd.Series) -> pd.Series: ...


@overload
def compute_log_returns(prices: pd.DataFrame) -> pd.DataFrame: ...


def compute_log_returns(prices: pd.DataFrame | pd.Series) -> pd.DataFrame | pd.Series:
    """Compute logarithmic returns :math:`\\ln(P_t / P_{t-1})` from strictly positive prices."""
    if prices.empty or len(prices) < 2:
        raise ValueError("prices must contain at least 2 observations.")
    ordered = prices.sort_index()
    if _has_non_positive(ordered):
        raise ValueError("All prices must be strictly positive to compute log returns.")
    ratio = ordered.div(ordered.shift(1)).iloc[1:]
    return np.log(ratio)


def cumulative_return(returns: pd.Series) -> float:
    """Compute total compounded return across the sample."""
    clean = returns.dropna()
    if clean.empty:
        raise ValueError("returns series is empty.")
    arr = clean.to_numpy(dtype=float)
    return float(np.prod(1.0 + arr) - 1.0)


def cagr(returns: pd.Series, trading_days: int = TRADING_DAYS) -> float:
    """Compute Compound Annual Growth Rate from daily simple returns."""
    if trading_days <= 0:
        raise ValueError(f"trading_days must be positive, got {trading_days}.")
    clean = returns.dropna()
    n_obs = len(clean)
    if n_obs == 0:
        raise ValueError("returns series is empty.")
    total_growth = float(np.prod(1.0 + clean.to_numpy(dtype=float)))
    if total_growth <= 0.0:
        return -1.0
    return float(total_growth ** (float(trading_days) / float(n_obs)) - 1.0)


def annualized_mean_return(returns: pd.Series, trading_days: int = TRADING_DAYS) -> float:
    """Compute annualised arithmetic mean return."""
    if trading_days <= 0:
        raise ValueError(f"trading_days must be positive, got {trading_days}.")
    clean = returns.dropna()
    if clean.empty:
        raise ValueError("returns series is empty.")
    return float(np.mean(clean.to_numpy(dtype=float)) * float(trading_days))


def rolling_returns(returns: pd.Series, window: int) -> pd.Series:
    """Compute trailing compounded return over a rolling ``window`` of trading days."""
    if window < 1:
        raise ValueError(f"window must be >= 1, got {window}.")
    clean = returns.dropna()
    if clean.empty:
        return pd.Series(dtype=float, name=f"Rolling {window}D Return")

    if (clean <= -1.0).any():
        rolled = (1.0 + clean).rolling(window=window, min_periods=window).apply(
            np.prod, raw=True
        ) - 1.0
    else:
        log_ret = np.log1p(clean)
        rolled = np.expm1(log_ret.rolling(window=window, min_periods=window).sum())

    rolled.name = f"Rolling {window}D Return"
    return rolled


def summarize_returns(
    returns: pd.Series,
    trading_days: int = TRADING_DAYS,
) -> ReturnSummary:
    """Compute a complete ``ReturnSummary`` for a daily return series."""
    clean = returns.dropna()
    if clean.empty:
        raise ValueError("returns series cannot be empty.")

    return ReturnSummary(
        cumulative_return=cumulative_return(clean),
        cagr=cagr(clean, trading_days=trading_days),
        annualized_mean=annualized_mean_return(clean, trading_days=trading_days),
        rolling_60d=rolling_returns(clean, window=60),
        rolling_252d=rolling_returns(clean, window=252),
        n_observations=len(clean),
    )
