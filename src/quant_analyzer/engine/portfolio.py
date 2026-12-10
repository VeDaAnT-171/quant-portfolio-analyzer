"""Portfolio simulation engine tracking daily weight drift, rebalancing, and costs."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd

from quant_analyzer.config import (
    DEFAULT_INITIAL_CAPITAL,
    DEFAULT_TRANSACTION_COST_BPS,
    REBALANCE_FREQUENCIES,
    RebalanceFrequency,
)


@dataclass(frozen=True)
class PortfolioSimulationResult:
    """Structured output from simulating a drifting and periodically rebalanced portfolio."""

    portfolio_value: pd.Series
    gross_portfolio_value: pd.Series
    net_returns: pd.Series
    gross_returns: pd.Series
    weight_history: pd.DataFrame
    drifted_weight_history: pd.DataFrame
    turnover_series: pd.Series
    cost_series: pd.Series
    rebalance_dates: list[pd.Timestamp]
    cumulative_turnover: float
    total_transaction_cost: float
    initial_capital: float
    final_value: float
    final_gross_value: float
    rebalance_freq: RebalanceFrequency
    transaction_cost_bps: float
    target_weights: pd.Series


def validate_weights(
    weights: Mapping[str, float] | Sequence[float] | np.ndarray | pd.Series,
    asset_names: Sequence[str],
    tol: float = 1e-6,
) -> pd.Series:
    """Validate and align long-only portfolio weights against asset column names."""
    assets = list(asset_names)
    if not assets:
        raise ValueError("prices DataFrame must contain at least one asset column.")

    if isinstance(weights, pd.Series):
        weight_map = weights.to_dict()
        missing = [a for a in assets if a not in weight_map]
        extra = [k for k in weight_map if k not in assets]
        if missing or extra:
            raise ValueError(
                f"Weight keys must match price columns. Missing={missing}, Extra={extra}."
            )
        arr = np.array([float(weight_map[a]) for a in assets], dtype=float)
    elif isinstance(weights, Mapping):
        missing = [a for a in assets if a not in weights]
        extra = [k for k in weights if k not in assets]
        if missing or extra:
            raise ValueError(
                f"Weight keys must match price columns. Missing={missing}, Extra={extra}."
            )
        arr = np.array([float(weights[a]) for a in assets], dtype=float)
    else:
        arr = np.asarray(weights, dtype=float)
        if arr.ndim != 1 or len(arr) != len(assets):
            raise ValueError(
                f"Expected 1D weights of length {len(assets)}, got shape {arr.shape}."
            )

    if not np.all(np.isfinite(arr)):
        raise ValueError("All portfolio weights must be finite numbers.")
    if np.any(arr < -tol):
        raise ValueError(f"Portfolio weights must be non-negative, got {arr.tolist()}.")

    arr = np.clip(arr, 0.0, None)
    total = float(np.sum(arr))
    if abs(total - 1.0) > tol:
        raise ValueError(f"Portfolio weights must sum to 1.0 (got {total:.8f}).")

    arr = arr / total
    return pd.Series(arr, index=assets, name="target_weight")


def _is_rebalance_date(
    prev_date: pd.Timestamp,
    curr_date: pd.Timestamp,
    freq: RebalanceFrequency,
) -> bool:
    """Determine whether ``curr_date`` marks the start of a new rebalance period."""
    if freq == "none":
        return False
    if freq == "monthly":
        return (curr_date.year, curr_date.month) != (prev_date.year, prev_date.month)
    if freq == "quarterly":
        prev_q = (prev_date.month - 1) // 3
        curr_q = (curr_date.month - 1) // 3
        return (curr_date.year, curr_q) != (prev_date.year, prev_q)
    if freq == "annually":
        return curr_date.year != prev_date.year
    raise ValueError(f"Unsupported rebalance frequency: {freq!r}")


def simulate_portfolio(
    prices: pd.DataFrame,
    target_weights: Mapping[str, float] | Sequence[float] | np.ndarray | pd.Series,
    initial_capital: float = DEFAULT_INITIAL_CAPITAL,
    rebalance_freq: RebalanceFrequency = "quarterly",
    transaction_cost_bps: float = DEFAULT_TRANSACTION_COST_BPS,
) -> PortfolioSimulationResult:
    """Simulate daily portfolio value, drifted weights, rebalancing turnover, and costs.

    On each trading day ``t >= 1``, weights evolve via:

    .. math::
        w_{i,t} = \\frac{w_{i,t-1}(1 + r_{i,t})}{\\sum_j w_{j,t-1}(1 + r_{j,t})}

    On rebalance dates (first trading day of a new month, quarter, or year),
    the portfolio rebalances back to ``target_weights``, computing one-way
    turnover :math:`\\frac{1}{2}\\sum_i |w_{i,\\text{target}} - w_{i,\\text{drifted}}|`
    and deducting ``turnover * (transaction_cost_bps / 10_000)`` from portfolio value.

    Parameters
    ----------
    prices:
        Adjusted Close price DataFrame indexed by ascending dates.
    target_weights:
        Target allocation weights summing to 1.0.
    initial_capital:
        Starting portfolio capital (default INR 10,00,000).
    rebalance_freq:
        One of ``"none"``, ``"monthly"``, ``"quarterly"``, ``"annually"``.
    transaction_cost_bps:
        One-way transaction cost plus slippage in basis points (default 20 bps).

    Returns
    -------
    PortfolioSimulationResult
        Dataclass with value series, net/gross returns, weight histories, and cost totals.
    """
    if prices.empty or len(prices) < 2:
        raise ValueError("prices must contain at least 2 rows to simulate portfolio returns.")
    if prices.isna().any().any():
        raise ValueError("prices contains NaN values; align or clean prices before simulation.")
    if (prices <= 0.0).any().any():
        raise ValueError("All asset prices must be strictly positive.")
    if initial_capital <= 0.0:
        raise ValueError(f"initial_capital must be positive, got {initial_capital}.")
    if rebalance_freq not in REBALANCE_FREQUENCIES:
        raise ValueError(
            f"rebalance_freq must be one of {REBALANCE_FREQUENCIES}, got {rebalance_freq!r}."
        )
    if transaction_cost_bps < 0.0:
        raise ValueError(
            f"transaction_cost_bps must be non-negative, got {transaction_cost_bps}."
        )

    ordered_prices = prices.sort_index()
    w_target_series = validate_weights(target_weights, list(ordered_prices.columns))
    w_target = w_target_series.to_numpy(dtype=float)

    dates = pd.DatetimeIndex(ordered_prices.index)
    n_dates = len(dates)
    n_assets = ordered_prices.shape[1]

    price_vals = ordered_prices.to_numpy(dtype=float)
    asset_returns = price_vals[1:] / price_vals[:-1] - 1.0

    net_values = np.empty(n_dates, dtype=float)
    gross_values = np.empty(n_dates, dtype=float)
    net_rets = np.empty(n_dates - 1, dtype=float)
    gross_rets = np.empty(n_dates - 1, dtype=float)
    turnover_arr = np.zeros(n_dates - 1, dtype=float)
    cost_arr = np.zeros(n_dates - 1, dtype=float)

    weight_hist = np.empty((n_dates, n_assets), dtype=float)
    drifted_hist = np.empty((n_dates, n_assets), dtype=float)

    net_values[0] = float(initial_capital)
    gross_values[0] = float(initial_capital)
    weight_hist[0] = w_target
    drifted_hist[0] = w_target

    w_curr = w_target.copy()
    v_net = float(initial_capital)
    v_gross = float(initial_capital)
    cost_rate = float(transaction_cost_bps) / 10_000.0
    rebalance_dates: list[pd.Timestamp] = []

    for idx in range(1, n_dates):
        r_t = asset_returns[idx - 1]
        growth_factors = 1.0 + r_t
        gross_growth = float(np.dot(w_curr, growth_factors))
        gross_ret = gross_growth - 1.0
        gross_rets[idx - 1] = gross_ret

        if gross_growth <= 0.0:
            v_pre = 0.0
            v_gross = 0.0
            w_drifted = w_curr.copy()
        else:
            v_pre = v_net * gross_growth
            v_gross = v_gross * gross_growth
            w_drifted = (w_curr * growth_factors) / gross_growth

        drifted_hist[idx] = w_drifted
        gross_values[idx] = v_gross

        if _is_rebalance_date(dates[idx - 1], dates[idx], rebalance_freq) and v_pre > 0.0:
            turnover = 0.5 * float(np.sum(np.abs(w_target - w_drifted)))
            cost_amt = v_pre * turnover * cost_rate
            v_net_next = max(0.0, v_pre - cost_amt)
            net_ret = (v_net_next / v_net) - 1.0 if v_net > 0.0 else 0.0

            turnover_arr[idx - 1] = turnover
            cost_arr[idx - 1] = cost_amt
            rebalance_dates.append(dates[idx])
            w_next = w_target.copy()
        else:
            v_net_next = v_pre
            net_ret = gross_ret
            w_next = w_drifted

        v_net = v_net_next
        net_values[idx] = v_net
        net_rets[idx - 1] = net_ret
        weight_hist[idx] = w_next
        w_curr = w_next

    ret_index = dates[1:]
    columns = list(ordered_prices.columns)

    return PortfolioSimulationResult(
        portfolio_value=pd.Series(net_values, index=dates, name="Portfolio Value"),
        gross_portfolio_value=pd.Series(gross_values, index=dates, name="Gross Portfolio Value"),
        net_returns=pd.Series(net_rets, index=ret_index, name="Net Return"),
        gross_returns=pd.Series(gross_rets, index=ret_index, name="Gross Return"),
        weight_history=pd.DataFrame(weight_hist, index=dates, columns=columns),
        drifted_weight_history=pd.DataFrame(drifted_hist, index=dates, columns=columns),
        turnover_series=pd.Series(turnover_arr, index=ret_index, name="One-Way Turnover"),
        cost_series=pd.Series(cost_arr, index=ret_index, name="Transaction Cost"),
        rebalance_dates=rebalance_dates,
        cumulative_turnover=float(np.sum(turnover_arr)),
        total_transaction_cost=float(np.sum(cost_arr)),
        initial_capital=float(initial_capital),
        final_value=float(net_values[-1]),
        final_gross_value=float(gross_values[-1]),
        rebalance_freq=rebalance_freq,
        transaction_cost_bps=float(transaction_cost_bps),
        target_weights=w_target_series,
    )
