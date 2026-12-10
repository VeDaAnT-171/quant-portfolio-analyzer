"""Portfolio optimization (Max Sharpe, Min Vol, Risk Parity, Frontier) & stress testing."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from quant_analyzer.config import (
    DEFAULT_MAX_WEIGHT,
    DEFAULT_RISK_FREE_RATE,
    STRESS_WINDOWS,
    TRADING_DAYS,
    CovarianceMethod,
)
from quant_analyzer.engine.attribution import compute_risk_attribution
from quant_analyzer.engine.returns import cumulative_return
from quant_analyzer.engine.risk import (
    annualized_volatility,
    compute_drawdowns,
    estimate_covariance,
    portfolio_volatility,
)


@dataclass(frozen=True)
class OptimizedPortfolio:
    """Solution from an SLSQP portfolio optimization run."""

    name: str
    weights: pd.Series
    expected_return: float
    volatility: float
    sharpe_ratio: float
    pcr: pd.Series
    success: bool
    message: str


@dataclass(frozen=True)
class OptimizationSuiteResult:
    """Combined comparison of Current, Max Sharpe, Min Vol, Risk Parity, and Frontier."""

    current: OptimizedPortfolio
    max_sharpe: OptimizedPortfolio
    min_volatility: OptimizedPortfolio
    risk_parity: OptimizedPortfolio
    frontier: pd.DataFrame
    expected_returns: pd.Series
    cov_matrix: pd.DataFrame
    max_weight: float

    def summary_table(self) -> pd.DataFrame:
        """Build summary comparison of return, volatility, and Sharpe across strategies."""
        portfolios = [self.current, self.max_sharpe, self.min_volatility, self.risk_parity]
        return pd.DataFrame(
            [
                {
                    "Portfolio": p.name,
                    "Expected Return": p.expected_return,
                    "Volatility": p.volatility,
                    "Sharpe Ratio": p.sharpe_ratio,
                }
                for p in portfolios
            ]
        )

    def weights_table(self) -> pd.DataFrame:
        """Build asset allocation comparison table across strategies."""
        return pd.DataFrame(
            {
                self.current.name: self.current.weights,
                self.max_sharpe.name: self.max_sharpe.weights,
                self.min_volatility.name: self.min_volatility.weights,
                self.risk_parity.name: self.risk_parity.weights,
            }
        )


@dataclass(frozen=True)
class StressTestResult:
    """Portfolio and optional benchmark stress evaluation over a historical shock window."""

    scenario: str
    window_start: str
    window_end: str
    covered: bool
    trading_days: int
    portfolio_return: float
    portfolio_max_drawdown: float
    portfolio_volatility: float
    benchmark_return: float
    benchmark_max_drawdown: float

    @classmethod
    def to_dataframe(cls, results: Sequence[StressTestResult]) -> pd.DataFrame:
        """Format stress test results into a structured DataFrame."""
        rows = []
        for item in results:
            rows.append(
                {
                    "Scenario": item.scenario,
                    "Period": f"{item.window_start} -> {item.window_end}",
                    "Covered": "Yes" if item.covered else "No",
                    "Days": item.trading_days,
                    "Portfolio Return": item.portfolio_return,
                    "Portfolio Max DD": item.portfolio_max_drawdown,
                    "Portfolio Ann. Vol": item.portfolio_volatility,
                    "Benchmark Return": item.benchmark_return,
                    "Benchmark Max DD": item.benchmark_max_drawdown,
                }
            )
        return pd.DataFrame(rows)


def _validate_optimization_inputs(
    expected_returns: pd.Series,
    cov_matrix: pd.DataFrame,
    max_weight: float,
) -> tuple[list[str], np.ndarray, np.ndarray]:
    """Validate optimization inputs and feasibility of upper weight bound."""
    assets = list(cov_matrix.columns)
    n_assets = len(assets)
    if n_assets == 0:
        raise ValueError("Optimization requires at least 1 asset.")
    if not 0.0 < max_weight <= 1.0:
        raise ValueError(f"max_weight must be in (0, 1], got {max_weight}.")
    if max_weight * n_assets < 1.0 - 1e-12:
        raise ValueError(
            f"Infeasible bounds: max_weight ({max_weight}) * n_assets ({n_assets}) < 1.0."
        )

    mu = expected_returns.reindex(assets).to_numpy(dtype=float)
    if np.any(~np.isfinite(mu)):
        raise ValueError("expected_returns contains missing or non-finite values.")
    cov = cov_matrix.to_numpy(dtype=float)
    if cov.shape != (n_assets, n_assets) or np.any(~np.isfinite(cov)):
        raise ValueError("cov_matrix must be square and finite.")

    return assets, mu, cov


def _clean_feasible_weights(weights: np.ndarray, max_weight: float) -> np.ndarray:
    """Clip numerical dust and preserve exact sum-to-1 within ``[0, max_weight]``."""
    w = np.clip(np.asarray(weights, dtype=float), 0.0, max_weight)
    total = float(np.sum(w))
    if total <= 0.0:
        n = len(w)
        return np.full(n, 1.0 / n, dtype=float)
    w /= total
    if np.any(w > max_weight + 1e-9):
        # Water-filling projection if normalization nudged a capped asset slightly above max_weight
        for _ in range(10):
            excess = float(np.sum(np.maximum(0.0, w - max_weight)))
            if excess <= 1e-12:
                break
            w = np.minimum(w, max_weight)
            free_mask = w < max_weight - 1e-12
            if not np.any(free_mask):
                break
            w[free_mask] += excess * (w[free_mask] / np.sum(w[free_mask]))
        w = np.clip(w, 0.0, max_weight)
        w /= float(np.sum(w))
    return w


def _build_optimized_portfolio(
    name: str,
    weights: np.ndarray,
    assets: Sequence[str],
    mu: np.ndarray,
    cov_df: pd.DataFrame,
    rf: float,
    success: bool,
    message: str,
) -> OptimizedPortfolio:
    """Assemble ``OptimizedPortfolio`` summary from solved weight vector."""
    w_series = pd.Series(weights, index=assets, name=name)
    exp_ret = float(np.dot(weights, mu))
    vol = portfolio_volatility(weights, cov_df)
    sr = (exp_ret - rf) / vol if not np.isclose(vol, 0.0, atol=1e-15) else float("nan")
    pcr = compute_risk_attribution(w_series, cov_df).pcr
    return OptimizedPortfolio(
        name=name,
        weights=w_series,
        expected_return=exp_ret,
        volatility=vol,
        sharpe_ratio=float(sr),
        pcr=pcr,
        success=success,
        message=message,
    )


def optimize_min_volatility(
    expected_returns: pd.Series,
    cov_matrix: pd.DataFrame,
    rf: float = DEFAULT_RISK_FREE_RATE,
    max_weight: float = DEFAULT_MAX_WEIGHT,
) -> OptimizedPortfolio:
    """Find long-only Minimum Volatility portfolio via SLSQP."""
    assets, mu, cov = _validate_optimization_inputs(expected_returns, cov_matrix, max_weight)
    n = len(assets)
    bounds = [(0.0, max_weight)] * n
    constraints = [{"type": "eq", "fun": lambda w: np.sum(w) - 1.0}]
    x0 = np.full(n, 1.0 / n, dtype=float)

    res = minimize(
        fun=lambda w: float(w @ cov @ w),
        x0=x0,
        jac=lambda w: 2.0 * (cov @ w),
        method="SLSQP",
        bounds=bounds,
        constraints=constraints,
        options={"ftol": 1e-12, "maxiter": 1000},
    )
    w_opt = _clean_feasible_weights(res.x, max_weight)
    return _build_optimized_portfolio(
        name="Min Volatility",
        weights=w_opt,
        assets=assets,
        mu=mu,
        cov_df=cov_matrix,
        rf=rf,
        success=bool(res.success),
        message=str(res.message),
    )


def optimize_max_sharpe(
    expected_returns: pd.Series,
    cov_matrix: pd.DataFrame,
    rf: float = DEFAULT_RISK_FREE_RATE,
    max_weight: float = DEFAULT_MAX_WEIGHT,
) -> OptimizedPortfolio:
    """Find long-only Maximum Sharpe Ratio portfolio via multi-start SLSQP."""
    assets, mu, cov = _validate_optimization_inputs(expected_returns, cov_matrix, max_weight)
    n = len(assets)
    bounds = [(0.0, max_weight)] * n
    constraints = [{"type": "eq", "fun": lambda w: np.sum(w) - 1.0}]

    def neg_sharpe(w: np.ndarray) -> float:
        vol = float(np.sqrt(max(1e-16, float(w @ cov @ w))))
        return -(float(np.dot(w, mu)) - rf) / vol

    # Multi-start seeds: equal weight, inverse-vol, and tilted highest-Sharpe asset
    diag_vols = np.sqrt(np.maximum(np.diag(cov), 1e-12))
    inv_vol = (1.0 / diag_vols) / np.sum(1.0 / diag_vols)
    inv_vol = _clean_feasible_weights(inv_vol, max_weight)

    asset_sharpes = (mu - rf) / diag_vols
    best_idx = int(np.argmax(asset_sharpes))
    tilted = np.full(n, (1.0 - max_weight) / max(1, n - 1), dtype=float) if n > 1 else np.ones(1)
    if n > 1:
        tilted[best_idx] = max_weight
        tilted = _clean_feasible_weights(tilted, max_weight)

    starts = [np.full(n, 1.0 / n, dtype=float), inv_vol, tilted]

    best_res = None
    best_obj = np.inf
    for x0 in starts:
        res = minimize(
            fun=neg_sharpe,
            x0=x0,
            method="SLSQP",
            bounds=bounds,
            constraints=constraints,
            options={"ftol": 1e-12, "maxiter": 1000},
        )
        w_cand = _clean_feasible_weights(res.x, max_weight)
        obj_val = neg_sharpe(w_cand)
        if obj_val < best_obj:
            best_obj = obj_val
            best_res = (w_cand, bool(res.success), str(res.message))

    assert best_res is not None
    w_opt, ok, msg = best_res
    return _build_optimized_portfolio(
        name="Max Sharpe",
        weights=w_opt,
        assets=assets,
        mu=mu,
        cov_df=cov_matrix,
        rf=rf,
        success=ok,
        message=msg,
    )


def optimize_risk_parity(
    expected_returns: pd.Series,
    cov_matrix: pd.DataFrame,
    rf: float = DEFAULT_RISK_FREE_RATE,
    max_weight: float = DEFAULT_MAX_WEIGHT,
) -> OptimizedPortfolio:
    """Find Equal Risk Contribution portfolio minimizing :math:`\\sum_i (\\text{PCR}_i - 1/n)^2`."""
    assets, mu, cov = _validate_optimization_inputs(expected_returns, cov_matrix, max_weight)
    n = len(assets)
    target_pcr = 1.0 / float(n)
    bounds = [(0.0, max_weight)] * n
    constraints = [{"type": "eq", "fun": lambda w: np.sum(w) - 1.0}]

    diag_vols = np.sqrt(np.maximum(np.diag(cov), 1e-12))
    inv_vol = _clean_feasible_weights((1.0 / diag_vols) / np.sum(1.0 / diag_vols), max_weight)

    def risk_parity_obj(w: np.ndarray) -> float:
        sigma_w = cov @ w
        port_var = float(w @ sigma_w)
        if port_var <= 1e-16:
            return 0.0
        pcr = (w * sigma_w) / port_var
        return 1000.0 * float(np.sum((pcr - target_pcr) ** 2))

    res = minimize(
        fun=risk_parity_obj,
        x0=inv_vol,
        method="SLSQP",
        bounds=bounds,
        constraints=constraints,
        options={"ftol": 1e-12, "maxiter": 1500},
    )
    w_opt = _clean_feasible_weights(res.x, max_weight)
    return _build_optimized_portfolio(
        name="Risk Parity",
        weights=w_opt,
        assets=assets,
        mu=mu,
        cov_df=cov_matrix,
        rf=rf,
        success=bool(res.success),
        message=str(res.message),
    )


def compute_efficient_frontier(
    expected_returns: pd.Series,
    cov_matrix: pd.DataFrame,
    rf: float = DEFAULT_RISK_FREE_RATE,
    max_weight: float = DEFAULT_MAX_WEIGHT,
    n_points: int = 30,
) -> pd.DataFrame:
    """Compute long-only Efficient Frontier points across ``n_points`` target return levels."""
    if n_points < 2:
        raise ValueError(f"n_points must be >= 2, got {n_points}.")

    assets, mu, cov = _validate_optimization_inputs(expected_returns, cov_matrix, max_weight)
    n = len(assets)
    bounds = [(0.0, max_weight)] * n

    min_vol_port = optimize_min_volatility(
        expected_returns, cov_matrix, rf=rf, max_weight=max_weight
    )

    # Maximum feasible return respecting [0, max_weight] and sum(w) == 1
    max_ret_res = minimize(
        fun=lambda w: -float(np.dot(w, mu)),
        x0=np.full(n, 1.0 / n, dtype=float),
        jac=lambda _w: -mu,
        method="SLSQP",
        bounds=bounds,
        constraints=[{"type": "eq", "fun": lambda w: np.sum(w) - 1.0}],
        options={"ftol": 1e-12, "maxiter": 500},
    )
    max_ret_w = _clean_feasible_weights(max_ret_res.x, max_weight)
    max_feasible_ret = float(np.dot(max_ret_w, mu))
    min_feasible_ret = min_vol_port.expected_return

    if max_feasible_ret <= min_feasible_ret + 1e-8:
        target_returns = np.array([min_feasible_ret], dtype=float)
    else:
        target_returns = np.linspace(min_feasible_ret, max_feasible_ret, n_points)

    rows = []
    prev_w = min_vol_port.weights.to_numpy(dtype=float)

    for target_ret in target_returns:
        constraints = [
            {"type": "eq", "fun": lambda w: np.sum(w) - 1.0},
            {"type": "eq", "fun": lambda w, tr=target_ret: float(np.dot(w, mu)) - tr},
        ]
        res = minimize(
            fun=lambda w: float(w @ cov @ w),
            x0=prev_w,
            jac=lambda w: 2.0 * (cov @ w),
            method="SLSQP",
            bounds=bounds,
            constraints=constraints,
            options={"ftol": 1e-11, "maxiter": 500},
        )
        if not res.success and abs(float(np.dot(res.x, mu)) - target_ret) > 1e-3:
            continue
        w_pt = _clean_feasible_weights(res.x, max_weight)
        prev_w = w_pt
        pt_ret = float(np.dot(w_pt, mu))
        pt_vol = portfolio_volatility(w_pt, cov_matrix)
        pt_sharpe = (pt_ret - rf) / pt_vol if pt_vol > 1e-12 else float("nan")
        rows.append(
            {
                "Expected Return": pt_ret,
                "Volatility": pt_vol,
                "Sharpe Ratio": pt_sharpe,
            }
        )

    return pd.DataFrame(rows)


def run_optimization_suite(
    asset_returns: pd.DataFrame,
    current_weights: Mapping[str, float] | Sequence[float] | np.ndarray | pd.Series,
    rf: float = DEFAULT_RISK_FREE_RATE,
    max_weight: float = DEFAULT_MAX_WEIGHT,
    n_frontier_points: int = 30,
    cov_method: CovarianceMethod = "ledoit_wolf",
    trading_days: int = TRADING_DAYS,
) -> OptimizationSuiteResult:
    """Compute Current, Max Sharpe, Min Volatility, Risk Parity, and Efficient Frontier."""
    clean = asset_returns.dropna(how="any")
    assets = list(clean.columns)

    exp_returns = pd.Series(
        clean.mean().to_numpy(dtype=float) * float(trading_days),
        index=assets,
        name="Expected Return",
    )
    cov_df = estimate_covariance(
        clean, method=cov_method, annualize=True, trading_days=trading_days
    )

    if isinstance(current_weights, pd.Series):
        w_curr = current_weights.reindex(assets).to_numpy(dtype=float)
    elif isinstance(current_weights, Mapping):
        w_curr = np.array([float(current_weights[a]) for a in assets], dtype=float)
    else:
        w_curr = np.asarray(current_weights, dtype=float)

    current_port = _build_optimized_portfolio(
        name="Current Portfolio",
        weights=w_curr,
        assets=assets,
        mu=exp_returns.to_numpy(dtype=float),
        cov_df=cov_df,
        rf=rf,
        success=True,
        message="User target allocation",
    )
    max_sharpe_port = optimize_max_sharpe(exp_returns, cov_df, rf=rf, max_weight=max_weight)
    min_vol_port = optimize_min_volatility(exp_returns, cov_df, rf=rf, max_weight=max_weight)
    risk_parity_port = optimize_risk_parity(exp_returns, cov_df, rf=rf, max_weight=max_weight)
    frontier_df = compute_efficient_frontier(
        exp_returns, cov_df, rf=rf, max_weight=max_weight, n_points=n_frontier_points
    )

    return OptimizationSuiteResult(
        current=current_port,
        max_sharpe=max_sharpe_port,
        min_volatility=min_vol_port,
        risk_parity=risk_parity_port,
        frontier=frontier_df,
        expected_returns=exp_returns,
        cov_matrix=cov_df,
        max_weight=max_weight,
    )


def _evaluate_window(
    scenario: str,
    port_slice: pd.Series,
    bench_slice: pd.Series | None,
    trading_days: int = TRADING_DAYS,
) -> StressTestResult:
    """Evaluate cumulative return, max drawdown, and vol on a sliced return window."""
    start_str = pd.Timestamp(port_slice.index[0]).strftime("%Y-%m-%d")
    end_str = pd.Timestamp(port_slice.index[-1]).strftime("%Y-%m-%d")
    port_ret = cumulative_return(port_slice)
    port_dd = compute_drawdowns(port_slice).max_drawdown
    port_vol = (
        annualized_volatility(port_slice, trading_days=trading_days)
        if len(port_slice) >= 2
        else float("nan")
    )

    if bench_slice is not None and not bench_slice.empty:
        bench_ret = cumulative_return(bench_slice)
        bench_dd = compute_drawdowns(bench_slice).max_drawdown
    else:
        bench_ret = float("nan")
        bench_dd = float("nan")

    return StressTestResult(
        scenario=scenario,
        window_start=start_str,
        window_end=end_str,
        covered=True,
        trading_days=len(port_slice),
        portfolio_return=port_ret,
        portfolio_max_drawdown=port_dd,
        portfolio_volatility=port_vol,
        benchmark_return=bench_ret,
        benchmark_max_drawdown=bench_dd,
    )


def run_stress_tests(
    portfolio_returns: pd.Series,
    benchmark_returns: pd.Series | None = None,
    windows: Mapping[str, tuple[str, str]] = STRESS_WINDOWS,
    worst_rolling_window: int = 30,
    trading_days: int = TRADING_DAYS,
) -> list[StressTestResult]:
    """Evaluate portfolio performance across historical shock windows and worst 30-day slump."""
    clean_port = portfolio_returns.dropna().sort_index()
    if clean_port.empty:
        raise ValueError("portfolio_returns cannot be empty.")

    clean_bench = benchmark_returns.dropna().sort_index() if benchmark_returns is not None else None
    results: list[StressTestResult] = []

    for label, (start_str, end_str) in windows.items():
        start_ts = pd.Timestamp(start_str)
        end_ts = pd.Timestamp(end_str)
        mask = (clean_port.index >= start_ts) & (clean_port.index <= end_ts)
        sub_port = clean_port.loc[mask]

        if len(sub_port) < 5:
            results.append(
                StressTestResult(
                    scenario=label,
                    window_start=start_str,
                    window_end=end_str,
                    covered=False,
                    trading_days=len(sub_port),
                    portfolio_return=float("nan"),
                    portfolio_max_drawdown=float("nan"),
                    portfolio_volatility=float("nan"),
                    benchmark_return=float("nan"),
                    benchmark_max_drawdown=float("nan"),
                )
            )
            continue

        sub_bench = (
            clean_bench.loc[(clean_bench.index >= start_ts) & (clean_bench.index <= end_ts)]
            if clean_bench is not None
            else None
        )
        results.append(
            _evaluate_window(label, sub_port, sub_bench, trading_days=trading_days)
        )

    # Worst Rolling N-Day Window inside sample
    eff_window = min(worst_rolling_window, len(clean_port))
    if eff_window >= 2:
        if (clean_port <= -1.0).any():
            rolling_cum = (1.0 + clean_port).rolling(eff_window).apply(np.prod, raw=True) - 1.0
        else:
            rolling_cum = np.expm1(np.log1p(clean_port).rolling(eff_window).sum())
        valid_roll = rolling_cum.dropna()
        if not valid_roll.empty:
            end_dt = valid_roll.idxmin()
            end_pos = int(clean_port.index.get_loc(end_dt))
            start_pos = max(0, end_pos - eff_window + 1)
            worst_slice = clean_port.iloc[start_pos : end_pos + 1]
            bench_slice = (
                clean_bench.reindex(worst_slice.index).dropna()
                if clean_bench is not None
                else None
            )
            results.append(
                _evaluate_window(
                    f"Worst Rolling {eff_window}-Day Window",
                    worst_slice,
                    bench_slice,
                    trading_days=trading_days,
                )
            )

    return results
