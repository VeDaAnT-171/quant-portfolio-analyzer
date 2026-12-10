"""Euler risk decomposition and benchmark-relative performance attribution."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd

from quant_analyzer.config import DEFAULT_RISK_FREE_RATE, TRADING_DAYS
from quant_analyzer.engine.returns import daily_risk_free_rate


@dataclass(frozen=True)
class RiskAttributionResult:
    """Euler Marginal and Percentage Contribution to Risk per asset."""

    weights: pd.Series
    mctr: pd.Series
    ctr: pd.Series
    pcr: pd.Series
    portfolio_volatility: float

    def to_dataframe(self) -> pd.DataFrame:
        """Return an asset-level summary table comparing capital weights and risk contributions."""
        return pd.DataFrame(
            {
                "Capital Weight": self.weights,
                "MCTR": self.mctr,
                "CTR": self.ctr,
                "PCR": self.pcr,
            }
        )


@dataclass(frozen=True)
class BenchmarkAttributionResult:
    """OLS CAPM and active-management attribution metrics versus a benchmark."""

    beta: float
    jensens_alpha: float
    r_squared: float
    tracking_error: float
    information_ratio: float
    up_capture: float
    down_capture: float
    n_observations: int
    n_up_days: int
    n_down_days: int

    def to_dataframe(self) -> pd.DataFrame:
        """Format benchmark attribution metrics into a display-ready table."""
        return pd.DataFrame(
            [
                {"Metric": "OLS Beta", "Value": f"{self.beta:.3f}"},
                {"Metric": "Jensen's Alpha (Ann.)", "Value": f"{self.jensens_alpha * 100:.2f}%"},
                {"Metric": "R-Squared", "Value": f"{self.r_squared:.3f}"},
                {"Metric": "Tracking Error (Ann.)", "Value": f"{self.tracking_error * 100:.2f}%"},
                {"Metric": "Information Ratio", "Value": f"{self.information_ratio:.3f}"},
                {"Metric": "Up-Market Capture", "Value": f"{self.up_capture * 100:.1f}%"},
                {"Metric": "Down-Market Capture", "Value": f"{self.down_capture * 100:.1f}%"},
            ]
        )


def compute_risk_attribution(
    weights: pd.Series | Sequence[float] | np.ndarray,
    cov_matrix: pd.DataFrame,
) -> RiskAttributionResult:
    """Compute Euler MCTR, CTR, and PCR using an annualised covariance matrix.

    .. math::
        \\text{MCTR}_i = \\frac{(\\mathbf{\\Sigma}\\mathbf{w})_i}{\\sigma_p}, \\quad
        \\text{PCR}_i = \\frac{w_i \\cdot \\text{MCTR}_i}{\\sigma_p}
    """
    assets = list(cov_matrix.columns)
    if isinstance(weights, pd.Series):
        w_series = weights.reindex(assets).astype(float)
        if w_series.isna().any():
            raise ValueError("weights Series index does not match covariance matrix columns.")
        w = w_series.to_numpy(dtype=float)
    else:
        w = np.asarray(weights, dtype=float)
        if len(w) != len(assets):
            raise ValueError(
                f"Expected {len(assets)} weights matching covariance columns, got {len(w)}."
            )
        w_series = pd.Series(w, index=assets, name="Capital Weight")

    cov = cov_matrix.to_numpy(dtype=float)
    sigma_w = cov @ w
    port_var = float(w @ sigma_w)
    sigma_p = float(np.sqrt(max(0.0, port_var)))

    if np.isclose(sigma_p, 0.0, atol=1e-15):
        zeros = pd.Series(np.zeros(len(assets), dtype=float), index=assets)
        nans = pd.Series(np.full(len(assets), np.nan, dtype=float), index=assets)
        return RiskAttributionResult(
            weights=w_series,
            mctr=zeros.rename("MCTR"),
            ctr=zeros.rename("CTR"),
            pcr=nans.rename("PCR"),
            portfolio_volatility=0.0,
        )

    mctr_arr = sigma_w / sigma_p
    ctr_arr = w * mctr_arr
    pcr_arr = ctr_arr / sigma_p

    return RiskAttributionResult(
        weights=w_series,
        mctr=pd.Series(mctr_arr, index=assets, name="MCTR"),
        ctr=pd.Series(ctr_arr, index=assets, name="CTR"),
        pcr=pd.Series(pcr_arr, index=assets, name="PCR"),
        portfolio_volatility=sigma_p,
    )


def _capture_ratio(
    port_sub: np.ndarray,
    bench_sub: np.ndarray,
) -> float:
    """Compute per-period geometric capture ratio on up or down benchmark days."""
    if len(bench_sub) == 0:
        return float("nan")
    n = float(len(bench_sub))
    g_p = float(np.prod(1.0 + port_sub))
    g_b = float(np.prod(1.0 + bench_sub))
    if g_p <= 0.0 or g_b <= 0.0:
        b_mean = float(np.mean(bench_sub))
        return float(np.mean(port_sub) / b_mean) if not np.isclose(b_mean, 0.0) else float("nan")
    p_geo = g_p ** (1.0 / n) - 1.0
    b_geo = g_b ** (1.0 / n) - 1.0
    if np.isclose(b_geo, 0.0, atol=1e-15):
        return float("nan")
    return float(p_geo / b_geo)


def compute_benchmark_attribution(
    portfolio_returns: pd.Series,
    benchmark_returns: pd.Series,
    rf: float = DEFAULT_RISK_FREE_RATE,
    trading_days: int = TRADING_DAYS,
) -> BenchmarkAttributionResult:
    """Compute Beta, annualised Jensen's Alpha, R^2, Tracking Error, IR, and Capture Ratios."""
    aligned = pd.concat(
        [portfolio_returns.rename("portfolio"), benchmark_returns.rename("benchmark")],
        axis=1,
        join="inner",
    ).dropna()

    n_obs = len(aligned)
    if n_obs < 2:
        raise ValueError(
            "At least 2 overlapping observations are required for benchmark attribution."
        )

    r_p = aligned["portfolio"].to_numpy(dtype=float)
    r_b = aligned["benchmark"].to_numpy(dtype=float)
    rf_daily = daily_risk_free_rate(rf, trading_days)

    r_p_ex = r_p - rf_daily
    r_b_ex = r_b - rf_daily

    var_b = float(np.var(r_b_ex, ddof=1))
    if np.isclose(var_b, 0.0, atol=1e-15):
        beta = float("nan")
        alpha_ann = float("nan")
        r_squared = float("nan")
    else:
        cov_pb = float(np.cov(r_p_ex, r_b_ex, ddof=1)[0, 1])
        beta = cov_pb / var_b
        alpha_daily = float(np.mean(r_p_ex) - beta * np.mean(r_b_ex))
        alpha_ann = alpha_daily * float(trading_days)
        var_p = float(np.var(r_p_ex, ddof=1))
        if np.isclose(var_p, 0.0, atol=1e-15):
            r_squared = 0.0
        else:
            corr = cov_pb / np.sqrt(var_p * var_b)
            r_squared = float(np.clip(corr**2, 0.0, 1.0))

    active = r_p - r_b
    te_daily = float(np.std(active, ddof=1))
    tracking_error = te_daily * np.sqrt(float(trading_days))
    if np.isclose(tracking_error, 0.0, atol=1e-15):
        info_ratio = float("nan")
    else:
        info_ratio = float((np.mean(active) * float(trading_days)) / tracking_error)

    up_mask = r_b > 0.0
    down_mask = r_b < 0.0

    up_capture = _capture_ratio(r_p[up_mask], r_b[up_mask])
    down_capture = _capture_ratio(r_p[down_mask], r_b[down_mask])

    return BenchmarkAttributionResult(
        beta=float(beta),
        jensens_alpha=float(alpha_ann),
        r_squared=float(r_squared),
        tracking_error=float(tracking_error),
        information_ratio=float(info_ratio),
        up_capture=float(up_capture),
        down_capture=float(down_capture),
        n_observations=n_obs,
        n_up_days=int(np.sum(up_mask)),
        n_down_days=int(np.sum(down_mask)),
    )
