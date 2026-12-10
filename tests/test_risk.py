"""Deterministic unit tests for risk metrics, hedged zero-vol pair, drawdowns, and VaR/CVaR."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from quant_analyzer.engine.risk import (
    annualized_volatility,
    calmar_ratio,
    compute_drawdowns,
    compute_tail_risk,
    estimate_covariance,
    portfolio_volatility,
    probabilistic_sharpe_ratio,
    sharpe_ratio,
    sortino_ratio,
)


def test_perfectly_negatively_correlated_equal_vol_pair_has_zero_volatility() -> None:
    dates = pd.bdate_range("2023-01-02", periods=252)
    rng = np.random.default_rng(7)
    r_a = rng.normal(0.0, 0.015, size=len(dates))
    r_b = -r_a  # rho == -1.0, sigma_A == sigma_B

    asset_rets = pd.DataFrame({"A": r_a, "B": r_b}, index=dates)
    weights = np.array([0.5, 0.5])
    port_rets = pd.Series(asset_rets.to_numpy() @ weights, index=dates)

    assert annualized_volatility(port_rets) == pytest.approx(0.0, abs=1e-12)

    sample_cov = estimate_covariance(asset_rets, method="sample", annualize=True)
    assert portfolio_volatility(weights, sample_cov) == pytest.approx(0.0, abs=1e-12)

    lw_cov = estimate_covariance(asset_rets, method="ledoit_wolf", annualize=True)
    eigvals = np.linalg.eigvalsh(lw_cov.to_numpy())
    assert np.all(eigvals >= -1e-12)
    assert np.isnan(sharpe_ratio(port_rets, rf=0.065))


def test_monotonically_increasing_series_has_zero_drawdown() -> None:
    dates = pd.bdate_range("2024-01-01", periods=100)
    values = pd.Series(np.linspace(1_000_000.0, 1_300_000.0, len(dates)), index=dates)
    rets = values.pct_change().dropna()

    dd = compute_drawdowns(rets, portfolio_value=values)
    assert dd.max_drawdown == 0.0
    assert dd.ulcer_index == 0.0
    assert dd.max_recovery_duration_days == 0
    assert dd.peak_date is None
    assert dd.trough_date is None
    assert dd.recovery_date is None
    assert dd.is_ongoing is False
    assert (dd.underwater == 0.0).all()
    assert np.isnan(calmar_ratio(rets, portfolio_value=values))


def test_drawdown_peak_trough_recovery_and_ulcer_index() -> None:
    dates = pd.bdate_range("2024-01-01", periods=7)
    # Peak=120 (idx 1), Trough=90 (idx 2, -25%), Recovery=120 (idx 4), Ongoing -20% at idx 6
    values = pd.Series([100.0, 120.0, 90.0, 96.0, 120.0, 125.0, 100.0], index=dates)
    rets = values.pct_change().dropna()

    dd = compute_drawdowns(rets, portfolio_value=values)
    assert dd.max_drawdown == pytest.approx(-0.25, rel=1e-12)
    assert dd.peak_date == dates[1]
    assert dd.trough_date == dates[2]
    assert dd.recovery_date == dates[4]
    assert dd.is_ongoing is False
    assert dd.max_recovery_duration_days == 3  # idx 1 -> idx 4

    expected_uw = np.array([0.0, 0.0, -0.25, -0.20, 0.0, 0.0, -0.20])
    np.testing.assert_allclose(dd.underwater.to_numpy(), expected_uw, atol=1e-12)
    assert dd.ulcer_index == pytest.approx(float(np.sqrt(np.mean(expected_uw**2))), rel=1e-12)


def test_tail_risk_var_cvar_and_cornish_fisher_ordering() -> None:
    dates = pd.bdate_range("2020-01-01", periods=1000)
    rng = np.random.default_rng(123)
    # Negatively skewed fat-tailed mixture
    base = rng.normal(0.0005, 0.01, size=1000)
    shocks = rng.choice([0.0, -0.06], size=1000, p=[0.98, 0.02])
    rets = pd.Series(base + shocks, index=dates)

    tail = compute_tail_risk(rets, confidence_levels=(0.95, 0.99))
    e95 = tail.entries[0.95]
    e99 = tail.entries[0.99]

    assert e95.historical_cvar <= e95.historical_var
    assert e99.historical_cvar <= e99.historical_var
    assert e95.parametric_cvar <= e95.parametric_var
    assert e99.parametric_cvar <= e99.parametric_var
    assert e99.historical_var <= e95.historical_var
    assert e99.parametric_var <= e95.parametric_var

    # Negatively skewed fat-tailed sample yields more severe CF VaR than Gaussian at 99%
    assert tail.skewness < 0.0
    assert tail.excess_kurtosis > 0.0
    assert e99.cornish_fisher_var < e99.parametric_var

    df = tail.to_dataframe()
    assert list(df["Confidence"]) == ["95%", "99%"]


def test_sharpe_sortino_and_psr_properties() -> None:
    dates = pd.bdate_range("2021-01-01", periods=500)
    rng = np.random.default_rng(99)
    rets = pd.Series(rng.normal(0.001, 0.01, size=500), index=dates)

    sr = sharpe_ratio(rets, rf=0.065)
    sortino = sortino_ratio(rets, rf=0.065)
    assert np.isfinite(sr) and sr > 0.0
    assert np.isfinite(sortino) and sortino > 0.0

    # PSR against exact observed Sharpe equals 0.5
    psr_at_observed = probabilistic_sharpe_ratio(rets, benchmark_sharpe=sr, rf=0.065)
    assert psr_at_observed == pytest.approx(0.5, abs=1e-6)

    # PSR against 0.0 is strictly > 0.5 for positive-Sharpe sample
    psr_vs_zero = probabilistic_sharpe_ratio(rets, benchmark_sharpe=0.0, rf=0.065)
    assert 0.5 < psr_vs_zero <= 1.0
