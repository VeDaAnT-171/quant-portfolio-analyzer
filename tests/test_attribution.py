"""Deterministic unit tests for Euler risk decomposition and benchmark attribution."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from quant_analyzer.engine.attribution import (
    compute_benchmark_attribution,
    compute_risk_attribution,
)
from quant_analyzer.engine.returns import daily_risk_free_rate
from quant_analyzer.engine.risk import estimate_covariance


@pytest.mark.parametrize("cov_method", ["ledoit_wolf", "sample"])
def test_euler_pcr_sums_to_one_within_1e_9(cov_method: str) -> None:
    dates = pd.bdate_range("2022-01-03", periods=300)
    rng = np.random.default_rng(21)
    rets = pd.DataFrame(
        rng.normal([0.0006, 0.0004, 0.0003, 0.0002], [0.015, 0.012, 0.008, 0.004], size=(300, 4)),
        index=dates,
        columns=["EQ1", "EQ2", "GOLD", "LIQ"],
    )
    cov = estimate_covariance(rets, method=cov_method, annualize=True)  # type: ignore[arg-type]
    weights = pd.Series([0.35, 0.30, 0.20, 0.15], index=rets.columns)

    attr = compute_risk_attribution(weights=weights, cov_matrix=cov)

    assert float(attr.pcr.sum()) == pytest.approx(1.0, abs=1e-9)
    assert float(attr.ctr.sum()) == pytest.approx(attr.portfolio_volatility, abs=1e-12)
    np.testing.assert_allclose(
        (attr.weights * attr.mctr).to_numpy(),
        attr.ctr.to_numpy(),
        atol=1e-12,
    )


def test_ols_beta_jensens_alpha_and_capture_ratios() -> None:
    dates = pd.bdate_range("2023-01-02", periods=252)
    rng = np.random.default_rng(5)
    rf = 0.065
    rf_daily = daily_risk_free_rate(rf, 252)

    bench_rets = pd.Series(rng.normal(0.0005, 0.012, size=len(dates)), index=dates)
    true_beta = 1.4
    true_alpha_ann = 0.05
    alpha_daily = true_alpha_ann / 252.0

    # Exact linear CAPM DGP: r_p - rf_d = alpha_d + beta * (r_b - rf_d)
    port_rets = rf_daily + alpha_daily + true_beta * (bench_rets - rf_daily)

    res = compute_benchmark_attribution(port_rets, bench_rets, rf=rf, trading_days=252)
    assert res.beta == pytest.approx(true_beta, abs=1e-10)
    assert res.jensens_alpha == pytest.approx(true_alpha_ann, abs=1e-10)
    assert res.r_squared == pytest.approx(1.0, abs=1e-10)
    assert res.tracking_error > 0.0


def test_identical_benchmark_and_half_beta_capture_ratios() -> None:
    dates = pd.bdate_range("2023-01-02", periods=200)
    rng = np.random.default_rng(11)
    bench_rets = pd.Series(rng.normal(0.0004, 0.01, size=len(dates)), index=dates)

    same = compute_benchmark_attribution(bench_rets, bench_rets, rf=0.065)
    assert same.beta == pytest.approx(1.0, abs=1e-12)
    assert same.jensens_alpha == pytest.approx(0.0, abs=1e-12)
    assert same.tracking_error == pytest.approx(0.0, abs=1e-12)
    assert same.up_capture == pytest.approx(1.0, abs=1e-12)
    assert same.down_capture == pytest.approx(1.0, abs=1e-12)

    half_rets = 0.5 * bench_rets
    half_attr = compute_benchmark_attribution(half_rets, bench_rets, rf=0.065)
    assert half_attr.beta == pytest.approx(0.5, abs=1e-12)
    assert half_attr.up_capture == pytest.approx(0.5, rel=1e-3)
    assert half_attr.down_capture == pytest.approx(0.5, rel=1e-3)
