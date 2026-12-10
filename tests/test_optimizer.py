"""Deterministic unit tests for SLSQP portfolio optimization and stress testing."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from quant_analyzer.engine.optimizer import (
    run_optimization_suite,
    run_stress_tests,
)


def _synthetic_asset_returns(n_days: int = 500, seed: int = 42) -> pd.DataFrame:
    dates = pd.bdate_range("2021-01-01", periods=n_days)
    rng = np.random.default_rng(seed)
    means = np.array([0.0008, 0.0006, 0.00045, 0.00026])
    vols = np.array([0.018, 0.014, 0.009, 0.0015])
    corr = np.array(
        [
            [1.0, 0.6, -0.1, 0.05],
            [0.6, 1.0, -0.05, 0.02],
            [-0.1, -0.05, 1.0, 0.1],
            [0.05, 0.02, 0.1, 1.0],
        ]
    )
    cov = np.outer(vols, vols) * corr
    samples = rng.multivariate_normal(means, cov, size=n_days)
    return pd.DataFrame(samples, index=dates, columns=["EQ_A", "EQ_B", "GOLD", "LIQ"])


@pytest.mark.parametrize("max_weight", [1.0, 0.40])
def test_optimized_portfolios_respect_sum_and_bounds_invariants(max_weight: float) -> None:
    asset_rets = _synthetic_asset_returns()
    current_w = {"EQ_A": 0.35, "EQ_B": 0.30, "GOLD": 0.20, "LIQ": 0.15}

    suite = run_optimization_suite(
        asset_returns=asset_rets,
        current_weights=current_w,
        rf=0.065,
        max_weight=max_weight,
        n_frontier_points=30,
        cov_method="ledoit_wolf",
    )

    for port in (suite.current, suite.max_sharpe, suite.min_volatility, suite.risk_parity):
        w = port.weights.to_numpy(dtype=float)
        assert float(np.sum(w)) == pytest.approx(1.0, abs=1e-9)
        assert np.all(w >= -1e-9)
        assert np.all(w <= max_weight + 1e-9)

    # Optimality checks across strategies
    assert suite.min_volatility.volatility <= suite.current.volatility + 1e-9
    assert suite.min_volatility.volatility <= suite.max_sharpe.volatility + 1e-9
    assert suite.min_volatility.volatility <= suite.risk_parity.volatility + 1e-9

    assert suite.max_sharpe.sharpe_ratio >= suite.min_volatility.sharpe_ratio - 1e-7
    assert suite.max_sharpe.sharpe_ratio >= suite.risk_parity.sharpe_ratio - 1e-7
    assert suite.max_sharpe.sharpe_ratio >= suite.current.sharpe_ratio - 1e-7

    # Unconstrained Risk Parity achieves equalized PCR (~ 0.25 per asset)
    if max_weight == 1.0:
        target_pcr = 1.0 / 4.0
        np.testing.assert_allclose(suite.risk_parity.pcr.to_numpy(), target_pcr, atol=1e-4)

    assert len(suite.frontier) >= 10
    assert list(suite.weights_table().columns) == [
        "Current Portfolio",
        "Max Sharpe",
        "Min Volatility",
        "Risk Parity",
    ]


def test_infeasible_max_weight_raises_value_error() -> None:
    asset_rets = _synthetic_asset_returns()
    with pytest.raises(ValueError, match="Infeasible bounds"):
        run_optimization_suite(
            asset_returns=asset_rets,
            current_weights=[0.25, 0.25, 0.25, 0.25],
            max_weight=0.20,
        )


def test_stress_tests_cover_covid_2022_and_worst_30d_window() -> None:
    dates = pd.bdate_range("2020-01-01", "2023-01-01")
    rets = pd.Series(np.full(len(dates), 0.0005), index=dates)
    # Inject deep shock in March 2020 and moderate shock in Q1 2022
    rets.loc["2020-03-02":"2020-03-31"] = -0.02
    rets.loc["2022-02-01":"2022-03-15"] = -0.005

    bench = rets * 1.1
    stress = run_stress_tests(rets, benchmark_returns=bench)
    by_name = {s.scenario: s for s in stress}

    covid = by_name["COVID-19 Crash (Feb-Apr 2020)"]
    assert covid.covered is True
    assert covid.portfolio_return < -0.20
    assert covid.portfolio_max_drawdown < -0.20

    rate_hike = by_name["2022 Global Rate-Hike Drawdown (Jan-Jun 2022)"]
    assert rate_hike.covered is True
    assert rate_hike.portfolio_max_drawdown < 0.0

    worst_30 = by_name["Worst Rolling 30-Day Window"]
    assert worst_30.covered is True
    assert worst_30.trading_days == 30
    assert worst_30.portfolio_return < covid.portfolio_return + 0.05

    # Sample outside 2020/2022 windows marks historical events as uncovered
    short_stress = run_stress_tests(rets.loc["2021-01-01":"2021-06-30"])
    assert short_stress[0].covered is False
    assert short_stress[1].covered is False
    assert short_stress[2].covered is True
