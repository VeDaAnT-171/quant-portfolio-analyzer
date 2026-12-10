"""Deterministic unit tests for return metrics, CAGR, and rolling return series."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from quant_analyzer.engine.returns import (
    annualized_mean_return,
    cagr,
    compute_log_returns,
    compute_simple_returns,
    cumulative_return,
    summarize_returns,
)


def test_deterministic_cagr_and_cumulative_return() -> None:
    dates = pd.bdate_range("2022-01-03", periods=504)
    daily_rate = (1.21 ** (1.0 / 504.0)) - 1.0
    returns = pd.Series(np.full(504, daily_rate), index=dates)

    assert cumulative_return(returns) == pytest.approx(0.21, rel=1e-10)
    assert cagr(returns, trading_days=252) == pytest.approx(0.10, rel=1e-10)
    assert annualized_mean_return(returns, trading_days=252) == pytest.approx(
        daily_rate * 252.0, rel=1e-12
    )


def test_simple_and_log_returns_exact_relationship() -> None:
    dates = pd.bdate_range("2024-01-01", periods=6)
    prices = pd.DataFrame(
        {
            "A": [100.0, 105.0, 102.9, 110.0, 108.0, 115.0],
            "B": [200.0, 198.0, 202.0, 204.0, 200.0, 210.0],
        },
        index=dates,
    )
    simple = compute_simple_returns(prices)
    log_ret = compute_log_returns(prices)

    assert len(simple) == 5
    np.testing.assert_allclose(log_ret.to_numpy(), np.log1p(simple.to_numpy()), atol=1e-12)


def test_rolling_returns_windows() -> None:
    dates = pd.bdate_range("2023-01-02", periods=300)
    returns = pd.Series(np.full(300, 0.001), index=dates)

    summary = summarize_returns(returns, trading_days=252)
    assert summary.n_observations == 300
    assert summary.rolling_60d.iloc[:59].isna().all()
    assert summary.rolling_60d.iloc[59] == pytest.approx((1.001**60) - 1.0, rel=1e-10)
    assert summary.rolling_252d.iloc[:251].isna().all()
    assert summary.rolling_252d.iloc[251] == pytest.approx((1.001**252) - 1.0, rel=1e-10)


def test_returns_validation_errors() -> None:
    with pytest.raises(ValueError, match="at least 2"):
        compute_simple_returns(pd.Series([100.0]))

    with pytest.raises(ValueError, match="strictly positive"):
        compute_log_returns(pd.Series([100.0, -5.0, 102.0]))

    with pytest.raises(ValueError, match="empty"):
        cagr(pd.Series(dtype=float))
