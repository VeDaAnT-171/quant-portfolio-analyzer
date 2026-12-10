"""Deterministic unit tests for the portfolio simulation, drift, and cost engine."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from quant_analyzer.engine.portfolio import simulate_portfolio


def _make_price_frame(dates: pd.DatetimeIndex, data: dict[str, list[float]]) -> pd.DataFrame:
    return pd.DataFrame(data, index=dates, dtype=float)


def test_buy_and_hold_weight_drift_and_zero_costs() -> None:
    dates = pd.to_datetime(["2024-01-01", "2024-01-02", "2024-01-03"])
    prices = _make_price_frame(
        dates,
        {
            "A": [100.0, 120.0, 120.0],  # +20% on day 1, 0% on day 2
            "B": [100.0, 90.0, 90.0],    # -10% on day 1, 0% on day 2
        },
    )
    res = simulate_portfolio(
        prices=prices,
        target_weights={"A": 0.5, "B": 0.5},
        initial_capital=1_000_000.0,
        rebalance_freq="none",
        transaction_cost_bps=20.0,
    )

    # Day 1 drifted weights: w_A = 0.5*1.2 / (0.5*1.2 + 0.5*0.9) = 0.6/1.05 = 4/7
    expected_w_a = 0.60 / 1.05
    expected_w_b = 0.45 / 1.05
    assert res.weight_history.iloc[1]["A"] == pytest.approx(expected_w_a, rel=1e-12)
    assert res.weight_history.iloc[1]["B"] == pytest.approx(expected_w_b, rel=1e-12)

    # Weights always sum to 1.0
    np.testing.assert_allclose(res.weight_history.sum(axis=1).to_numpy(), 1.0, atol=1e-12)

    # Zero turnover & transaction costs under Buy & Hold
    assert res.cumulative_turnover == 0.0
    assert res.total_transaction_cost == 0.0
    assert res.rebalance_dates == []
    pd.testing.assert_series_equal(res.net_returns, res.gross_returns, check_names=False)
    pd.testing.assert_series_equal(
        res.portfolio_value, res.gross_portfolio_value, check_names=False
    )
    assert res.final_value == pytest.approx(1_050_000.0, rel=1e-12)


def test_monthly_rebalance_deducts_exact_turnover_transaction_cost() -> None:
    dates = pd.to_datetime(["2024-01-30", "2024-01-31", "2024-02-01"])
    prices = _make_price_frame(
        dates,
        {
            "A": [100.0, 200.0, 200.0],  # +100% before Feb 1, flat on Feb 1
            "B": [100.0, 100.0, 100.0],  # flat throughout
        },
    )
    res = simulate_portfolio(
        prices=prices,
        target_weights={"A": 0.5, "B": 0.5},
        initial_capital=1_000_000.0,
        rebalance_freq="monthly",
        transaction_cost_bps=20.0,
    )

    # On 2024-01-31: V_pre = 1,500,000; drifted weights = [2/3, 1/3]
    # On 2024-02-01 (new month): 0% market return, rebalance from [2/3, 1/3] -> [0.5, 0.5]
    # One-way turnover = 0.5 * (|0.5 - 2/3| + |0.5 - 1/3|) = 1/6
    # Cost = 1,500,000 * (1/6) * 0.0020 = 500.0
    expected_turnover = 1.0 / 6.0
    expected_cost = 1_500_000.0 * expected_turnover * (20.0 / 10_000.0)

    assert res.rebalance_dates == [pd.Timestamp("2024-02-01")]
    assert res.cumulative_turnover == pytest.approx(expected_turnover, rel=1e-12)
    assert res.total_transaction_cost == pytest.approx(expected_cost, rel=1e-12)
    assert res.final_gross_value == pytest.approx(1_500_000.0, rel=1e-12)
    assert res.final_value == pytest.approx(1_500_000.0 - expected_cost, rel=1e-12)
    assert res.weight_history.loc[pd.Timestamp("2024-02-01"), "A"] == pytest.approx(0.5, rel=1e-12)
    assert res.weight_history.loc[pd.Timestamp("2024-02-01"), "B"] == pytest.approx(0.5, rel=1e-12)


@pytest.mark.parametrize(
    ("freq", "expected_count"),
    [
        ("none", 0),
        ("monthly", 11),
        ("quarterly", 3),
        ("annually", 0),
    ],
)
def test_rebalance_schedule_counts_across_one_year(
    freq: str,
    expected_count: int,
) -> None:
    dates = pd.bdate_range("2024-01-02", "2024-12-31")
    rng = np.random.default_rng(42)
    rets = rng.normal(0.0005, 0.01, size=(len(dates), 3))
    prices_arr = 100.0 * np.cumprod(1.0 + rets, axis=0)
    prices = pd.DataFrame(prices_arr, index=dates, columns=["A", "B", "C"])

    res = simulate_portfolio(
        prices=prices,
        target_weights=[0.4, 0.3, 0.3],
        rebalance_freq=freq,  # type: ignore[arg-type]
        transaction_cost_bps=20.0,
    )
    assert len(res.rebalance_dates) == expected_count
    np.testing.assert_allclose(res.weight_history.sum(axis=1).to_numpy(), 1.0, atol=1e-12)


def test_annual_rebalance_triggers_across_year_boundary() -> None:
    dates = pd.bdate_range("2023-12-20", "2024-01-10")
    prices = pd.DataFrame(
        {
            "A": np.linspace(100.0, 120.0, len(dates)),
            "B": np.linspace(100.0, 95.0, len(dates)),
        },
        index=dates,
    )
    res = simulate_portfolio(
        prices=prices,
        target_weights={"A": 0.5, "B": 0.5},
        rebalance_freq="annually",
        transaction_cost_bps=15.0,
    )
    assert len(res.rebalance_dates) == 1
    assert res.rebalance_dates[0].year == 2024


def test_portfolio_validation_errors() -> None:
    dates = pd.bdate_range("2024-01-01", periods=5)
    prices = pd.DataFrame({"A": [100, 101, 102, 103, 104], "B": [50, 51, 52, 53, 54]}, index=dates)

    with pytest.raises(ValueError, match="sum to 1.0"):
        simulate_portfolio(prices, {"A": 0.6, "B": 0.6})

    with pytest.raises(ValueError, match="non-negative"):
        simulate_portfolio(prices, {"A": 1.2, "B": -0.2})

    with pytest.raises(ValueError, match="strictly positive"):
        bad_prices = prices.copy()
        bad_prices.iloc[2, 0] = 0.0
        simulate_portfolio(bad_prices, {"A": 0.5, "B": 0.5})
