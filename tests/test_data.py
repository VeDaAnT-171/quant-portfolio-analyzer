"""Unit tests for mocked yfinance loader, Parquet cache TTL, alignment, and facade."""

from __future__ import annotations

import os
import time
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

from quant_analyzer import PortfolioAnalyzer
from quant_analyzer.data.cache import (
    EmptyDateRangeError,
    InvalidTickerError,
    ParquetMarketCache,
    align_price_series,
)
from quant_analyzer.data.loader import MarketDataLoader


def _mock_yf_multi_frame(tickers: list[str], dates: pd.DatetimeIndex) -> pd.DataFrame:
    """Create a MultiIndex DataFrame mimicking ``yfinance.download(..., auto_adjust=True)``."""
    arrays = []
    for field in ("Close", "Open", "Volume"):
        for ticker in tickers:
            arrays.append((field, ticker))
    cols = pd.MultiIndex.from_tuples(arrays, names=["Price", "Ticker"])
    rng = np.random.default_rng(17)
    data = {}
    for field, ticker in arrays:
        if field == "Volume":
            data[(field, ticker)] = rng.integers(1000, 5000, size=len(dates)).astype(float)
        else:
            base = 100.0 + hash(ticker) % 50
            data[(field, ticker)] = base * np.cumprod(1.0 + rng.normal(0.0005, 0.01, len(dates)))
    return pd.DataFrame(data, index=dates, columns=cols)


def test_loader_mocks_yfinance_and_uses_parquet_cache(tmp_path: Path) -> None:
    dates = pd.bdate_range("2023-01-02", "2023-03-31")
    tickers = ["HDFCBANK.NS", "TCS.NS"]
    mock_df = _mock_yf_multi_frame(tickers, dates)

    loader = MarketDataLoader(cache_dir=tmp_path, ttl_hours=24.0)

    with patch("quant_analyzer.data.loader.yf.download", return_value=mock_df) as mock_dl:
        first = loader.fetch_adjusted_close(tickers, "2023-01-01", "2023-04-01")
        assert mock_dl.call_count == 1
        assert list(first.columns) == tickers
        assert len(first) == len(dates)

        # Second call within TTL hits Parquet cache without calling yfinance.download
        second = loader.fetch_adjusted_close(tickers, "2023-01-01", "2023-04-01")
        assert mock_dl.call_count == 1
        pd.testing.assert_frame_equal(first, second)


def test_parquet_cache_ttl_expiry_and_range_miss(tmp_path: Path) -> None:
    dates = pd.bdate_range("2023-01-02", "2023-03-31")
    series = pd.Series(np.linspace(100.0, 120.0, len(dates)), index=dates, name="^NSEI")
    cache = ParquetMarketCache(cache_dir=tmp_path, ttl_hours=24.0)
    path = cache.put("^NSEI", series, "2023-01-01", "2023-04-01")

    # Range outside cached bounds returns None
    assert cache.get("^NSEI", "2022-01-01", "2023-04-01") is None
    assert cache.get("^NSEI", "2023-01-05", "2023-03-20") is not None

    # Expire file mtime past 24 hours
    old_time = time.time() - 25.0 * 3600.0
    os.utime(path, (old_time, old_time))
    assert cache.get("^NSEI", "2023-01-01", "2023-04-01") is None


def test_loader_raises_clear_errors_on_invalid_inputs(tmp_path: Path) -> None:
    loader = MarketDataLoader(cache_dir=tmp_path, max_retries=1)

    with pytest.raises(EmptyDateRangeError, match="strictly earlier"):
        loader.fetch_adjusted_close(["TCS.NS"], "2024-05-01", "2024-01-01")

    with pytest.raises(InvalidTickerError, match="non-empty"):
        loader.fetch_adjusted_close([], "2024-01-01", "2024-05-01")

    with (
        patch("quant_analyzer.data.loader.yf.download", return_value=pd.DataFrame()),
        pytest.raises(EmptyDateRangeError),
    ):
        loader.fetch_adjusted_close(["BAD.NS"], "2024-01-01", "2024-05-01")


def test_loader_recovers_from_partial_batch_failure(tmp_path: Path) -> None:
    dates = pd.bdate_range("2024-01-02", "2024-02-28")
    partial_df = _mock_yf_multi_frame(["HDFCBANK.NS"], dates)
    fallback_df = _mock_yf_multi_frame(["^NSEI"], dates)

    loader = MarketDataLoader(cache_dir=tmp_path, max_retries=1)
    with patch(
        "quant_analyzer.data.loader.yf.download",
        side_effect=[partial_df, fallback_df],
    ) as mock_dl:
        prices = loader.fetch_adjusted_close(["HDFCBANK.NS", "^NSEI"], "2024-01-01", "2024-03-01")
        assert mock_dl.call_count == 2
        assert list(prices.columns) == ["HDFCBANK.NS", "^NSEI"]
        assert len(prices) == len(dates)


def test_calendar_alignment_inner_vs_capped_ffill() -> None:
    dates = pd.bdate_range("2024-01-01", periods=12)
    s1 = pd.Series(np.linspace(100.0, 111.0, 12), index=dates, name="A")
    # Asset B misses 2 consecutive days (idx 2,3) and 4 consecutive days (idx 6,7,8,9)
    mask = np.ones(12, dtype=bool)
    mask[[2, 3, 6, 7, 8, 9]] = False
    s2 = pd.Series(np.linspace(200.0, 211.0, 12)[mask], index=dates[mask], name="B")

    inner_df = align_price_series({"A": s1, "B": s2}, alignment="inner")
    assert len(inner_df) == 6

    ffill_df = align_price_series({"A": s1, "B": s2}, alignment="ffill", max_ffill_days=3)
    # 2-day gap is forward-filled (+2 rows -> 8 rows), 4-day gap drops the 4th missing day (idx 9)!
    assert len(ffill_df) == 11
    assert dates[9] not in ffill_df.index


def test_portfolio_analyzer_facade_end_to_end() -> None:
    dates = pd.bdate_range("2022-01-03", periods=260)
    rng = np.random.default_rng(101)
    rets = rng.normal([0.0007, 0.0005, 0.0003], [0.015, 0.011, 0.004], size=(260, 3))
    prices = pd.DataFrame(
        100.0 * np.cumprod(1.0 + rets, axis=0),
        index=dates,
        columns=["EQ1", "EQ2", "GOLD"],
    )
    bench = pd.Series(
        1000.0 * np.cumprod(1.0 + rng.normal(0.0005, 0.012, size=260)),
        index=dates,
        name="^NSEI",
    )

    result = PortfolioAnalyzer.from_prices(
        prices=prices,
        weights={"EQ1": 0.45, "EQ2": 0.35, "GOLD": 0.20},
        benchmark_prices=bench,
        rebalance_freq="quarterly",
        transaction_cost_bps=20.0,
    ).run()

    assert result.return_summary.n_observations == 259
    assert float(result.risk_attribution.pcr.sum()) == pytest.approx(1.0, abs=1e-9)
    assert result.benchmark is not None
    assert result.benchmark_attribution is not None
    assert len(result.stress_tests) >= 1
    assert float(result.optimization.max_sharpe.weights.sum()) == pytest.approx(1.0, abs=1e-9)
