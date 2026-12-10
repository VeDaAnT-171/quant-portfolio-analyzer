"""Market data ingestion via yfinance with retry, validation, and Parquet caching."""

from __future__ import annotations

import time
from collections.abc import Sequence
from datetime import date, datetime
from pathlib import Path

import pandas as pd
import yfinance as yf

from quant_analyzer.config import (
    DEFAULT_BENCHMARK,
    DEFAULT_CACHE_DIR,
    DEFAULT_CACHE_TTL_HOURS,
    DEFAULT_MAX_FFILL_DAYS,
    AlignmentMode,
)
from quant_analyzer.data.cache import (
    EmptyDateRangeError,
    InvalidTickerError,
    MarketDataError,
    ParquetMarketCache,
    align_price_series,
    normalize_price_series,
)


def _format_date(value: str | date | datetime | pd.Timestamp) -> str:
    """Validate and format a date-like input as ``YYYY-MM-DD``."""
    try:
        ts = pd.Timestamp(value)
    except Exception as exc:
        raise EmptyDateRangeError(f"Invalid date value: {value!r}") from exc
    if pd.isna(ts):
        raise EmptyDateRangeError(f"Invalid NaT date value: {value!r}")
    return ts.strftime("%Y-%m-%d")


def _extract_ticker_close_map(
    raw: pd.DataFrame,
    tickers: Sequence[str],
) -> dict[str, pd.Series]:
    """Extract per-ticker Close/Adj-Close series from diverse yfinance output layouts."""
    if raw is None or raw.empty:
        return {}

    extracted: dict[str, pd.Series] = {}

    if isinstance(raw.columns, pd.MultiIndex):
        level0 = raw.columns.get_level_values(0)
        level1 = raw.columns.get_level_values(1)

        price_field: str | None = None
        for candidate in ("Close", "Adj Close"):
            if candidate in level0:
                price_field = candidate
                break

        if price_field is not None:
            sub = raw[price_field]
            for ticker in tickers:
                if ticker in sub.columns:
                    extracted[ticker] = normalize_price_series(sub[ticker], name=ticker)
            return extracted

        # Fallback for group_by="ticker" layout: (Ticker, PriceField)
        for ticker in tickers:
            if ticker in level0:
                ticker_frame = raw[ticker]
                for candidate in ("Close", "Adj Close"):
                    if candidate in ticker_frame.columns:
                        extracted[ticker] = normalize_price_series(
                            ticker_frame[candidate], name=ticker
                        )
                        break
            elif ticker in level1:
                for candidate in ("Close", "Adj Close"):
                    if (candidate, ticker) in raw.columns:
                        extracted[ticker] = normalize_price_series(
                            raw[(candidate, ticker)], name=ticker
                        )
                        break
        return extracted

    # Single-level DataFrame layout
    if len(tickers) == 1:
        ticker = tickers[0]
        for candidate in ("Close", "Adj Close", ticker):
            if candidate in raw.columns:
                extracted[ticker] = normalize_price_series(raw[candidate], name=ticker)
                return extracted
        return extracted

    for ticker in tickers:
        if ticker in raw.columns:
            extracted[ticker] = normalize_price_series(raw[ticker], name=ticker)

    return extracted


class MarketDataLoader:
    """Historical Adjusted Close loader backed by yfinance and local Parquet caching."""

    def __init__(
        self,
        cache: ParquetMarketCache | None = None,
        cache_dir: Path | str = DEFAULT_CACHE_DIR,
        ttl_hours: float = DEFAULT_CACHE_TTL_HOURS,
        max_retries: int = 3,
        retry_backoff_seconds: float = 1.0,
    ) -> None:
        if max_retries < 1:
            raise ValueError(f"max_retries must be >= 1, got {max_retries}.")
        self.cache = cache or ParquetMarketCache(cache_dir=cache_dir, ttl_hours=ttl_hours)
        self.max_retries = max_retries
        self.retry_backoff_seconds = retry_backoff_seconds

    def _download_with_retry(
        self,
        tickers: Sequence[str],
        start_str: str,
        end_str: str,
    ) -> pd.DataFrame:
        """Invoke ``yfinance.download`` with exponential backoff retry."""
        last_exc: Exception | None = None
        tickers_arg: str | list[str] = tickers[0] if len(tickers) == 1 else list(tickers)

        for attempt in range(self.max_retries):
            try:
                raw = yf.download(
                    tickers=tickers_arg,
                    start=start_str,
                    end=end_str,
                    auto_adjust=True,
                    progress=False,
                    threads=False,
                )
                if raw is not None and not raw.empty:
                    return raw
                last_exc = EmptyDateRangeError(
                    f"No price data returned for {list(tickers)} between {start_str} and {end_str}."
                )
            except MarketDataError:
                raise
            except Exception as exc:
                last_exc = exc

            if attempt < self.max_retries - 1 and self.retry_backoff_seconds > 0:
                time.sleep(self.retry_backoff_seconds * (2**attempt))

        if isinstance(last_exc, MarketDataError):
            raise last_exc
        raise MarketDataError(
            f"Failed to download market data for {list(tickers)} after "
            f"{self.max_retries} attempts: {last_exc}"
        ) from last_exc

    def fetch_adjusted_close(
        self,
        tickers: Sequence[str],
        start_date: str | date | datetime | pd.Timestamp,
        end_date: str | date | datetime | pd.Timestamp,
        alignment: AlignmentMode = "inner",
        max_ffill_days: int = DEFAULT_MAX_FFILL_DAYS,
        use_cache: bool = True,
    ) -> pd.DataFrame:
        """Fetch aligned Adjusted Close prices for one or more Yahoo Finance tickers.

        Parameters
        ----------
        tickers:
            Sequence of valid Yahoo Finance ticker symbols.
        start_date, end_date:
            Inclusive start and exclusive/inclusive end bounds (``YYYY-MM-DD``).
        alignment:
            ``"inner"`` for same-exchange dates or ``"ffill"`` for cross-market alignment.
        max_ffill_days:
            Cap on consecutive forward-filled days when ``alignment="ffill"``.
        use_cache:
            Whether to read/write local Parquet cache files.

        Returns
        -------
        pd.DataFrame
            Aligned Adjusted Close prices with one column per requested ticker.
        """
        cleaned_tickers = list(dict.fromkeys(t.strip() for t in tickers if t and t.strip()))
        if not cleaned_tickers:
            raise InvalidTickerError("At least one non-empty ticker symbol is required.")

        start_str = _format_date(start_date)
        end_str = _format_date(end_date)
        if pd.Timestamp(start_str) >= pd.Timestamp(end_str):
            raise EmptyDateRangeError(
                f"start_date ({start_str}) must be strictly earlier than end_date ({end_str})."
            )

        series_map: dict[str, pd.Series] = {}
        missing_tickers: list[str] = []

        for ticker in cleaned_tickers:
            cached = self.cache.get(ticker, start_str, end_str) if use_cache else None
            if cached is not None and len(cached) >= 2:
                series_map[ticker] = cached
            else:
                missing_tickers.append(ticker)

        if missing_tickers:
            raw = self._download_with_retry(missing_tickers, start_str, end_str)
            downloaded = _extract_ticker_close_map(raw, missing_tickers)

            incomplete = [
                ticker
                for ticker in missing_tickers
                if ticker not in downloaded or len(downloaded[ticker]) < 2
            ]
            if incomplete and len(missing_tickers) > 1:
                for ticker in incomplete:
                    try:
                        single_raw = self._download_with_retry([ticker], start_str, end_str)
                    except MarketDataError:
                        continue
                    single_map = _extract_ticker_close_map(single_raw, [ticker])
                    if ticker in single_map and len(single_map[ticker]) >= 2:
                        downloaded[ticker] = single_map[ticker]

            invalid = [
                ticker
                for ticker in missing_tickers
                if ticker not in downloaded or len(downloaded[ticker]) < 2
            ]
            if invalid:
                raise InvalidTickerError(
                    f"Invalid ticker(s) or insufficient price history for: {invalid} "
                    f"in range {start_str} to {end_str}."
                )

            for ticker in missing_tickers:
                series = downloaded[ticker]
                if (series <= 0.0).any():
                    raise InvalidTickerError(
                        f"Ticker '{ticker}' contains non-positive prices and cannot be used."
                    )
                if use_cache:
                    self.cache.put(ticker, series, start_str, end_str)
                series_map[ticker] = series

        ordered_map = {ticker: series_map[ticker] for ticker in cleaned_tickers}
        aligned = align_price_series(
            ordered_map,
            alignment=alignment,
            max_ffill_days=max_ffill_days,
        )
        if len(aligned) < 2:
            raise EmptyDateRangeError(
                f"Need at least 2 aligned trading days for return computation, got {len(aligned)}."
            )
        return aligned

    def load_portfolio_and_benchmark(
        self,
        tickers: Sequence[str],
        start_date: str | date | datetime | pd.Timestamp,
        end_date: str | date | datetime | pd.Timestamp,
        benchmark: str | None = DEFAULT_BENCHMARK,
        alignment: AlignmentMode = "inner",
        max_ffill_days: int = DEFAULT_MAX_FFILL_DAYS,
        use_cache: bool = True,
    ) -> tuple[pd.DataFrame, pd.Series | None]:
        """Fetch aligned asset prices alongside an optional benchmark price series."""
        cleaned_tickers = list(dict.fromkeys(t.strip() for t in tickers if t and t.strip()))
        bench_clean = benchmark.strip() if benchmark and benchmark.strip() else None

        if bench_clean is None:
            prices = self.fetch_adjusted_close(
                cleaned_tickers,
                start_date=start_date,
                end_date=end_date,
                alignment=alignment,
                max_ffill_days=max_ffill_days,
                use_cache=use_cache,
            )
            return prices, None

        combined_tickers = list(dict.fromkeys([*cleaned_tickers, bench_clean]))
        combined = self.fetch_adjusted_close(
            combined_tickers,
            start_date=start_date,
            end_date=end_date,
            alignment=alignment,
            max_ffill_days=max_ffill_days,
            use_cache=use_cache,
        )
        asset_prices = combined[cleaned_tickers].copy()
        benchmark_series = combined[bench_clean].copy()
        benchmark_series.name = bench_clean
        return asset_prices, benchmark_series


def fetch_adjusted_close(
    tickers: Sequence[str],
    start_date: str | date | datetime | pd.Timestamp,
    end_date: str | date | datetime | pd.Timestamp,
    alignment: AlignmentMode = "inner",
    max_ffill_days: int = DEFAULT_MAX_FFILL_DAYS,
    cache_dir: Path | str = DEFAULT_CACHE_DIR,
    ttl_hours: float = DEFAULT_CACHE_TTL_HOURS,
    use_cache: bool = True,
) -> pd.DataFrame:
    """Convenience function to fetch and align Adjusted Close prices via ``MarketDataLoader``."""
    loader = MarketDataLoader(cache_dir=cache_dir, ttl_hours=ttl_hours)
    return loader.fetch_adjusted_close(
        tickers=tickers,
        start_date=start_date,
        end_date=end_date,
        alignment=alignment,
        max_ffill_days=max_ffill_days,
        use_cache=use_cache,
    )
