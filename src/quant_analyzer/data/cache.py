"""Local Parquet caching with TTL validation and trading-calendar alignment."""

from __future__ import annotations

import re
import time
from collections.abc import Mapping
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from quant_analyzer.config import (
    DEFAULT_CACHE_DIR,
    DEFAULT_CACHE_TTL_HOURS,
    DEFAULT_MAX_FFILL_DAYS,
    AlignmentMode,
)


class MarketDataError(ValueError):
    """Base error raised when market data ingestion or validation fails."""


class InvalidTickerError(MarketDataError):
    """Raised when one or more ticker symbols return invalid or empty price data."""


class EmptyDateRangeError(MarketDataError):
    """Raised when the requested or aligned date range yields insufficient observations."""


def _encode_ticker_filename(ticker: str) -> str:
    """Encode a ticker symbol into a collision-free filesystem-safe name."""
    encoded = re.sub(
        r"[^A-Za-z0-9.\-]",
        lambda m: f"__{ord(m.group(0)):02X}__",
        ticker.strip().upper(),
    )
    return f"{encoded}.parquet"


def normalize_price_series(series: pd.Series, name: str | None = None) -> pd.Series:
    """Normalize a raw price series to a sorted, tz-naive, positive DatetimeIndex Series.

    Parameters
    ----------
    series:
        Input price series indexed by dates.
    name:
        Optional output series name.

    Returns
    -------
    pd.Series
        Cleaned price series with normalized tz-naive DatetimeIndex.
    """
    if series.empty:
        return pd.Series(dtype=float, name=name or series.name)

    cleaned = pd.to_numeric(series, errors="coerce").dropna()
    if cleaned.empty:
        return pd.Series(dtype=float, name=name or series.name)

    idx = pd.to_datetime(cleaned.index)
    if idx.tz is not None:
        idx = idx.tz_localize(None)
    idx = idx.normalize()

    cleaned = pd.Series(cleaned.to_numpy(dtype=float), index=idx, name=name or series.name)
    cleaned.index.name = "Date"
    cleaned = cleaned[~cleaned.index.duplicated(keep="last")].sort_index()
    return cleaned


class ParquetMarketCache:
    """Local per-ticker Parquet price cache with configurable TTL and range metadata."""

    def __init__(
        self,
        cache_dir: Path | str = DEFAULT_CACHE_DIR,
        ttl_hours: float = DEFAULT_CACHE_TTL_HOURS,
    ) -> None:
        if ttl_hours < 0:
            raise ValueError(f"ttl_hours must be non-negative, got {ttl_hours}.")
        self.cache_dir = Path(cache_dir)
        self.ttl_hours = float(ttl_hours)

    def path_for(self, ticker: str) -> Path:
        """Return the cache file path for a given ticker."""
        return self.cache_dir / _encode_ticker_filename(ticker)

    def is_valid(self, ticker: str, start_date: str, end_date: str) -> bool:
        """Check whether a fresh, range-covering Parquet cache entry exists."""
        if self.ttl_hours == 0:
            return False

        path = self.path_for(ticker)
        if not path.exists():
            return False

        age_seconds = time.time() - path.stat().st_mtime
        if age_seconds > self.ttl_hours * 3600.0:
            return False

        try:
            schema = pq.read_schema(path)
        except Exception:
            return False

        meta = schema.metadata or {}
        cached_start = meta.get(b"request_start", b"").decode("utf-8", errors="ignore")
        cached_end = meta.get(b"request_end", b"").decode("utf-8", errors="ignore")
        if not cached_start or not cached_end:
            return False

        return cached_start <= start_date and cached_end >= end_date

    def get(self, ticker: str, start_date: str, end_date: str) -> pd.Series | None:
        """Load a cached ticker series if valid and covering ``[start_date, end_date]``."""
        if not self.is_valid(ticker, start_date, end_date):
            return None

        path = self.path_for(ticker)
        try:
            table = pq.read_table(path)
            df = table.to_pandas()
        except Exception:
            return None

        if "Date" not in df.columns or "Close" not in df.columns:
            return None

        series = pd.Series(
            df["Close"].to_numpy(dtype=float),
            index=pd.to_datetime(df["Date"]),
            name=ticker,
        )
        series = normalize_price_series(series, name=ticker)
        start_ts = pd.Timestamp(start_date).normalize()
        end_ts = pd.Timestamp(end_date).normalize()
        sliced = series.loc[(series.index >= start_ts) & (series.index <= end_ts)]
        if sliced.empty:
            return None
        return sliced

    def put(self, ticker: str, series: pd.Series, start_date: str, end_date: str) -> Path:
        """Persist a ticker price series and request range metadata as Parquet."""
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        normalized = normalize_price_series(series, name=ticker)
        if normalized.empty:
            raise InvalidTickerError(f"Cannot cache empty price series for '{ticker}'.")

        frame = pd.DataFrame(
            {
                "Date": normalized.index,
                "Close": normalized.to_numpy(dtype=float),
            }
        )
        table = pa.Table.from_pandas(frame, preserve_index=False)
        existing_meta = dict(table.schema.metadata or {})
        existing_meta.update(
            {
                b"ticker": ticker.encode(),
                b"request_start": start_date.encode(),
                b"request_end": end_date.encode(),
                b"fetched_at": f"{time.time():.6f}".encode(),
            }
        )
        table = table.replace_schema_metadata(existing_meta)
        path = self.path_for(ticker)
        pq.write_table(table, path)
        return path

    def invalidate(self, ticker: str | None = None) -> None:
        """Remove a cached ticker entry or clear all cached files."""
        if ticker is not None:
            path = self.path_for(ticker)
            if path.exists():
                path.unlink()
            return

        if self.cache_dir.exists():
            for file_path in self.cache_dir.glob("*.parquet"):
                file_path.unlink()


def align_price_series(
    series_map: Mapping[str, pd.Series],
    alignment: AlignmentMode = "inner",
    max_ffill_days: int = DEFAULT_MAX_FFILL_DAYS,
) -> pd.DataFrame:
    """Align multiple ticker price series onto a common trading calendar.

    Parameters
    ----------
    series_map:
        Mapping from ticker symbol to price series.
    alignment:
        ``"inner"`` keeps only dates present across all series (recommended for
        single-exchange portfolios). ``"ffill"`` performs an outer join and
        forward-fills up to ``max_ffill_days`` consecutive missing trading days
        before dropping remaining incomplete rows (useful for cross-market assets).
    max_ffill_days:
        Maximum consecutive missing days to forward-fill when ``alignment="ffill"``.

    Returns
    -------
    pd.DataFrame
        Aligned price matrix indexed by sorted tz-naive Dates.
    """
    if not series_map:
        raise EmptyDateRangeError("Cannot align an empty collection of price series.")
    if alignment not in ("inner", "ffill"):
        raise ValueError(f"Unsupported alignment mode '{alignment}'. Use 'inner' or 'ffill'.")
    if max_ffill_days < 0:
        raise ValueError(f"max_ffill_days must be non-negative, got {max_ffill_days}.")

    ordered_tickers = list(series_map.keys())
    cleaned_series: dict[str, pd.Series] = {}
    for ticker in ordered_tickers:
        norm = normalize_price_series(series_map[ticker], name=ticker)
        if norm.empty:
            raise InvalidTickerError(f"Ticker '{ticker}' has no valid price observations.")
        cleaned_series[ticker] = norm

    if alignment == "inner":
        aligned = pd.concat(cleaned_series, axis=1, join="inner")
        aligned = aligned.dropna(how="any").sort_index()
    else:
        aligned = pd.concat(cleaned_series, axis=1, join="outer").sort_index()
        if max_ffill_days > 0:
            aligned = aligned.ffill(limit=max_ffill_days)
        aligned = aligned.dropna(how="any")

    aligned = aligned[ordered_tickers]
    if aligned.empty:
        raise EmptyDateRangeError(
            "Aligned price DataFrame is empty after calendar synchronization. "
            "Try a wider date range or 'ffill' alignment for cross-market tickers."
        )

    if (aligned <= 0.0).any().any():
        bad_cols = [col for col in aligned.columns if (aligned[col] <= 0.0).any()]
        raise MarketDataError(
            f"Non-positive prices detected in ticker(s) {bad_cols}; cannot compute returns."
        )

    aligned.index.name = "Date"
    return aligned
