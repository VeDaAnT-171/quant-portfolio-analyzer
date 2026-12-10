"""Central configuration, financial constants, and preset asset universes."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

TRADING_DAYS: int = 252
DEFAULT_RISK_FREE_RATE: float = 0.065  # Proxy for Indian 91-day T-Bill yield
DEFAULT_INITIAL_CAPITAL: float = 1_000_000.0  # INR 10,00,000
DEFAULT_TRANSACTION_COST_BPS: float = 20.0  # STT, brokerage, stamp duty & slippage
DEFAULT_BENCHMARK: str = "^NSEI"  # Nifty 50 Index
DEFAULT_CACHE_DIR: Path = Path(".cache/market_data")
DEFAULT_CACHE_TTL_HOURS: float = 24.0
DEFAULT_MAX_FFILL_DAYS: int = 3
DEFAULT_MAX_WEIGHT: float = 1.0
DEFAULT_CONFIDENCE_LEVELS: tuple[float, ...] = (0.95, 0.99)

RebalanceFrequency = Literal["none", "monthly", "quarterly", "annually"]
CovarianceMethod = Literal["ledoit_wolf", "sample"]
AlignmentMode = Literal["inner", "ffill"]

REBALANCE_FREQUENCIES: tuple[RebalanceFrequency, ...] = (
    "none",
    "monthly",
    "quarterly",
    "annually",
)

REBALANCE_LABELS: dict[RebalanceFrequency, str] = {
    "none": "None (Buy & Hold)",
    "monthly": "Monthly",
    "quarterly": "Quarterly",
    "annually": "Annually",
}

COVARIANCE_LABELS: dict[CovarianceMethod, str] = {
    "ledoit_wolf": "Ledoit-Wolf Shrinkage",
    "sample": "Sample Covariance",
}

STRESS_WINDOWS: dict[str, tuple[str, str]] = {
    "COVID-19 Crash (Feb-Apr 2020)": ("2020-02-01", "2020-04-30"),
    "2022 Global Rate-Hike Drawdown (Jan-Jun 2022)": ("2022-01-01", "2022-06-30"),
}


@dataclass(frozen=True)
class PortfolioPreset:
    """Definition of a pre-configured multi-asset portfolio universe."""

    name: str
    description: str
    tickers: tuple[str, ...]
    weights: tuple[float, ...]
    benchmark: str
    risk_free_rate: float = DEFAULT_RISK_FREE_RATE
    currency_symbol: str = "₹"

    def weight_map(self) -> dict[str, float]:
        """Return mapping from ticker symbol to target weight."""
        return dict(zip(self.tickers, self.weights, strict=True))


PRESET_PORTFOLIOS: dict[str, PortfolioPreset] = {
    "India Multi-Asset Core": PortfolioPreset(
        name="India Multi-Asset Core",
        description=(
            "Large-cap Indian equities (HDFC Bank, TCS, Reliance, ICICI Bank) "
            "combined with Gold BeES and Liquid BeES."
        ),
        tickers=(
            "HDFCBANK.NS",
            "TCS.NS",
            "RELIANCE.NS",
            "ICICIBANK.NS",
            "GOLDBEES.NS",
            "LIQUIDBEES.NS",
        ),
        weights=(0.20, 0.20, 0.20, 0.15, 0.15, 0.10),
        benchmark="^NSEI",
        risk_free_rate=0.065,
        currency_symbol="₹",
    ),
    "India Large-Cap Equal Weight": PortfolioPreset(
        name="India Large-Cap Equal Weight",
        description="Equal-weighted NSE blue-chip equity basket benchmarked to Nifty 50.",
        tickers=("HDFCBANK.NS", "TCS.NS", "RELIANCE.NS", "ICICIBANK.NS"),
        weights=(0.25, 0.25, 0.25, 0.25),
        benchmark="^NSEI",
        risk_free_rate=0.065,
        currency_symbol="₹",
    ),
    "India Defensive 60/25/15": PortfolioPreset(
        name="India Defensive 60/25/15",
        description="Nifty 50 ETF core (60%), Gold BeES hedge (25%), and Liquid BeES buffer (15%).",
        tickers=("NIFTYBEES.NS", "GOLDBEES.NS", "LIQUIDBEES.NS"),
        weights=(0.60, 0.25, 0.15),
        benchmark="^NSEI",
        risk_free_rate=0.065,
        currency_symbol="₹",
    ),
    "Global Multi-Asset (US ETFs)": PortfolioPreset(
        name="Global Multi-Asset (US ETFs)",
        description="US Equities (SPY, QQQ), Gold (GLD), and Long Treasuries (TLT) vs S&P 500.",
        tickers=("SPY", "QQQ", "GLD", "TLT"),
        weights=(0.50, 0.20, 0.15, 0.15),
        benchmark="^GSPC",
        risk_free_rate=0.045,
        currency_symbol="$",
    ),
}

DEFAULT_PRESET_NAME: str = "India Multi-Asset Core"
