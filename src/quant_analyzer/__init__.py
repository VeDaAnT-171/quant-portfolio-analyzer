"""Quant Portfolio Return & Risk Analyzer package and PortfolioAnalyzer facade."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path

import numpy as np
import pandas as pd

from quant_analyzer.config import (
    DEFAULT_BENCHMARK,
    DEFAULT_CACHE_DIR,
    DEFAULT_CACHE_TTL_HOURS,
    DEFAULT_INITIAL_CAPITAL,
    DEFAULT_MAX_FFILL_DAYS,
    DEFAULT_MAX_WEIGHT,
    DEFAULT_PRESET_NAME,
    DEFAULT_RISK_FREE_RATE,
    DEFAULT_TRANSACTION_COST_BPS,
    PRESET_PORTFOLIOS,
    TRADING_DAYS,
    AlignmentMode,
    CovarianceMethod,
    PortfolioPreset,
    RebalanceFrequency,
)
from quant_analyzer.data.cache import align_price_series
from quant_analyzer.data.loader import MarketDataLoader
from quant_analyzer.engine.attribution import (
    BenchmarkAttributionResult,
    RiskAttributionResult,
    compute_benchmark_attribution,
    compute_risk_attribution,
)
from quant_analyzer.engine.optimizer import (
    OptimizationSuiteResult,
    StressTestResult,
    run_optimization_suite,
    run_stress_tests,
)
from quant_analyzer.engine.portfolio import (
    PortfolioSimulationResult,
    simulate_portfolio,
    validate_weights,
)
from quant_analyzer.engine.returns import (
    ReturnSummary,
    compute_simple_returns,
    summarize_returns,
)
from quant_analyzer.engine.risk import (
    DrawdownSummary,
    RiskMetricsSummary,
    annualized_volatility,
    compute_drawdowns,
    compute_risk_metrics,
    sharpe_ratio,
    sortino_ratio,
)


@dataclass(frozen=True)
class BenchmarkSummary:
    """Benchmark return and risk statistics for KPI comparison."""

    name: str
    value_series: pd.Series
    return_summary: ReturnSummary
    annualized_volatility: float
    sharpe_ratio: float
    sortino_ratio: float
    drawdown: DrawdownSummary


@dataclass(frozen=True)
class AnalysisResult:
    """Complete analytical output returned by :meth:`PortfolioAnalyzer.run`."""

    prices: pd.DataFrame
    asset_returns: pd.DataFrame
    simulation: PortfolioSimulationResult
    return_summary: ReturnSummary
    risk: RiskMetricsSummary
    risk_attribution: RiskAttributionResult
    optimization: OptimizationSuiteResult
    stress_tests: list[StressTestResult]
    benchmark: BenchmarkSummary | None
    benchmark_attribution: BenchmarkAttributionResult | None
    rf: float
    cov_method: CovarianceMethod
    trading_days: int
    currency_symbol: str


class PortfolioAnalyzer:
    """High-level facade orchestrating portfolio simulation, risk, attribution, and optimization.

    Examples
    --------
    >>> analyzer = PortfolioAnalyzer.from_prices(prices, {"A": 0.6, "B": 0.4})
    >>> result = analyzer.run()
    >>> result.risk.sharpe_ratio
    """

    def __init__(
        self,
        prices: pd.DataFrame,
        weights: Mapping[str, float] | Sequence[float] | np.ndarray | pd.Series,
        benchmark_prices: pd.Series | None = None,
        benchmark_name: str | None = None,
        initial_capital: float = DEFAULT_INITIAL_CAPITAL,
        rebalance_freq: RebalanceFrequency = "quarterly",
        transaction_cost_bps: float = DEFAULT_TRANSACTION_COST_BPS,
        rf: float = DEFAULT_RISK_FREE_RATE,
        cov_method: CovarianceMethod = "ledoit_wolf",
        max_weight: float = DEFAULT_MAX_WEIGHT,
        n_frontier_points: int = 30,
        trading_days: int = TRADING_DAYS,
        currency_symbol: str = "₹",
    ) -> None:
        if prices.empty or len(prices) < 5:
            raise ValueError("prices must contain at least 5 aligned trading days.")

        self.prices = prices.sort_index().copy()
        self.weights = validate_weights(weights, list(self.prices.columns))
        self.initial_capital = float(initial_capital)
        self.rebalance_freq = rebalance_freq
        self.transaction_cost_bps = float(transaction_cost_bps)
        self.rf = float(rf)
        self.cov_method = cov_method
        self.max_weight = float(max_weight)
        self.n_frontier_points = int(n_frontier_points)
        self.trading_days = int(trading_days)
        self.currency_symbol = currency_symbol

        if benchmark_prices is not None:
            bench_name = benchmark_name or str(benchmark_prices.name or "Benchmark")
            aligned_bench = align_price_series(
                {**{c: self.prices[c] for c in self.prices.columns}, "__BENCH__": benchmark_prices},
                alignment="inner",
            )
            self.prices = aligned_bench[list(self.prices.columns)]
            self.benchmark_prices: pd.Series | None = aligned_bench["__BENCH__"].rename(bench_name)
        else:
            self.benchmark_prices = None

    @classmethod
    def from_prices(
        cls,
        prices: pd.DataFrame,
        weights: Mapping[str, float] | Sequence[float] | np.ndarray | pd.Series,
        benchmark_prices: pd.Series | None = None,
        benchmark_name: str | None = None,
        initial_capital: float = DEFAULT_INITIAL_CAPITAL,
        rebalance_freq: RebalanceFrequency = "quarterly",
        transaction_cost_bps: float = DEFAULT_TRANSACTION_COST_BPS,
        rf: float = DEFAULT_RISK_FREE_RATE,
        cov_method: CovarianceMethod = "ledoit_wolf",
        max_weight: float = DEFAULT_MAX_WEIGHT,
        n_frontier_points: int = 30,
        trading_days: int = TRADING_DAYS,
        currency_symbol: str = "₹",
    ) -> PortfolioAnalyzer:
        """Instantiate ``PortfolioAnalyzer`` directly from pre-loaded price series."""
        return cls(
            prices=prices,
            weights=weights,
            benchmark_prices=benchmark_prices,
            benchmark_name=benchmark_name,
            initial_capital=initial_capital,
            rebalance_freq=rebalance_freq,
            transaction_cost_bps=transaction_cost_bps,
            rf=rf,
            cov_method=cov_method,
            max_weight=max_weight,
            n_frontier_points=n_frontier_points,
            trading_days=trading_days,
            currency_symbol=currency_symbol,
        )

    @classmethod
    def from_tickers(
        cls,
        tickers: Sequence[str],
        weights: Mapping[str, float] | Sequence[float] | np.ndarray | pd.Series,
        start_date: str | date | datetime | pd.Timestamp,
        end_date: str | date | datetime | pd.Timestamp,
        benchmark: str | None = DEFAULT_BENCHMARK,
        initial_capital: float = DEFAULT_INITIAL_CAPITAL,
        rebalance_freq: RebalanceFrequency = "quarterly",
        transaction_cost_bps: float = DEFAULT_TRANSACTION_COST_BPS,
        rf: float = DEFAULT_RISK_FREE_RATE,
        cov_method: CovarianceMethod = "ledoit_wolf",
        alignment: AlignmentMode = "inner",
        max_ffill_days: int = DEFAULT_MAX_FFILL_DAYS,
        max_weight: float = DEFAULT_MAX_WEIGHT,
        n_frontier_points: int = 30,
        trading_days: int = TRADING_DAYS,
        currency_symbol: str = "₹",
        cache_dir: Path | str = DEFAULT_CACHE_DIR,
        cache_ttl_hours: float = DEFAULT_CACHE_TTL_HOURS,
        use_cache: bool = True,
    ) -> PortfolioAnalyzer:
        """Fetch historical prices via yfinance (with Parquet caching) and create analyzer."""
        loader = MarketDataLoader(cache_dir=cache_dir, ttl_hours=cache_ttl_hours)
        prices, bench_series = loader.load_portfolio_and_benchmark(
            tickers=tickers,
            start_date=start_date,
            end_date=end_date,
            benchmark=benchmark,
            alignment=alignment,
            max_ffill_days=max_ffill_days,
            use_cache=use_cache,
        )
        return cls(
            prices=prices,
            weights=weights,
            benchmark_prices=bench_series,
            benchmark_name=benchmark,
            initial_capital=initial_capital,
            rebalance_freq=rebalance_freq,
            transaction_cost_bps=transaction_cost_bps,
            rf=rf,
            cov_method=cov_method,
            max_weight=max_weight,
            n_frontier_points=n_frontier_points,
            trading_days=trading_days,
            currency_symbol=currency_symbol,
        )

    @classmethod
    def from_preset(
        cls,
        preset_name: str = DEFAULT_PRESET_NAME,
        start_date: str | date | datetime | pd.Timestamp = "2020-01-01",
        end_date: str | date | datetime | pd.Timestamp = "2025-12-31",
        initial_capital: float = DEFAULT_INITIAL_CAPITAL,
        rebalance_freq: RebalanceFrequency = "quarterly",
        transaction_cost_bps: float = DEFAULT_TRANSACTION_COST_BPS,
        cov_method: CovarianceMethod = "ledoit_wolf",
        alignment: AlignmentMode = "inner",
        max_weight: float = DEFAULT_MAX_WEIGHT,
        cache_dir: Path | str = DEFAULT_CACHE_DIR,
        cache_ttl_hours: float = DEFAULT_CACHE_TTL_HOURS,
    ) -> PortfolioAnalyzer:
        """Instantiate ``PortfolioAnalyzer`` from a named preset in ``PRESET_PORTFOLIOS``."""
        if preset_name not in PRESET_PORTFOLIOS:
            raise KeyError(
                f"Unknown preset {preset_name!r}. Available: {list(PRESET_PORTFOLIOS.keys())}."
            )
        preset = PRESET_PORTFOLIOS[preset_name]
        return cls.from_tickers(
            tickers=preset.tickers,
            weights=preset.weight_map(),
            start_date=start_date,
            end_date=end_date,
            benchmark=preset.benchmark,
            initial_capital=initial_capital,
            rebalance_freq=rebalance_freq,
            transaction_cost_bps=transaction_cost_bps,
            rf=preset.risk_free_rate,
            cov_method=cov_method,
            alignment=alignment,
            max_weight=max_weight,
            currency_symbol=preset.currency_symbol,
            cache_dir=cache_dir,
            cache_ttl_hours=cache_ttl_hours,
        )

    def run(self) -> AnalysisResult:
        """Run simulation, return/risk analytics, attribution, optimization, and stress tests."""
        asset_returns = compute_simple_returns(self.prices)

        simulation = simulate_portfolio(
            prices=self.prices,
            target_weights=self.weights,
            initial_capital=self.initial_capital,
            rebalance_freq=self.rebalance_freq,
            transaction_cost_bps=self.transaction_cost_bps,
        )

        return_summary = summarize_returns(
            simulation.net_returns, trading_days=self.trading_days
        )

        risk_summary = compute_risk_metrics(
            portfolio_returns=simulation.net_returns,
            asset_returns=asset_returns,
            portfolio_value=simulation.portfolio_value,
            rf=self.rf,
            cov_method=self.cov_method,
            trading_days=self.trading_days,
        )

        risk_attribution = compute_risk_attribution(
            weights=simulation.target_weights,
            cov_matrix=risk_summary.covariance_matrix,
        )

        optimization = run_optimization_suite(
            asset_returns=asset_returns,
            current_weights=simulation.target_weights,
            rf=self.rf,
            max_weight=self.max_weight,
            n_frontier_points=self.n_frontier_points,
            cov_method=self.cov_method,
            trading_days=self.trading_days,
        )

        benchmark_summary: BenchmarkSummary | None = None
        benchmark_attribution: BenchmarkAttributionResult | None = None
        benchmark_returns: pd.Series | None = None

        if self.benchmark_prices is not None:
            benchmark_returns = compute_simple_returns(self.benchmark_prices)
            bench_value = (
                self.benchmark_prices / float(self.benchmark_prices.iloc[0])
            ) * self.initial_capital
            bench_value.name = str(self.benchmark_prices.name or "Benchmark")
            benchmark_summary = BenchmarkSummary(
                name=bench_value.name,
                value_series=bench_value,
                return_summary=summarize_returns(
                    benchmark_returns, trading_days=self.trading_days
                ),
                annualized_volatility=annualized_volatility(
                    benchmark_returns, trading_days=self.trading_days
                ),
                sharpe_ratio=sharpe_ratio(
                    benchmark_returns, rf=self.rf, trading_days=self.trading_days
                ),
                sortino_ratio=sortino_ratio(
                    benchmark_returns, rf=self.rf, trading_days=self.trading_days
                ),
                drawdown=compute_drawdowns(benchmark_returns, portfolio_value=bench_value),
            )
            benchmark_attribution = compute_benchmark_attribution(
                portfolio_returns=simulation.net_returns,
                benchmark_returns=benchmark_returns,
                rf=self.rf,
                trading_days=self.trading_days,
            )

        stress_tests = run_stress_tests(
            portfolio_returns=simulation.net_returns,
            benchmark_returns=benchmark_returns,
            trading_days=self.trading_days,
        )

        return AnalysisResult(
            prices=self.prices,
            asset_returns=asset_returns,
            simulation=simulation,
            return_summary=return_summary,
            risk=risk_summary,
            risk_attribution=risk_attribution,
            optimization=optimization,
            stress_tests=stress_tests,
            benchmark=benchmark_summary,
            benchmark_attribution=benchmark_attribution,
            rf=self.rf,
            cov_method=self.cov_method,
            trading_days=self.trading_days,
            currency_symbol=self.currency_symbol,
        )


__all__ = [
    "AnalysisResult",
    "BenchmarkSummary",
    "DEFAULT_BENCHMARK",
    "DEFAULT_INITIAL_CAPITAL",
    "DEFAULT_PRESET_NAME",
    "DEFAULT_RISK_FREE_RATE",
    "DEFAULT_TRANSACTION_COST_BPS",
    "PRESET_PORTFOLIOS",
    "PortfolioAnalyzer",
    "PortfolioPreset",
    "TRADING_DAYS",
]
