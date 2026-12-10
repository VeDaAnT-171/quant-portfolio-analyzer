"""Risk analytics: covariance estimation, volatility, ratios, PSR, drawdowns, and tail risk."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.covariance import LedoitWolf

from quant_analyzer.config import (
    DEFAULT_CONFIDENCE_LEVELS,
    DEFAULT_RISK_FREE_RATE,
    TRADING_DAYS,
    CovarianceMethod,
)
from quant_analyzer.engine.returns import cagr, daily_risk_free_rate


@dataclass(frozen=True)
class DrawdownSummary:
    """Full underwater drawdown profile and recovery metrics."""

    underwater: pd.Series
    max_drawdown: float
    peak_date: pd.Timestamp | None
    trough_date: pd.Timestamp | None
    recovery_date: pd.Timestamp | None
    is_ongoing: bool
    max_recovery_duration_days: int
    ulcer_index: float


@dataclass(frozen=True)
class TailRiskEntry:
    """1-day VaR and CVaR metrics at a single confidence level (return-space, negative = loss)."""

    confidence: float
    historical_var: float
    historical_cvar: float
    parametric_var: float
    parametric_cvar: float
    cornish_fisher_var: float


@dataclass(frozen=True)
class TailRiskSummary:
    """Tail risk comparison across multiple confidence levels."""

    entries: dict[float, TailRiskEntry]
    skewness: float
    excess_kurtosis: float

    def to_dataframe(self) -> pd.DataFrame:
        """Convert tail risk entries into a clean comparison DataFrame."""
        rows = []
        for conf in sorted(self.entries):
            e = self.entries[conf]
            rows.append(
                {
                    "Confidence": f"{conf * 100:.0f}%",
                    "Historical VaR": e.historical_var,
                    "Historical CVaR": e.historical_cvar,
                    "Parametric VaR": e.parametric_var,
                    "Parametric CVaR": e.parametric_cvar,
                    "Cornish-Fisher VaR": e.cornish_fisher_var,
                }
            )
        return pd.DataFrame(rows)


@dataclass(frozen=True)
class RiskMetricsSummary:
    """Aggregated volatility, risk-adjusted ratios, drawdown, and tail risk summary."""

    annualized_volatility: float
    sharpe_ratio: float
    sortino_ratio: float
    calmar_ratio: float
    probabilistic_sharpe_ratio: float
    rolling_60d_volatility: pd.Series
    rolling_60d_sharpe: pd.Series
    drawdown: DrawdownSummary
    tail_risk: TailRiskSummary
    covariance_matrix: pd.DataFrame
    correlation_matrix: pd.DataFrame


def estimate_covariance(
    asset_returns: pd.DataFrame,
    method: CovarianceMethod = "ledoit_wolf",
    annualize: bool = True,
    trading_days: int = TRADING_DAYS,
) -> pd.DataFrame:
    """Estimate the asset return covariance matrix via sample or Ledoit-Wolf shrinkage."""
    if asset_returns.empty or len(asset_returns) < 2:
        raise ValueError("asset_returns must have at least 2 observations to estimate covariance.")
    if method not in ("ledoit_wolf", "sample"):
        raise ValueError(
            f"Unsupported covariance method {method!r}. Use 'ledoit_wolf' or 'sample'."
        )

    clean = asset_returns.dropna(how="any")
    if len(clean) < 2:
        raise ValueError("Insufficient complete return rows for covariance estimation.")

    scale = float(trading_days) if annualize else 1.0
    cols = list(clean.columns)
    arr = clean.to_numpy(dtype=float)

    if method == "sample":
        cov_arr = np.cov(arr, rowvar=False, ddof=1)
        if np.ndim(cov_arr) == 0:
            cov_arr = np.array([[float(cov_arr)]], dtype=float)
    else:
        col_stds = np.std(arr, axis=0)
        if np.allclose(col_stds, 0.0, atol=1e-15):
            cov_arr = np.zeros((len(cols), len(cols)), dtype=float)
        else:
            lw = LedoitWolf(assume_centered=False).fit(arr)
            cov_arr = np.asarray(lw.covariance_, dtype=float)

    cov_arr = 0.5 * (cov_arr + cov_arr.T) * scale
    return pd.DataFrame(cov_arr, index=cols, columns=cols)


def estimate_correlation(asset_returns: pd.DataFrame) -> pd.DataFrame:
    """Compute the asset return correlation matrix, handling constant columns cleanly."""
    clean = asset_returns.dropna(how="any")
    if len(clean) < 2:
        raise ValueError("Insufficient complete return rows for correlation estimation.")
    corr = clean.corr().fillna(0.0)
    corr_arr = corr.to_numpy(dtype=float, copy=True)
    np.fill_diagonal(corr_arr, 1.0)
    return pd.DataFrame(corr_arr, index=corr.index, columns=corr.columns)


def annualized_volatility(
    returns: pd.Series,
    trading_days: int = TRADING_DAYS,
    ddof: int = 1,
) -> float:
    """Compute annualised sample standard deviation of returns."""
    clean = returns.dropna()
    if len(clean) < 2:
        raise ValueError("At least 2 return observations are required to compute volatility.")
    return float(np.std(clean.to_numpy(dtype=float), ddof=ddof) * np.sqrt(float(trading_days)))


def portfolio_volatility(
    weights: np.ndarray | pd.Series | Sequence[float],
    cov_matrix: pd.DataFrame | np.ndarray,
) -> float:
    """Compute portfolio volatility sqrt(w^T Sigma w)."""
    w = np.asarray(weights, dtype=float)
    cov = np.asarray(cov_matrix, dtype=float)
    if cov.shape != (len(w), len(w)):
        raise ValueError(f"Weight length {len(w)} incompatible with covariance shape {cov.shape}.")
    var = float(w @ cov @ w)
    return float(np.sqrt(max(0.0, var)))


def rolling_volatility(
    returns: pd.Series,
    window: int = 60,
    trading_days: int = TRADING_DAYS,
) -> pd.Series:
    """Compute rolling annualised volatility over ``window`` trading days."""
    if window < 2:
        raise ValueError(f"window must be >= 2, got {window}.")
    vol = returns.rolling(window=window, min_periods=window).std(ddof=1) * np.sqrt(
        float(trading_days)
    )
    vol.name = f"Rolling {window}D Volatility"
    return vol


def sharpe_ratio(
    returns: pd.Series,
    rf: float = DEFAULT_RISK_FREE_RATE,
    trading_days: int = TRADING_DAYS,
) -> float:
    """Compute annualised Sharpe ratio using daily linear excess returns."""
    clean = returns.dropna()
    if len(clean) < 2:
        raise ValueError("At least 2 return observations are required to compute Sharpe ratio.")
    rf_daily = daily_risk_free_rate(rf, trading_days)
    excess = clean.to_numpy(dtype=float) - rf_daily
    std_daily = float(np.std(excess, ddof=1))
    if np.isclose(std_daily, 0.0, atol=1e-15):
        return float("nan")
    return float((np.mean(excess) / std_daily) * np.sqrt(float(trading_days)))


def sortino_ratio(
    returns: pd.Series,
    rf: float = DEFAULT_RISK_FREE_RATE,
    trading_days: int = TRADING_DAYS,
) -> float:
    """Compute annualised Sortino ratio using target downside deviation below daily ``rf``."""
    clean = returns.dropna()
    if len(clean) < 2:
        raise ValueError("At least 2 return observations are required to compute Sortino ratio.")
    rf_daily = daily_risk_free_rate(rf, trading_days)
    excess = clean.to_numpy(dtype=float) - rf_daily
    downside = np.minimum(0.0, excess)
    downside_dev_daily = float(np.sqrt(np.mean(downside**2)))
    if np.isclose(downside_dev_daily, 0.0, atol=1e-15):
        return float("nan")
    return float((np.mean(excess) / downside_dev_daily) * np.sqrt(float(trading_days)))


def calmar_ratio(
    returns: pd.Series,
    portfolio_value: pd.Series | None = None,
    trading_days: int = TRADING_DAYS,
) -> float:
    """Compute Calmar ratio :math:`\\text{CAGR} / |\\text{Max Drawdown}|`."""
    dd = compute_drawdowns(returns, portfolio_value=portfolio_value)
    if np.isclose(dd.max_drawdown, 0.0, atol=1e-15):
        return float("nan")
    ann_cagr = cagr(returns, trading_days=trading_days)
    return float(ann_cagr / abs(dd.max_drawdown))


def probabilistic_sharpe_ratio(
    returns: pd.Series,
    benchmark_sharpe: float = 0.0,
    rf: float = DEFAULT_RISK_FREE_RATE,
    trading_days: int = TRADING_DAYS,
) -> float:
    """Compute Bailey & Lopez de Prado Probabilistic Sharpe Ratio (PSR).

    Parameters
    ----------
    returns:
        Daily simple portfolio returns.
    benchmark_sharpe:
        Annualised benchmark Sharpe ratio threshold (default 0.0).
    rf:
        Annual risk-free rate.
    trading_days:
        Number of trading days per year used to scale ``benchmark_sharpe`` to daily units.

    Returns
    -------
    float
        Probability in ``[0.0, 1.0]`` that the true Sharpe ratio exceeds ``benchmark_sharpe``.
    """
    clean = returns.dropna()
    n_obs = len(clean)
    if n_obs < 4:
        raise ValueError("At least 4 observations are required to compute PSR.")

    rf_daily = daily_risk_free_rate(rf, trading_days)
    excess = clean.to_numpy(dtype=float) - rf_daily
    std_daily = float(np.std(excess, ddof=1))
    if np.isclose(std_daily, 0.0, atol=1e-15):
        return float("nan")

    sr_daily = float(np.mean(excess) / std_daily)
    sr_target_daily = float(benchmark_sharpe) / np.sqrt(float(trading_days))

    skew = float(stats.skew(excess, bias=False))
    excess_kurt = float(stats.kurtosis(excess, fisher=True, bias=False))

    # Bailey & Lopez de Prado (2012): (gamma_4 - 1)/4 = (excess_kurt + 2)/4
    denom_sq = 1.0 - skew * sr_daily + ((excess_kurt + 2.0) / 4.0) * (sr_daily**2)
    denom_sq = max(denom_sq, 1e-12)
    z_stat = ((sr_daily - sr_target_daily) * np.sqrt(float(n_obs - 1))) / np.sqrt(denom_sq)
    return float(stats.norm.cdf(z_stat))


def rolling_sharpe(
    returns: pd.Series,
    window: int = 60,
    rf: float = DEFAULT_RISK_FREE_RATE,
    trading_days: int = TRADING_DAYS,
) -> pd.Series:
    """Compute rolling annualised Sharpe ratio over ``window`` trading days."""
    if window < 2:
        raise ValueError(f"window must be >= 2, got {window}.")
    rf_daily = daily_risk_free_rate(rf, trading_days)
    excess = returns - rf_daily
    roll_mean = excess.rolling(window=window, min_periods=window).mean()
    roll_std = excess.rolling(window=window, min_periods=window).std(ddof=1)
    series = (roll_mean / roll_std.replace(0.0, np.nan)) * np.sqrt(float(trading_days))
    series.name = f"Rolling {window}D Sharpe"
    return series


def compute_drawdowns(
    returns: pd.Series,
    portfolio_value: pd.Series | None = None,
) -> DrawdownSummary:
    """Compute underwater curve, MDD, peak/trough/recovery dates, duration, and Ulcer Index."""
    if portfolio_value is not None:
        wealth = portfolio_value.dropna().sort_index()
        if len(wealth) < 2:
            raise ValueError("portfolio_value must contain at least 2 observations.")
        running_max = wealth.cummax()
        underwater = (wealth / running_max) - 1.0
    else:
        clean = returns.dropna().sort_index()
        if clean.empty:
            raise ValueError("returns series is empty.")
        wealth = (1.0 + clean).cumprod()
        running_max = wealth.cummax().clip(lower=1.0)
        underwater = (wealth / running_max) - 1.0

    underwater = underwater.clip(upper=0.0)
    underwater.name = "Drawdown"

    dd_vals = underwater.to_numpy(dtype=float)
    ulcer_idx = float(np.sqrt(np.mean(dd_vals**2)))
    max_dd = float(np.min(dd_vals))

    if np.isclose(max_dd, 0.0, atol=1e-15):
        return DrawdownSummary(
            underwater=underwater * 0.0,
            max_drawdown=0.0,
            peak_date=None,
            trough_date=None,
            recovery_date=None,
            is_ongoing=False,
            max_recovery_duration_days=0,
            ulcer_index=0.0,
        )

    dates = pd.DatetimeIndex(underwater.index)
    trough_pos = int(np.argmin(dd_vals))
    trough_date = dates[trough_pos]

    # Locate the peak preceding the trough
    wealth_vals = wealth.to_numpy(dtype=float)
    peak_val = float(running_max.iloc[trough_pos])
    pre_trough_peaks = np.where(np.isclose(wealth_vals[: trough_pos + 1], peak_val))[0]
    peak_pos = int(pre_trough_peaks[0]) if len(pre_trough_peaks) > 0 else 0
    peak_date = dates[peak_pos]

    # Locate the first recovery date strictly after trough
    recovery_date: pd.Timestamp | None = None
    post_trough = np.where(dd_vals[trough_pos + 1 :] >= -1e-12)[0]
    if len(post_trough) > 0:
        recovery_pos = trough_pos + 1 + int(post_trough[0])
        recovery_date = dates[recovery_pos]

    # Compute maximum underwater recovery duration across all drawdown episodes (trading days)
    max_duration = 0
    in_drawdown = False
    episode_start_idx = 0
    for idx, dd_val in enumerate(dd_vals):
        if dd_val < -1e-12 and not in_drawdown:
            in_drawdown = True
            episode_start_idx = max(0, idx - 1) if portfolio_value is not None else idx
        elif dd_val >= -1e-12 and in_drawdown:
            max_duration = max(max_duration, idx - episode_start_idx)
            in_drawdown = False
    if in_drawdown:
        max_duration = max(max_duration, (len(dd_vals) - 1) - episode_start_idx)

    return DrawdownSummary(
        underwater=underwater,
        max_drawdown=max_dd,
        peak_date=peak_date,
        trough_date=trough_date,
        recovery_date=recovery_date,
        is_ongoing=recovery_date is None,
        max_recovery_duration_days=int(max_duration),
        ulcer_index=ulcer_idx,
    )


def compute_tail_risk(
    returns: pd.Series,
    confidence_levels: Sequence[float] = DEFAULT_CONFIDENCE_LEVELS,
) -> TailRiskSummary:
    """Compute Historical, Parametric (Gaussian), and Cornish-Fisher 1-day VaR/CVaR.

    All VaR/CVaR figures are returned in daily return space (negative values represent
    losses, so ``CVaR <= VaR`` for typical return distributions).
    """
    clean = returns.dropna()
    if len(clean) < 4:
        raise ValueError("At least 4 observations are required to compute tail risk metrics.")

    arr = clean.to_numpy(dtype=float)
    mu = float(np.mean(arr))
    sigma = float(np.std(arr, ddof=1))

    if np.isclose(sigma, 0.0, atol=1e-15):
        skew = 0.0
        excess_kurt = 0.0
    else:
        skew = float(stats.skew(arr, bias=False))
        excess_kurt = float(stats.kurtosis(arr, fisher=True, bias=False))

    entries: dict[float, TailRiskEntry] = {}
    for conf in confidence_levels:
        if not 0.5 < conf < 1.0:
            raise ValueError(f"Confidence level must be in (0.5, 1.0), got {conf}.")
        alpha = 1.0 - float(conf)

        # Historical VaR & CVaR
        hist_var = float(np.quantile(arr, alpha))
        tail_losses = arr[arr <= hist_var]
        hist_cvar = float(np.mean(tail_losses)) if len(tail_losses) > 0 else hist_var

        # Parametric Gaussian VaR & CVaR
        z_alpha = float(stats.norm.ppf(alpha))
        param_var = mu + z_alpha * sigma
        param_cvar = mu - sigma * (float(stats.norm.pdf(z_alpha)) / alpha)

        # Cornish-Fisher adjusted quantile
        z = z_alpha
        z_cf = (
            z
            + (1.0 / 6.0) * (z**2 - 1.0) * skew
            + (1.0 / 24.0) * (z**3 - 3.0 * z) * excess_kurt
            - (1.0 / 36.0) * (2.0 * (z**3) - 5.0 * z) * (skew**2)
        )
        cf_var = mu + z_cf * sigma

        entries[float(conf)] = TailRiskEntry(
            confidence=float(conf),
            historical_var=hist_var,
            historical_cvar=hist_cvar,
            parametric_var=param_var,
            parametric_cvar=param_cvar,
            cornish_fisher_var=cf_var,
        )

    return TailRiskSummary(
        entries=entries,
        skewness=skew,
        excess_kurtosis=excess_kurt,
    )


def compute_risk_metrics(
    portfolio_returns: pd.Series,
    asset_returns: pd.DataFrame,
    portfolio_value: pd.Series | None = None,
    rf: float = DEFAULT_RISK_FREE_RATE,
    cov_method: CovarianceMethod = "ledoit_wolf",
    trading_days: int = TRADING_DAYS,
    benchmark_sharpe: float = 0.0,
) -> RiskMetricsSummary:
    """Compute the full suite of risk metrics, covariances, drawdowns, and tail risks."""
    cov_df = estimate_covariance(
        asset_returns, method=cov_method, annualize=True, trading_days=trading_days
    )
    corr_df = estimate_correlation(asset_returns)

    return RiskMetricsSummary(
        annualized_volatility=annualized_volatility(portfolio_returns, trading_days=trading_days),
        sharpe_ratio=sharpe_ratio(portfolio_returns, rf=rf, trading_days=trading_days),
        sortino_ratio=sortino_ratio(portfolio_returns, rf=rf, trading_days=trading_days),
        calmar_ratio=calmar_ratio(
            portfolio_returns, portfolio_value=portfolio_value, trading_days=trading_days
        ),
        probabilistic_sharpe_ratio=probabilistic_sharpe_ratio(
            portfolio_returns,
            benchmark_sharpe=benchmark_sharpe,
            rf=rf,
            trading_days=trading_days,
        ),
        rolling_60d_volatility=rolling_volatility(
            portfolio_returns, window=60, trading_days=trading_days
        ),
        rolling_60d_sharpe=rolling_sharpe(
            portfolio_returns, window=60, rf=rf, trading_days=trading_days
        ),
        drawdown=compute_drawdowns(portfolio_returns, portfolio_value=portfolio_value),
        tail_risk=compute_tail_risk(portfolio_returns),
        covariance_matrix=cov_df,
        correlation_matrix=corr_df,
    )
