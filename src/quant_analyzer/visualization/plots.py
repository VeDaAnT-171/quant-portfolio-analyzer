"""Reusable, theme-consistent Plotly chart builders for portfolio and risk analytics."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from scipy import stats

from quant_analyzer.engine.optimizer import OptimizationSuiteResult
from quant_analyzer.engine.portfolio import PortfolioSimulationResult
from quant_analyzer.engine.risk import TailRiskSummary

PALETTE = {
    "primary": "#00D4FF",
    "secondary": "#94A3B8",
    "emerald": "#10B981",
    "amber": "#F59E0B",
    "rose": "#F43F5E",
    "violet": "#A855F7",
    "indigo": "#6366F1",
    "teal": "#14B8A6",
    "grid": "rgba(148, 163, 184, 0.14)",
    "zero": "rgba(148, 163, 184, 0.28)",
    "bg": "#0F1520",
}

ASSET_COLORS = [
    "#00D4FF",
    "#10B981",
    "#F59E0B",
    "#A855F7",
    "#F43F5E",
    "#38BDF8",
    "#34D399",
    "#FBBF24",
    "#C084FC",
    "#FB7185",
]


def _apply_dark_layout(
    fig: go.Figure,
    title: str,
    height: int = 440,
    hovermode: str = "x unified",
) -> go.Figure:
    """Apply consistent institutional dark styling to any Plotly figure."""
    fig.update_layout(
        template="plotly_dark",
        title=dict(text=title, x=0.01, font=dict(size=15, color="#F8FAFC")),
        height=height,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor=PALETTE["bg"],
        font=dict(family="Inter, Segoe UI, system-ui, sans-serif", size=12, color="#CBD5E1"),
        hovermode=hovermode,
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1.0,
            bgcolor="rgba(0,0,0,0)",
        ),
        margin=dict(l=52, r=24, t=56, b=38),
        transition=dict(duration=0),
    )
    fig.update_xaxes(
        showgrid=True,
        gridcolor=PALETTE["grid"],
        zeroline=False,
    )
    fig.update_yaxes(
        showgrid=True,
        gridcolor=PALETTE["grid"],
        zerolinecolor=PALETTE["zero"],
    )
    return fig


def plot_performance_and_drawdown(
    simulation: PortfolioSimulationResult,
    portfolio_underwater: pd.Series,
    benchmark_value: pd.Series | None = None,
    benchmark_underwater: pd.Series | None = None,
    benchmark_name: str = "Benchmark",
    currency_symbol: str = "₹",
) -> go.Figure:
    """Plot synchronised Growth of Capital (top) and Underwater Drawdown (bottom)."""
    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.06,
        row_heights=[0.66, 0.34],
    )

    fig.add_trace(
        go.Scatter(
            x=simulation.portfolio_value.index,
            y=simulation.portfolio_value.to_numpy(),
            name="Portfolio (Net)",
            mode="lines",
            line=dict(color=PALETTE["primary"], width=2.4),
            hovertemplate=f"{currency_symbol}%{{y:,.0f}}<extra>Portfolio (Net)</extra>",
        ),
        row=1,
        col=1,
    )

    if benchmark_value is not None:
        fig.add_trace(
            go.Scatter(
                x=benchmark_value.index,
                y=benchmark_value.to_numpy(),
                name=benchmark_name,
                mode="lines",
                line=dict(color=PALETTE["secondary"], width=1.8, dash="dot"),
                hovertemplate=f"{currency_symbol}%{{y:,.0f}}<extra>{benchmark_name}</extra>",
            ),
            row=1,
            col=1,
        )

    fig.add_trace(
        go.Scatter(
            x=portfolio_underwater.index,
            y=portfolio_underwater.to_numpy() * 100.0,
            name="Portfolio Drawdown",
            mode="lines",
            fill="tozeroy",
            fillcolor="rgba(244, 63, 94, 0.22)",
            line=dict(color=PALETTE["rose"], width=1.6),
            hovertemplate="%{y:.2f}%<extra>Portfolio DD</extra>",
        ),
        row=2,
        col=1,
    )

    if benchmark_underwater is not None:
        fig.add_trace(
            go.Scatter(
                x=benchmark_underwater.index,
                y=benchmark_underwater.to_numpy() * 100.0,
                name=f"{benchmark_name} DD",
                mode="lines",
                line=dict(color=PALETTE["secondary"], width=1.2, dash="dot"),
                hovertemplate=f"%{{y:.2f}}%<extra>{benchmark_name} DD</extra>",
            ),
            row=2,
            col=1,
        )

    _apply_dark_layout(
        fig,
        title=f"Growth of {currency_symbol}{simulation.initial_capital:,.0f} & Underwater Drawdown",
        height=520,
        hovermode="x unified",
    )
    fig.update_yaxes(
        title_text=f"Value ({currency_symbol})",
        tickprefix=currency_symbol,
        tickformat=",.0f",
        row=1,
        col=1,
    )
    fig.update_yaxes(
        title_text="Drawdown (%)",
        ticksuffix="%",
        row=2,
        col=1,
    )
    return fig


def plot_return_distribution(
    returns: pd.Series,
    tail_risk: TailRiskSummary,
) -> go.Figure:
    """Plot daily return histogram with Gaussian overlay and VaR/CVaR vertical markers."""
    ret_pct = returns.dropna().to_numpy(dtype=float) * 100.0
    fig = go.Figure()

    fig.add_trace(
        go.Histogram(
            x=ret_pct,
            nbinsx=55,
            histnorm="probability density",
            name="Daily Returns",
            marker=dict(
                color="rgba(0, 212, 255, 0.45)",
                line=dict(color="rgba(0, 212, 255, 0.75)", width=0.6),
            ),
            hovertemplate="Return: %{x:.2f}%<br>Density: %{y:.3f}<extra></extra>",
        )
    )

    mu = float(np.mean(ret_pct))
    sigma = float(np.std(ret_pct, ddof=1))
    if sigma > 1e-12:
        x_grid = np.linspace(float(np.min(ret_pct)), float(np.max(ret_pct)), 200)
        y_norm = stats.norm.pdf(x_grid, loc=mu, scale=sigma)
        fig.add_trace(
            go.Scatter(
                x=x_grid,
                y=y_norm,
                name="Normal Fit",
                mode="lines",
                line=dict(color="#E2E8F0", width=1.8, dash="dash"),
            )
        )

    markers: list[tuple[float, str, str, str]] = []
    if 0.95 in tail_risk.entries:
        e95 = tail_risk.entries[0.95]
        markers.append((e95.historical_var * 100.0, "95% Hist VaR", PALETTE["amber"], "dash"))
    if 0.99 in tail_risk.entries:
        e99 = tail_risk.entries[0.99]
        markers.append((e99.historical_var * 100.0, "99% Hist VaR", PALETTE["rose"], "dash"))
        markers.append((e99.historical_cvar * 100.0, "99% Hist CVaR", "#FB7185", "dot"))
        markers.append((e99.cornish_fisher_var * 100.0, "99% CF VaR", PALETTE["violet"], "solid"))

    for idx, (x_val, label, color, dash) in enumerate(markers):
        fig.add_vline(
            x=x_val,
            line_width=1.8,
            line_dash=dash,
            line_color=color,
            annotation_text=f"{label}: {x_val:.2f}%",
            annotation_position="top left" if idx % 2 == 0 else "top right",
            annotation_yshift=-18 * idx,
            annotation_font=dict(size=10, color=color),
        )

    _apply_dark_layout(
        fig,
        title="Daily Return Distribution & Tail Risk Thresholds",
        height=410,
        hovermode="closest",
    )
    fig.update_xaxes(title_text="Daily Net Return (%)", ticksuffix="%")
    fig.update_yaxes(title_text="Probability Density")
    return fig


def plot_rolling_risk_metrics(
    rolling_vol: pd.Series,
    rolling_sharpe: pd.Series,
) -> go.Figure:
    """Plot synchronised Rolling 60-Day Volatility and Rolling 60-Day Sharpe Ratio."""
    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.08,
        row_heights=[0.5, 0.5],
    )

    fig.add_trace(
        go.Scatter(
            x=rolling_vol.index,
            y=rolling_vol.to_numpy() * 100.0,
            name="60D Ann. Volatility",
            mode="lines",
            line=dict(color=PALETTE["amber"], width=2.0),
            hovertemplate="%{y:.2f}%<extra>60D Vol</extra>",
        ),
        row=1,
        col=1,
    )

    fig.add_trace(
        go.Scatter(
            x=rolling_sharpe.index,
            y=rolling_sharpe.to_numpy(),
            name="60D Rolling Sharpe",
            mode="lines",
            line=dict(color=PALETTE["emerald"], width=2.0),
            hovertemplate="%{y:.2f}<extra>60D Sharpe</extra>",
        ),
        row=2,
        col=1,
    )
    fig.add_hline(y=0.0, line_dash="dot", line_color=PALETTE["secondary"], row=2, col=1)

    _apply_dark_layout(
        fig,
        title="Rolling 60-Trading-Day Risk & Risk-Adjusted Return",
        height=430,
        hovermode="x unified",
    )
    fig.update_yaxes(title_text="Ann. Vol (%)", ticksuffix="%", row=1, col=1)
    fig.update_yaxes(title_text="Sharpe Ratio", row=2, col=1)
    return fig


def plot_correlation_heatmap(corr_matrix: pd.DataFrame) -> go.Figure:
    """Plot annotated pairwise asset correlation heatmap."""
    z = corr_matrix.to_numpy(dtype=float)
    labels = list(corr_matrix.columns)
    text_vals = [[f"{val:.2f}" for val in row] for row in z]

    fig = go.Figure(
        data=go.Heatmap(
            z=z,
            x=labels,
            y=labels,
            zmin=-1.0,
            zmax=1.0,
            colorscale=[
                [0.0, "#F43F5E"],
                [0.5, "#1E293B"],
                [1.0, "#00D4FF"],
            ],
            text=text_vals,
            texttemplate="%{text}",
            textfont=dict(size=11, color="#F8FAFC"),
            colorbar=dict(title="Corr", tickvals=[-1.0, -0.5, 0.0, 0.5, 1.0]),
            hovertemplate="%{y} vs %{x}: %{z:.3f}<extra></extra>",
        )
    )
    _apply_dark_layout(
        fig,
        title="Asset Return Correlation Matrix",
        height=410,
        hovermode="closest",
    )
    fig.update_yaxes(autorange="reversed")
    return fig


def plot_weight_vs_risk_contribution(
    weights: pd.Series,
    pcr: pd.Series,
) -> go.Figure:
    """Plot grouped bar chart comparing Capital Weight (%) vs Risk Contribution PCR (%)."""
    assets = list(weights.index)
    cap_pct = weights.reindex(assets).to_numpy(dtype=float) * 100.0
    pcr_pct = pcr.reindex(assets).to_numpy(dtype=float) * 100.0

    fig = go.Figure(
        data=[
            go.Bar(
                name="Capital Weight (%)",
                x=assets,
                y=cap_pct,
                marker_color=PALETTE["primary"],
                hovertemplate="%{x}: %{y:.1f}%<extra>Capital Weight</extra>",
            ),
            go.Bar(
                name="Risk Contribution / PCR (%)",
                x=assets,
                y=pcr_pct,
                marker_color=PALETTE["rose"],
                hovertemplate="%{x}: %{y:.1f}%<extra>Risk Contribution</extra>",
            ),
        ]
    )
    _apply_dark_layout(
        fig,
        title="Capital Allocation vs. Euler Risk Contribution (PCR)",
        height=400,
        hovermode="x unified",
    )
    fig.update_layout(barmode="group")
    fig.update_yaxes(title_text="Share (%)", ticksuffix="%")
    return fig


def plot_efficient_frontier(opt_suite: OptimizationSuiteResult) -> go.Figure:
    """Plot Efficient Frontier curve alongside Current, Max Sharpe, Min Vol, and Risk Parity."""
    fig = go.Figure()
    frontier = opt_suite.frontier

    if not frontier.empty:
        fig.add_trace(
            go.Scatter(
                x=frontier["Volatility"].to_numpy() * 100.0,
                y=frontier["Expected Return"].to_numpy() * 100.0,
                mode="lines+markers",
                name="Efficient Frontier",
                line=dict(color=PALETTE["primary"], width=2.4),
                marker=dict(
                    size=5,
                    color=frontier["Sharpe Ratio"].to_numpy(),
                    colorscale="Viridis",
                    showscale=False,
                ),
                customdata=frontier["Sharpe Ratio"].to_numpy(),
                hovertemplate=(
                    "Vol: %{x:.2f}%<br>Return: %{y:.2f}%<br>"
                    "Sharpe: %{customdata:.2f}<extra>Frontier</extra>"
                ),
            )
        )

    highlights = [
        (opt_suite.current, "star", 15, PALETTE["amber"]),
        (opt_suite.max_sharpe, "diamond", 13, PALETTE["emerald"]),
        (opt_suite.min_volatility, "circle", 12, "#38BDF8"),
        (opt_suite.risk_parity, "square", 12, PALETTE["violet"]),
    ]

    for port, symbol, size, color in highlights:
        fig.add_trace(
            go.Scatter(
                x=[port.volatility * 100.0],
                y=[port.expected_return * 100.0],
                mode="markers+text",
                name=port.name,
                text=[port.name],
                textposition="top right",
                textfont=dict(size=10, color=color),
                marker=dict(
                    symbol=symbol,
                    size=size,
                    color=color,
                    line=dict(width=1.5, color="#0F172A"),
                ),
                customdata=[[port.sharpe_ratio]],
                hovertemplate=(
                    f"<b>{port.name}</b><br>"
                    "Vol: %{x:.2f}%<br>Ann. Return: %{y:.2f}%<br>"
                    "Sharpe: %{customdata[0]:.2f}<extra></extra>"
                ),
            )
        )

    _apply_dark_layout(
        fig,
        title="Mean-Variance Efficient Frontier (Ledoit-Wolf Shrinkage)",
        height=440,
        hovermode="closest",
    )
    fig.update_xaxes(title_text="Annualised Volatility (%)", ticksuffix="%")
    fig.update_yaxes(title_text="Expected Annualised Return (%)", ticksuffix="%")
    return fig


def plot_weight_drift(weight_history: pd.DataFrame) -> go.Figure:
    """Plot stacked area chart illustrating daily asset weight drift and rebalance resets."""
    fig = go.Figure()
    for idx, col in enumerate(weight_history.columns):
        color = ASSET_COLORS[idx % len(ASSET_COLORS)]
        fig.add_trace(
            go.Scatter(
                x=weight_history.index,
                y=weight_history[col].to_numpy() * 100.0,
                name=col,
                mode="lines",
                stackgroup="one",
                line=dict(width=0.8, color=color),
                hovertemplate=f"{col}: %{{y:.1f}}%<extra></extra>",
            )
        )

    _apply_dark_layout(
        fig,
        title="Historical Portfolio Weight Drift Over Time",
        height=410,
        hovermode="x unified",
    )
    fig.update_yaxes(title_text="Allocation (%)", range=[0, 100], ticksuffix="%")
    return fig


def plot_gross_vs_net_impact(
    simulation: PortfolioSimulationResult,
    currency_symbol: str = "₹",
) -> go.Figure:
    """Plot Gross vs Net portfolio value highlighting cumulative transaction-cost drag."""
    fig = go.Figure()

    fig.add_trace(
        go.Scatter(
            x=simulation.gross_portfolio_value.index,
            y=simulation.gross_portfolio_value.to_numpy(),
            name="Gross Value (Zero Cost)",
            mode="lines",
            line=dict(color=PALETTE["secondary"], width=2.0, dash="dash"),
            hovertemplate=f"{currency_symbol}%{{y:,.0f}}<extra>Gross</extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=simulation.portfolio_value.index,
            y=simulation.portfolio_value.to_numpy(),
            name=f"Net Value ({simulation.transaction_cost_bps:.0f} bps)",
            mode="lines",
            fill="tonexty",
            fillcolor="rgba(244, 63, 94, 0.14)",
            line=dict(color=PALETTE["primary"], width=2.3),
            hovertemplate=f"{currency_symbol}%{{y:,.0f}}<extra>Net</extra>",
        )
    )

    _apply_dark_layout(
        fig,
        title="Gross vs. Net Return Impact of Rebalancing & Transaction Costs",
        height=410,
        hovermode="x unified",
    )
    fig.update_yaxes(
        title_text=f"Portfolio Value ({currency_symbol})",
        tickprefix=currency_symbol,
        tickformat=",.0f",
    )
    return fig
