"""Thin, high-density institutional Streamlit dashboard for Quant Portfolio Analyzer."""

from __future__ import annotations

import sys
from datetime import date, timedelta
from pathlib import Path

import pandas as pd
import streamlit as st

# Ensure src/ is importable even when running directly from repository root
_SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from quant_analyzer import (  # noqa: E402
    DEFAULT_INITIAL_CAPITAL,
    DEFAULT_PRESET_NAME,
    DEFAULT_TRANSACTION_COST_BPS,
    PRESET_PORTFOLIOS,
    AnalysisResult,
    PortfolioAnalyzer,
)
from quant_analyzer.config import (  # noqa: E402
    COVARIANCE_LABELS,
    REBALANCE_FREQUENCIES,
    REBALANCE_LABELS,
    AlignmentMode,
    CovarianceMethod,
    RebalanceFrequency,
)
from quant_analyzer.data.cache import MarketDataError  # noqa: E402
from quant_analyzer.engine.optimizer import StressTestResult  # noqa: E402
from quant_analyzer.visualization.plots import (  # noqa: E402
    plot_correlation_heatmap,
    plot_efficient_frontier,
    plot_gross_vs_net_impact,
    plot_performance_and_drawdown,
    plot_return_distribution,
    plot_rolling_risk_metrics,
    plot_weight_drift,
    plot_weight_vs_risk_contribution,
)

st.set_page_config(
    page_title="Quant Portfolio Return & Risk Analyzer",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

_DARK_CSS = """
<style>
    .stApp {
        background-color: #0B0F17;
        color: #E2E8F0;
    }
    section[data-testid="stSidebar"] {
        background-color: #111827;
        border-right: 1px solid #1F2937;
    }
    .block-container {
        padding-top: 1.25rem;
        padding-bottom: 1.5rem;
        max-width: 96%;
    }
    div[data-testid="stMetric"] {
        background: linear-gradient(145deg, #111827 0%, #0F172A 100%);
        border: 1px solid rgba(56, 189, 248, 0.16);
        border-radius: 10px;
        padding: 0.75rem 0.95rem;
    }
    div[data-testid="stMetricLabel"] {
        color: #94A3B8;
        font-size: 0.78rem;
        font-weight: 600;
        letter-spacing: 0.03em;
        text-transform: uppercase;
    }
    div[data-testid="stMetricValue"] {
        color: #F8FAFC;
        font-size: 1.45rem;
        font-weight: 700;
    }
    .stTabs [data-baseweb="tab-list"] {
        gap: 0.5rem;
        border-bottom: 1px solid #1E293B;
    }
    .stTabs [data-baseweb="tab"] {
        background-color: #111827;
        border-radius: 8px 8px 0 0;
        padding: 0.5rem 1.1rem;
        color: #94A3B8;
        font-weight: 600;
    }
    .stTabs [aria-selected="true"] {
        background-color: #1E293B;
        color: #00D4FF;
        border-bottom: 2px solid #00D4FF;
    }
    .header-banner {
        display: flex;
        justify-content: space-between;
        align-items: baseline;
        border-bottom: 1px solid #1E293B;
        padding-bottom: 0.5rem;
        margin-bottom: 0.85rem;
    }
    .header-title {
        font-size: 1.55rem;
        font-weight: 700;
        color: #F8FAFC;
        margin: 0;
    }
    .header-subtitle {
        font-size: 0.85rem;
        color: #94A3B8;
    }
</style>
"""
st.markdown(_DARK_CSS, unsafe_allow_html=True)


def _preset_to_df(preset_name: str) -> pd.DataFrame:
    preset = PRESET_PORTFOLIOS[preset_name]
    return pd.DataFrame(
        {"Ticker": list(preset.tickers), "Weight": list(preset.weights)}
    )


def _init_session_state() -> None:
    if "initialized" in st.session_state:
        return
    default_preset = PRESET_PORTFOLIOS[DEFAULT_PRESET_NAME]
    end_dt = date.today()
    start_dt = end_dt - timedelta(days=5 * 365)

    st.session_state["initialized"] = True
    st.session_state["last_preset"] = DEFAULT_PRESET_NAME
    st.session_state["editor_version"] = 0
    st.session_state["portfolio_df"] = _preset_to_df(DEFAULT_PRESET_NAME)
    st.session_state["active_params"] = {
        "preset": DEFAULT_PRESET_NAME,
        "tickers": default_preset.tickers,
        "weights": default_preset.weights,
        "start_date": start_dt.isoformat(),
        "end_date": end_dt.isoformat(),
        "benchmark": default_preset.benchmark,
        "rf": default_preset.risk_free_rate,
        "initial_capital": DEFAULT_INITIAL_CAPITAL,
        "rebalance_freq": "quarterly",
        "transaction_cost_bps": DEFAULT_TRANSACTION_COST_BPS,
        "cov_method": "ledoit_wolf",
        "alignment": "inner",
        "max_weight": 1.0,
        "currency_symbol": default_preset.currency_symbol,
    }


def _parse_editor_allocations(df: pd.DataFrame) -> tuple[tuple[str, ...], tuple[float, ...]]:
    """Parse and normalize tickers and weights from the sidebar allocation editor."""
    if df is None or df.empty:
        raise ValueError("Allocation table cannot be empty.")

    cleaned = df.dropna(subset=["Ticker", "Weight"]).copy()
    cleaned["Ticker"] = cleaned["Ticker"].astype(str).str.strip().str.upper()
    cleaned["Weight"] = pd.to_numeric(cleaned["Weight"], errors="coerce")
    cleaned = cleaned[(cleaned["Ticker"] != "") & cleaned["Weight"].notna()]
    cleaned = cleaned[cleaned["Weight"] > 0.0]

    if cleaned.empty:
        raise ValueError("Provide at least one valid ticker with a positive weight.")

    # Aggregate duplicate tickers if user entered the same symbol twice
    grouped = cleaned.groupby("Ticker", sort=False)["Weight"].sum()
    total = float(grouped.sum())
    if total <= 0.0:
        raise ValueError("Total portfolio weight must be strictly positive.")

    normalized = grouped / total
    return tuple(normalized.index.tolist()), tuple(float(v) for v in normalized.to_numpy())


@st.cache_data(ttl=3600, max_entries=16, show_spinner=False)
def _run_cached_analysis(
    tickers: tuple[str, ...],
    weights: tuple[float, ...],
    start_date: str,
    end_date: str,
    benchmark: str | None,
    initial_capital: float,
    rebalance_freq: RebalanceFrequency,
    transaction_cost_bps: float,
    rf: float,
    cov_method: CovarianceMethod,
    alignment: AlignmentMode,
    max_weight: float,
    currency_symbol: str,
) -> AnalysisResult:
    """Cached analysis runner keyed purely on immutable control values."""
    analyzer = PortfolioAnalyzer.from_tickers(
        tickers=tickers,
        weights=weights,
        start_date=start_date,
        end_date=end_date,
        benchmark=benchmark,
        initial_capital=initial_capital,
        rebalance_freq=rebalance_freq,
        transaction_cost_bps=transaction_cost_bps,
        rf=rf,
        cov_method=cov_method,
        alignment=alignment,
        max_weight=max_weight,
        currency_symbol=currency_symbol,
    )
    return analyzer.run()


def _render_sidebar() -> None:
    params = st.session_state["active_params"]
    preset_options = [*PRESET_PORTFOLIOS.keys(), "Custom"]
    current_preset = params["preset"]
    preset_idx = preset_options.index(current_preset) if current_preset in preset_options else 0

    with st.sidebar:
        st.markdown("### Portfolio Controls")
        with st.form("portfolio_controls", clear_on_submit=False):
            selected_preset = st.selectbox(
                "Preset Universe",
                options=preset_options,
                index=preset_idx,
                help="Select a preset universe or switch to Custom and edit tickers/weights.",
            )

            st.caption("Asset Universe & Target Weights (auto-normalized on submit)")
            edited_df = st.data_editor(
                st.session_state["portfolio_df"],
                num_rows="dynamic",
                hide_index=True,
                width="stretch",
                column_config={
                    "Ticker": st.column_config.TextColumn("Yahoo Ticker", required=True),
                    "Weight": st.column_config.NumberColumn(
                        "Weight", min_value=0.0, max_value=100.0, step=0.05, format="%.3f"
                    ),
                },
                key=f"alloc_editor_{st.session_state['editor_version']}",
            )

            col_d1, col_d2 = st.columns(2)
            start_input = col_d1.date_input(
                "Start Date",
                value=date.fromisoformat(params["start_date"]),
            )
            end_input = col_d2.date_input(
                "End Date",
                value=date.fromisoformat(params["end_date"]),
            )

            col_b1, col_b2 = st.columns(2)
            benchmark_input = col_b1.text_input(
                "Benchmark",
                value=params["benchmark"] or "",
                help="Yahoo Finance benchmark ticker (e.g. ^NSEI, ^GSPC). Leave blank for none.",
            )
            rf_pct_input = col_b2.number_input(
                "Risk-Free Rate (%)",
                min_value=0.0,
                max_value=20.0,
                value=float(params["rf"] * 100.0),
                step=0.25,
                format="%.2f",
            )

            col_r1, col_r2 = st.columns(2)
            rebalance_input = col_r1.selectbox(
                "Rebalancing",
                options=list(REBALANCE_FREQUENCIES),
                index=list(REBALANCE_FREQUENCIES).index(params["rebalance_freq"]),
                format_func=lambda f: REBALANCE_LABELS[f],
            )
            cost_bps_input = col_r2.number_input(
                "Tx Cost (bps)",
                min_value=0.0,
                max_value=200.0,
                value=float(params["transaction_cost_bps"]),
                step=5.0,
                format="%.1f",
            )

            col_c1, col_c2 = st.columns(2)
            cov_options: list[CovarianceMethod] = ["ledoit_wolf", "sample"]
            cov_input = col_c1.selectbox(
                "Covariance",
                options=cov_options,
                index=cov_options.index(params["cov_method"]),
                format_func=lambda m: COVARIANCE_LABELS[m],
            )
            align_options: list[AlignmentMode] = ["inner", "ffill"]
            align_input = col_c2.selectbox(
                "Calendar Join",
                options=align_options,
                index=align_options.index(params["alignment"]),
                format_func=lambda a: "Inner (Same Mkt)" if a == "inner" else "FFill (Cross-Mkt)",
            )

            col_w1, col_w2 = st.columns(2)
            capital_input = col_w1.number_input(
                "Initial Capital",
                min_value=10_000.0,
                max_value=1_000_000_000.0,
                value=float(params["initial_capital"]),
                step=100_000.0,
                format="%.0f",
            )
            max_weight_pct = col_w2.number_input(
                "Max Asset Wt (%)",
                min_value=10.0,
                max_value=100.0,
                value=float(params["max_weight"] * 100.0),
                step=5.0,
                format="%.0f",
            )

            submitted = st.form_submit_button(
                "Run Analysis",
                type="primary",
                width="stretch",
            )

        if submitted:
            if selected_preset != "Custom" and selected_preset != st.session_state["last_preset"]:
                preset_obj = PRESET_PORTFOLIOS[selected_preset]
                st.session_state["last_preset"] = selected_preset
                st.session_state["portfolio_df"] = _preset_to_df(selected_preset)
                st.session_state["editor_version"] += 1
                st.session_state["active_params"] = {
                    "preset": selected_preset,
                    "tickers": preset_obj.tickers,
                    "weights": preset_obj.weights,
                    "start_date": start_input.isoformat(),
                    "end_date": end_input.isoformat(),
                    "benchmark": preset_obj.benchmark,
                    "rf": preset_obj.risk_free_rate,
                    "initial_capital": float(capital_input),
                    "rebalance_freq": rebalance_input,
                    "transaction_cost_bps": float(cost_bps_input),
                    "cov_method": cov_input,
                    "alignment": align_input,
                    "max_weight": float(max_weight_pct) / 100.0,
                    "currency_symbol": preset_obj.currency_symbol,
                }
                st.rerun()

            try:
                tickers, weights = _parse_editor_allocations(edited_df)
            except ValueError as exc:
                st.error(str(exc))
                return

            currency = (
                PRESET_PORTFOLIOS[selected_preset].currency_symbol
                if selected_preset in PRESET_PORTFOLIOS
                else ("₹" if any(t.endswith((".NS", ".BO")) for t in tickers) else "$")
            )
            st.session_state["last_preset"] = selected_preset
            st.session_state["portfolio_df"] = pd.DataFrame(
                {"Ticker": list(tickers), "Weight": list(weights)}
            )
            st.session_state["active_params"] = {
                "preset": selected_preset,
                "tickers": tickers,
                "weights": weights,
                "start_date": start_input.isoformat(),
                "end_date": end_input.isoformat(),
                "benchmark": benchmark_input.strip() or None,
                "rf": float(rf_pct_input) / 100.0,
                "initial_capital": float(capital_input),
                "rebalance_freq": rebalance_input,
                "transaction_cost_bps": float(cost_bps_input),
                "cov_method": cov_input,
                "alignment": align_input,
                "max_weight": float(max_weight_pct) / 100.0,
                "currency_symbol": currency,
            }


def _fmt_pct(value: float, decimals: int = 2) -> str:
    if pd.isna(value):
        return "N/A"
    return f"{value * 100:.{decimals}f}%"


def _fmt_num(value: float, decimals: int = 2) -> str:
    if pd.isna(value):
        return "N/A"
    return f"{value:.{decimals}f}"


def _render_overview_tab(result: AnalysisResult) -> None:
    ret = result.return_summary
    risk = result.risk
    dd = risk.drawdown
    bench = result.benchmark
    attr = result.benchmark_attribution

    cagr_delta = _fmt_pct(ret.cagr - bench.return_summary.cagr) + " vs Bench" if bench else None
    vol_delta = (
        _fmt_pct(risk.annualized_volatility - bench.annualized_volatility) + " vs Bench"
        if bench
        else None
    )
    sharpe_delta = (
        _fmt_num(risk.sharpe_ratio - bench.sharpe_ratio) + " vs Bench" if bench else None
    )
    sortino_delta = (
        _fmt_num(risk.sortino_ratio - bench.sortino_ratio) + " vs Bench" if bench else None
    )
    mdd_delta = (
        _fmt_pct(dd.max_drawdown - bench.drawdown.max_drawdown) + " vs Bench" if bench else None
    )

    k1, k2, k3, k4, k5, k6 = st.columns(6)
    k1.metric("CAGR (Net)", _fmt_pct(ret.cagr), delta=cagr_delta)
    k2.metric(
        "Ann. Volatility",
        _fmt_pct(risk.annualized_volatility),
        delta=vol_delta,
        delta_color="inverse",
    )
    k3.metric("Sharpe Ratio", _fmt_num(risk.sharpe_ratio), delta=sharpe_delta)
    k4.metric("Sortino Ratio", _fmt_num(risk.sortino_ratio), delta=sortino_delta)
    k5.metric("Max Drawdown", _fmt_pct(dd.max_drawdown), delta=mdd_delta)
    k6.metric(
        f"Beta vs {bench.name}" if bench else "Beta",
        _fmt_num(attr.beta) if attr else "N/A",
        delta=f"R² {_fmt_num(attr.r_squared)}" if attr else None,
        delta_color="off",
    )

    perf_fig = plot_performance_and_drawdown(
        simulation=result.simulation,
        portfolio_underwater=dd.underwater,
        benchmark_value=bench.value_series if bench else None,
        benchmark_underwater=bench.drawdown.underwater if bench else None,
        benchmark_name=bench.name if bench else "Benchmark",
        currency_symbol=result.currency_symbol,
    )
    st.plotly_chart(
        perf_fig,
        width="stretch",
        config={"displayModeBar": True, "displaylogo": False},
    )

    s1, s2, s3, s4, s5, s6 = st.columns(6)
    s1.metric("Cumulative Return", _fmt_pct(ret.cumulative_return))
    s2.metric("Calmar Ratio", _fmt_num(risk.calmar_ratio))
    s3.metric("PSR (vs SR > 0)", _fmt_pct(risk.probabilistic_sharpe_ratio, decimals=1))
    s4.metric("Ulcer Index", _fmt_pct(dd.ulcer_index))
    s5.metric(
        "Max DD Recovery",
        f"{dd.max_recovery_duration_days}d" + (" (Ongoing)" if dd.is_ongoing else ""),
    )
    s6.metric(
        "Ending Value",
        f"{result.currency_symbol}{result.simulation.final_value:,.0f}",
    )


def _render_risk_tab(result: AnalysisResult) -> None:
    tail = result.risk.tail_risk
    tail_df = tail.to_dataframe().copy()
    for col in tail_df.columns:
        if col != "Confidence":
            tail_df[col] = tail_df[col].map(lambda v: f"{v * 100:.2f}%")

    m1, m2, m3 = st.columns([2.2, 1, 1])
    with m1:
        st.markdown("##### 1-Day Value at Risk (VaR) & Expected Shortfall (CVaR)")
        st.dataframe(tail_df, hide_index=True, width="stretch")
    m2.metric("Daily Return Skewness", _fmt_num(tail.skewness, 3))
    m3.metric("Excess Kurtosis", _fmt_num(tail.excess_kurtosis, 3))

    c1, c2 = st.columns(2)
    with c1:
        st.plotly_chart(
            plot_return_distribution(result.simulation.net_returns, tail),
            width="stretch",
            config={"displaylogo": False},
        )
    with c2:
        st.plotly_chart(
            plot_correlation_heatmap(result.risk.correlation_matrix),
            width="stretch",
            config={"displaylogo": False},
        )

    st.plotly_chart(
        plot_rolling_risk_metrics(
            result.risk.rolling_60d_volatility,
            result.risk.rolling_60d_sharpe,
        ),
        width="stretch",
        config={"displaylogo": False},
    )


def _render_attribution_optimization_tab(result: AnalysisResult) -> None:
    c1, c2 = st.columns([1.45, 1.0])
    with c1:
        st.plotly_chart(
            plot_weight_vs_risk_contribution(
                result.risk_attribution.weights,
                result.risk_attribution.pcr,
            ),
            width="stretch",
            config={"displaylogo": False},
        )
    with c2:
        st.markdown("##### Benchmark Attribution Summary")
        if result.benchmark_attribution is not None:
            st.dataframe(
                result.benchmark_attribution.to_dataframe(),
                hide_index=True,
                width="stretch",
            )
        else:
            st.info(
                "Specify a benchmark ticker in the sidebar to compute Beta, Alpha, and Capture."
            )

        risk_df = result.risk_attribution.to_dataframe().copy()
        risk_df["Capital Weight"] = risk_df["Capital Weight"].map(lambda v: f"{v * 100:.1f}%")
        risk_df["MCTR"] = risk_df["MCTR"].map(lambda v: f"{v * 100:.2f}%")
        risk_df["CTR"] = risk_df["CTR"].map(lambda v: f"{v * 100:.2f}%")
        risk_df["PCR"] = risk_df["PCR"].map(lambda v: f"{v * 100:.1f}%")
        st.markdown("##### Euler Risk Decomposition")
        st.dataframe(risk_df, width="stretch")

    o1, o2 = st.columns([1.35, 1.0])
    with o1:
        st.plotly_chart(
            plot_efficient_frontier(result.optimization),
            width="stretch",
            config={"displaylogo": False},
        )
    with o2:
        st.markdown("##### Strategy Comparison")
        summary_df = result.optimization.summary_table().copy()
        summary_df["Expected Return"] = summary_df["Expected Return"].map(
            lambda v: f"{v * 100:.2f}%"
        )
        summary_df["Volatility"] = summary_df["Volatility"].map(lambda v: f"{v * 100:.2f}%")
        summary_df["Sharpe Ratio"] = summary_df["Sharpe Ratio"].map(lambda v: f"{v:.2f}")
        st.dataframe(summary_df, hide_index=True, width="stretch")

        st.markdown("##### Optimal Portfolio Weights")
        weights_df = result.optimization.weights_table().copy()
        for col in weights_df.columns:
            weights_df[col] = weights_df[col].map(lambda v: f"{v * 100:.1f}%")
        st.dataframe(weights_df, width="stretch")


def _render_drift_stress_tab(result: AnalysisResult) -> None:
    sim = result.simulation
    cur = result.currency_symbol
    cost_drag = sim.final_gross_value - sim.final_value

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Rebalance Events", f"{len(sim.rebalance_dates)}")
    k2.metric("Cumulative Turnover", f"{sim.cumulative_turnover * 100:.1f}%")
    k3.metric("Total Tx Costs", f"{cur}{sim.total_transaction_cost:,.0f}")
    k4.metric("Gross vs Net Drag", f"{cur}{cost_drag:,.0f}")

    c1, c2 = st.columns(2)
    with c1:
        st.plotly_chart(
            plot_weight_drift(sim.weight_history),
            width="stretch",
            config={"displaylogo": False},
        )
    with c2:
        st.plotly_chart(
            plot_gross_vs_net_impact(sim, currency_symbol=cur),
            width="stretch",
            config={"displaylogo": False},
        )

    st.markdown("##### Historical & Worst Rolling 30-Day Stress Tests")
    stress_df = StressTestResult.to_dataframe(result.stress_tests).copy()
    for col in (
        "Portfolio Return",
        "Portfolio Max DD",
        "Portfolio Ann. Vol",
        "Benchmark Return",
        "Benchmark Max DD",
    ):
        stress_df[col] = stress_df[col].map(lambda v: "N/A" if pd.isna(v) else f"{v * 100:.2f}%")
    st.dataframe(stress_df, hide_index=True, width="stretch")


def main() -> None:
    """Render sidebar controls and four-tab portfolio analytics workspace."""
    _init_session_state()
    _render_sidebar()

    params = st.session_state["active_params"]
    rebal_label = REBALANCE_LABELS[params["rebalance_freq"]]
    cost_bps = params["transaction_cost_bps"]
    st.markdown(
        f"""
        <div class="header-banner">
            <div class="header-title">Quant Portfolio Return &amp; Risk Analyzer</div>
            <div class="header-subtitle">
                Universe: <b>{params['preset']}</b> &nbsp;|&nbsp;
                Window: {params['start_date']} to {params['end_date']} &nbsp;|&nbsp;
                Rebalance: {rebal_label} ({cost_bps:.0f} bps)
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    with st.spinner("Fetching market data and running quantitative engine..."):
        try:
            result = _run_cached_analysis(
                tickers=params["tickers"],
                weights=params["weights"],
                start_date=params["start_date"],
                end_date=params["end_date"],
                benchmark=params["benchmark"],
                initial_capital=params["initial_capital"],
                rebalance_freq=params["rebalance_freq"],
                transaction_cost_bps=params["transaction_cost_bps"],
                rf=params["rf"],
                cov_method=params["cov_method"],
                alignment=params["alignment"],
                max_weight=params["max_weight"],
                currency_symbol=params["currency_symbol"],
            )
        except (MarketDataError, ValueError) as exc:
            st.error(f"Analysis halted: {exc}")
            st.info(
                "Verify Yahoo Finance ticker symbols (e.g. HDFCBANK.NS, ^NSEI), "
                "date range coverage, and weight constraints in the sidebar."
            )
            return

    tab_overview, tab_risk, tab_attr, tab_drift = st.tabs(
        [
            "Overview & Performance",
            "Risk & Tail Analytics",
            "Attribution & Optimisation",
            "Drift, Costs & Stress Tests",
        ]
    )

    with tab_overview:
        _render_overview_tab(result)
    with tab_risk:
        _render_risk_tab(result)
    with tab_attr:
        _render_attribution_optimization_tab(result)
    with tab_drift:
        _render_drift_stress_tab(result)


if __name__ == "__main__":
    main()
