# Quant Portfolio Return & Risk Analyzer

[![CI](https://github.com/VeDaAnT-171/quant-portfolio-analyzer/actions/workflows/ci.yml/badge.svg)](https://github.com/VeDaAnT-171/quant-portfolio-analyzer/actions/workflows/ci.yml)
[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://quant-portfolio-analyzer-dcysbhqjfbs3qj7fmzikmo.streamlit.app/)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](https://www.python.org/downloads/)
[![Lint: Ruff](https://img.shields.io/badge/lint-ruff-261230.svg)](https://github.com/astral-sh/ruff)
[![Tests: Pytest](https://img.shields.io/badge/tests-pytest-0A9EDC.svg)](https://docs.pytest.org/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](https://opensource.org/licenses/MIT)

**[Live Interactive Dashboard →](https://quant-portfolio-analyzer-dcysbhqjfbs3qj7fmzikmo.streamlit.app/)**

A production-grade quantitative portfolio analytics Python package (`quant_analyzer`) and decoupled institutional Streamlit dashboard (`app/dashboard.py`) for simulating drifting multi-asset portfolios, decomposing Euler & benchmark risk, computing tail risk (VaR/CVaR/Cornish-Fisher), running Ledoit-Wolf mean-variance & risk-parity optimization, and stress testing historical drawdowns.

---

## Architecture

The financial engine is strictly decoupled from the UI layer: `app/dashboard.py` contains **zero financial math**, delegating all computation to `PortfolioAnalyzer` and chart rendering to pure Plotly builders in `quant_analyzer.visualization`.

```mermaid
flowchart LR
    YF[yfinance Auto-Adjusted Close] --> Loader[data/loader.py\nRetry & Validation]
    Loader <--> Cache[data/cache.py\nParquet TTL + Calendar Join]
    Cache --> Facade[PortfolioAnalyzer\n__init__.py]
    Facade --> Sim[engine/portfolio.py\nDrift, Rebalance, Costs]
    Sim --> Ret[engine/returns.py\nCAGR & Rolling Returns]
    Sim --> Risk[engine/risk.py\nLedoit-Wolf, Ratios, VaR, DD]
    Risk --> Attr[engine/attribution.py\nEuler PCR, Beta, Alpha, Capture]
    Risk --> Opt[engine/optimizer.py\nSLSQP Frontier & Stress Tests]
    Attr --> Plots[visualization/plots.py\nDark Plotly Builders]
    Opt --> Plots
    Plots --> UI[app/dashboard.py\nThin 4-Tab Streamlit UI]
```

### Repository Structure

```text
quant-portfolio-analyzer/
├── .github/workflows/ci.yml        # Automated Ruff lint & Pytest matrix (Python 3.11, 3.12)
├── src/quant_analyzer/
│   ├── __init__.py                 # PortfolioAnalyzer facade & AnalysisResult
│   ├── config.py                   # 252 trading days, 6.5% Rf, Indian/US presets
│   ├── data/
│   │   ├── cache.py                # Per-ticker Parquet cache (24h TTL) & calendar join
│   │   └── loader.py               # yfinance Adjusted Close loader with backoff retry
│   ├── engine/
│   │   ├── portfolio.py            # Daily drifted weights, periodic rebalance, turnover costs
│   │   ├── returns.py              # Simple/log returns, CAGR, rolling 60D/252D returns
│   │   ├── risk.py                 # Ledoit-Wolf cov, Sharpe/Sortino/Calmar/PSR, MDD, VaR/CVaR
│   │   ├── attribution.py          # Euler MCTR/PCR, OLS Beta, Alpha, TE, IR, Capture
│   │   └── optimizer.py            # SLSQP Max Sharpe, Min Vol, Risk Parity, Stress Tests
│   └── visualization/
│       └── plots.py                # Theme-consistent Plotly figures (hovermode="x unified")
├── app/dashboard.py                # High-density 4-tab Streamlit dashboard (sidebar st.form)
├── notebooks/case_study_india.ipynb# Executed 5-year Indian multi-asset case study vs ^NSEI
├── tests/                          # Deterministic unit test suites (mocked yfinance)
├── pyproject.toml                  # Build config, dependencies, Ruff & Pytest settings
└── requirements.txt                # Cross-platform pins for Streamlit Community Cloud
```

---

## Mathematical Framework

### 1. Daily Weight Drift & Rebalancing Turnover

Starting from initial capital $V_0$ and target weights $w_{i,0} = w_{i,\text{target}}$, daily drifted weights evolve endogenously with asset simple returns $r_{i,t}$:

$$w_{i,t}^{\text{drifted}} = \frac{w_{i,t-1}(1 + r_{i,t})}{\sum_{j=1}^N w_{j,t-1}(1 + r_{j,t})}$$

On scheduled rebalance dates (Monthly, Quarterly, Annually), one-way turnover $\tau_t$ and transaction cost deduction $C_t$ (at basis-point cost rate $c = \text{bps} / 10{,}000$) are computed as:

$$\tau_t = \frac{1}{2} \sum_{i=1}^N \left| w_{i,\text{target}} - w_{i,t}^{\text{drifted}} \right|, \qquad V_t^{\text{net}} = V_t^{\text{pre}} \left(1 - \tau_t \cdot c\right)$$

### 2. Risk-Adjusted Ratios & Probabilistic Sharpe Ratio (PSR)

Using daily excess returns $e_t = r_{p,t} - r_f / 252$, the Bailey & López de Prado (2012) Probabilistic Sharpe Ratio tests the non-annualised Sharpe $\widehat{\text{SR}}$ against a threshold $\text{SR}^*_0 = \text{SR}^*_{\text{ann}} / \sqrt{252}$ while adjusting for skewness $\hat{\gamma}_3$ and excess kurtosis $\kappa_{\text{excess}}$:

$$\widehat{\text{PSR}}(\text{SR}^*) = \Phi\left( \frac{(\widehat{\text{SR}} - \text{SR}^*_0)\sqrt{n - 1}}{\sqrt{1 - \hat{\gamma}_3 \widehat{\text{SR}} + \frac{\kappa_{\text{excess}} + 2}{4} \widehat{\text{SR}}^2}} \right)$$

### 3. Tail Risk: Parametric & Cornish-Fisher VaR

For confidence $1 - \alpha \in \{0.95, 0.99\}$ with normal quantile $z_\alpha = \Phi^{-1}(\alpha)$, sample skewness $S$, and excess kurtosis $K$:

$$z_{\text{CF}} = z_\alpha + \frac{1}{6}(z_\alpha^2 - 1)S + \frac{1}{24}(z_\alpha^3 - 3z_\alpha)K - \frac{1}{36}(2z_\alpha^3 - 5z_\alpha)S^2, \qquad \text{VaR}_{\text{CF}} = \mu + z_{\text{CF}}\sigma$$

### 4. Euler Risk Decomposition & CAPM Attribution

Given annualised covariance matrix $\mathbf{\Sigma}$ (Ledoit-Wolf shrinkage or sample) and portfolio volatility $\sigma_p = \sqrt{\mathbf{w}^\top \mathbf{\Sigma} \mathbf{w}}$:

$$\text{MCTR}_i = \frac{(\mathbf{\Sigma}\mathbf{w})_i}{\sigma_p}, \qquad \text{PCR}_i = \frac{w_i \cdot \text{MCTR}_i}{\sigma_p}, \qquad \sum_{i=1}^N \text{PCR}_i = 1.0$$

Benchmark attribution computes OLS CAPM $\beta$ and annualised Jensen's $\alpha$, Tracking Error $\text{TE} = \sqrt{252}\,\sigma(r_p - r_b)$, Information Ratio, and geometric Up/Down-Market Capture Ratios.

### 5. Long-Only SLSQP Optimization

Subject to $\sum_i w_i = 1$ and $0 \le w_i \le w_{\max}$, SLSQP solves:
- **Max Sharpe:** $\min_{\mathbf{w}} -\frac{\mathbf{w}^\top\boldsymbol{\mu} - r_f}{\sqrt{\mathbf{w}^\top\mathbf{\Sigma}\mathbf{w}}}$
- **Min Volatility:** $\min_{\mathbf{w}} \mathbf{w}^\top\mathbf{\Sigma}\mathbf{w}$
- **Risk Parity (ERC):** $\min_{\mathbf{w}} \sum_{i=1}^N \left(\text{PCR}_i(\mathbf{w}) - \frac{1}{N}\right)^2$

---

## Financial Assumptions & Caveats

- **Adjusted Close Pricing (`auto_adjust=True`):** Asset prices reflect split- and dividend-adjusted closes via Yahoo Finance; dividends are implicitly reinvested without dividend withholding tax. Note that Indian liquid ETFs (e.g., `LIQUIDBEES.NS`) declare daily IDCW units rather than appreciating smoothly in spot price, so Yahoo Finance historical prices may understate true money-market carry if dividend adjustments are incomplete.
- **Trading Calendar (`TRADING_DAYS = 252`):** All return annualisations, volatility scaling, and CAPM alphas assume 252 trading days per year. Single-exchange universes default to an `inner` join; cross-market universes support forward-fill capped at 3 consecutive missing trading days.
- **Risk-Free Rate Proxy (`rf = 6.5%`):** Default annualised risk-free rate approximates Indian 91-day T-Bill yields (configurable via API and dashboard).
- **Transaction Cost Assumption (`20 bps`):** Default one-way turnover deduction of 20 bps approximates Indian equity delivery STT, brokerage, exchange/SEBI turnover fees, stamp duty, and execution slippage.
- **Survivorship & Lookback Bias:** Preset large-cap Indian tickers (`HDFCBANK.NS`, `TCS.NS`, `RELIANCE.NS`, `ICICIBANK.NS`) represent surviving market leaders; historical optimization uses full-sample mean/covariance estimates (in-sample upper bound, not out-of-sample walk-forward alpha).

---

## Quickstart

### 1. Installation

```bash
git clone https://github.com/VeDaAnT-171/quant-portfolio-analyzer.git
cd quant-portfolio-analyzer
python -m venv .venv
# Windows: .venv\Scripts\activate  |  macOS/Linux: source .venv/bin/activate
pip install -e ".[dev]"
```

### 2. Python Library Usage

```python
from quant_analyzer import PortfolioAnalyzer

result = PortfolioAnalyzer.from_preset(
    preset_name="India Multi-Asset Core",
    start_date="2020-01-01",
    end_date="2025-12-31",
    rebalance_freq="quarterly",
    transaction_cost_bps=20.0,
).run()

print(f"Net CAGR:       {result.return_summary.cagr:.2%}")
print(f"Volatility:     {result.risk.annualized_volatility:.2%}")
print(f"Sharpe / PSR:   {result.risk.sharpe_ratio:.2f} / {result.risk.probabilistic_sharpe_ratio:.1%}")
print(f"Max Drawdown:   {result.risk.drawdown.max_drawdown:.2%}")
print(f"Beta vs ^NSEI:  {result.benchmark_attribution.beta:.2f}")
print("\nOptimal Portfolio Weights:")
print(result.optimization.weights_table().round(4))
```

### 3. Launch Interactive Dashboard

```bash
streamlit run app/dashboard.py
```

### 4. Run Tests & Linter

```bash
ruff check .
pytest -v
```

### 5. Deploy on Streamlit Community Cloud

1. Push this repository to GitHub.
2. In [Streamlit Community Cloud](https://share.streamlit.io/), select **New app**.
3. Set **Main file path** to `app/dashboard.py` (dependencies are automatically resolved from `requirements.txt`, which includes `.` to install `quant_analyzer`).
4. Click **Deploy**.
