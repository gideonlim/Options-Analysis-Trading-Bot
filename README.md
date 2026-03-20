# Options Analysis & Trading Bot

A quant-grade options trading bot that systematically harvests the Volatility Risk Premium (VRP) through automated premium selling on US equity options. Built for the Alpaca broker with a full pipeline from market data ingestion through signal generation, risk management, and order execution.

## What It Does

The bot identifies opportunities where implied volatility exceeds realized volatility — the well-documented VRP — and sells options premium via short puts, credit spreads, iron condors, and strangles. Every decision flows through a multi-layer intelligence stack:

1. **Volatility Analysis** — Four realized volatility estimators (Close-to-Close, Parkinson, Garman-Klass, Yang-Zhang) compared against ATM implied volatility from live options chains
2. **GARCH Forecasting** — GJR-GARCH(1,1) models fitted via MLE to forecast future realized volatility, with an asymmetric leverage term capturing the fact that bad news amplifies vol more than good news
3. **Regime Detection** — A 3-state Hidden Markov Model (Bull/Correction/Crisis) trained with Baum-Welch EM determines current market regime and adjusts position sizing accordingly
4. **ML Ensemble** — Random Forest + Gradient Boosted Trees stacked with GARCH via a constrained OLS meta-learner, validated through purged walk-forward cross-validation to prevent lookahead bias
5. **Composite Scoring** — Signals weighted across VRP (35%), IV Rank (30%), Regime (25%), and Term Structure (10%) to produce a 0–100 actionability score
6. **Risk Management** — Kelly Criterion sizing with fractional scaling, portfolio-level Greeks limits, daily/weekly loss kill switches, and per-position circuit breakers
7. **Automated Execution** — Contract selection by delta target with liquidity filtering, credit spread construction, and order submission with retry logic and simulated slippage in dry-run mode

The entire ML and math stack is implemented in pure NumPy — no scipy, sklearn, xgboost, or torch dependencies at runtime.

## Quick Start

### Prerequisites

- Python 3.10+
- An [Alpaca](https://alpaca.markets) account (free paper trading account works)

### Installation

```bash
git clone <repo-url>
cd "Quant Options Analysis and Trade Bot"
pip install -e .
```

### Configuration

Copy the example environment file and add your Alpaca API keys:

```bash
cp .env.example .env
```

Edit `.env` with your credentials:

```env
ALPACA_API_KEY=your_paper_api_key_here
ALPACA_SECRET_KEY=your_paper_secret_key_here
ALPACA_BASE_URL=https://paper-api.alpaca.markets

WATCHLIST=SPY,QQQ,AAPL,MSFT,AMZN,NVDA,TSLA,META,GOOGL,AMD,JPM,BAC
ACCOUNT_SIZE=25000
MAX_POSITION_PCT=0.05
RISK_FREE_RATE=0.05
DATA_FEED=iex
LOG_LEVEL=INFO
```

Get your API keys from the [Alpaca Paper Trading Dashboard](https://app.alpaca.markets/paper/dashboard/overview).

### Running

**Diagnostics mode** — runs the full Phase 1–4 pipeline and prints detailed analysis for each symbol (volatility snapshots, GARCH parameters, regime probabilities, signal scores):

```bash
python -m options_bot.main
```

**Paper trading** — runs a single cycle of the automated 7-step trading pipeline in dry-run mode (simulated fills, no real orders):

```bash
python -m options_bot.main --paper
```

**Continuous paper trading** — loops on a configurable interval with graceful shutdown (Ctrl+C):

```bash
python -m options_bot.main --paper --continuous --interval 3600
```

**Live paper orders** — submits real orders to Alpaca's paper trading API instead of simulating fills locally:

```bash
python -m options_bot.main --paper --continuous --live
```

### Running Tests

The test suite is standalone with no pytest dependency required:

```bash
python run_tests.py
```

All 112 tests should pass. The suite covers volatility math, BSM pricing, Greeks, IV solving, GARCH fitting, HMM regime detection, ML models, risk management, order execution, contract selection, performance tracking, and the trading loop.

## Architecture

```
DataEngine (Alpaca API: prices, options chains, account)
  → VolatilityEngine (BSM pricing, Greeks, IV solver, 4 RV estimators)
  → FeaturePipeline (24 rolling features: RV ratios, ATR, RSI, Bollinger, volume)
  → IVEngine (ATM IV from live options snapshots, IV surface)
  → GARCH/GJR-GARCH (MLE volatility forecasting, Nelder-Mead optimizer)
  → RegimeDetector (3-state HMM, Baum-Welch EM)
  → SignalEngine (composite scoring → strategy recommendations)
  → ML Models (RandomForest, GBT, GRU → VolEnsemble stacking)
  → RiskManager (Kelly sizing, Greeks limits, kill switches)
  → ExecutionEngine (Alpaca orders, dry-run mode, spread construction)
  → ContractSelector (delta targeting, liquidity filtering)
  → PerformanceTracker (trade journal, equity curve, Sharpe/Sortino/drawdown)
  → TradingLoop (7-step automated pipeline, continuous mode)
```

## Project Structure

```
├── pyproject.toml                # Project config and dependencies
├── .env.example                  # Environment template
├── run_tests.py                  # 112-test standalone suite
├── CLAUDE_CONTEXT.md             # Detailed developer context file
├── src/options_bot/
│   ├── config.py                 # AppConfig (dataclasses + dotenv)
│   ├── models.py                 # Domain models: OHLCV, OptionContract, Greeks, etc.
│   ├── exceptions.py             # Error hierarchy
│   ├── data_engine.py            # Alpaca API wrapper (IEX/SIP, paginated chains)
│   ├── volatility_engine.py      # BSM, Greeks, IV solver, RV estimators
│   ├── feature_pipeline.py       # 24-column rolling feature matrix
│   ├── iv_engine.py              # ATM IV extraction, IV surface builder
│   ├── garch.py                  # GARCH(1,1) + GJR-GARCH (pure numpy MLE)
│   ├── regime.py                 # 3-state HMM regime detection
│   ├── signal_engine.py          # Composite scoring + strategy selection
│   ├── ml_models.py              # DecisionTree, RandomForest, GBT, GRU (pure numpy)
│   ├── ml_pipeline.py            # VolEnsemble stacking, walk-forward CV
│   ├── risk_manager.py           # Kelly Criterion, portfolio Greeks, kill switches
│   ├── execution_engine.py       # Order execution, dry-run, spreads
│   ├── contract_selector.py      # Delta targeting, spread construction
│   ├── performance_tracker.py    # Trade journal, equity curve, metrics
│   ├── trading_loop.py           # 7-step automated trading pipeline
│   ├── logging_config.py         # Logging setup
│   └── main.py                   # CLI entry point
├── data/                         # Generated feature CSVs
└── logs/                         # Runtime logs
```

## Trading Pipeline

Each cycle of the paper trading loop executes seven steps:

1. **Pre-market checks** — Fetch account info, check kill switches, sync open positions with Alpaca
2. **Signal generation** — Run the full analysis pipeline for each symbol in the watchlist (vol analysis, GARCH forecast, regime detection, composite scoring)
3. **Position management** — Close winners at 50% profit target, close losers at max loss threshold, roll positions approaching expiration
4. **Contract selection** — For actionable signals, find optimal option contracts by delta target with liquidity filtering; construct spreads at configured width
5. **Order execution** — Submit orders through the execution engine (dry-run simulated fills or live Alpaca orders), with risk validation enforced before every trade
6. **Performance update** — Record daily equity snapshot, log trade outcomes
7. **Report** — Print cycle summary and cumulative performance metrics (Sharpe, Sortino, drawdown, win rate, profit factor)

## Strategies

The bot selects strategies based on the composite signal score and current market regime:

| Strategy | When Selected | Structure |
|---|---|---|
| Short Put | High VRP + Bull regime | Sell OTM put at target delta |
| Put Credit Spread | Moderate VRP or Correction | Sell put spread (5% width) |
| Call Credit Spread | Elevated call IV | Sell call spread (5% width) |
| Iron Condor | High IV Rank + low directional bias | Put spread + call spread |
| Short Strangle | Very high VRP + strong Bull | Sell OTM put + OTM call |
| No Trade | Crisis regime or low score | Stay flat |

## Risk Controls

The risk management layer enforces limits at every level:

- **Position sizing**: Fractional Kelly Criterion (25%) with correlation adjustment across correlated positions, hard-capped at 10% of account per trade
- **Portfolio Greeks**: Maximum absolute delta, gamma, and vega exposure across all open positions
- **Kill switches**: Daily loss limit (2%), weekly loss limit (5%), equity drawdown from peak (10%), per-position max loss (100% of premium received)
- **Entry gates**: Minimum IV Rank threshold, VIX ceiling, kill switch status check before any new trade
- **Exit rules**: Profit target at 50% of max profit, time-based exit approaching expiration, stop-loss at configured max loss

## Performance Tracking

The bot maintains persistent records across restarts:

- `trade_journal.json` — Every trade with entry/exit prices, P&L, strategy, holding period
- `equity_curve.csv` — Daily equity snapshots for charting
- `performance_metrics.json` — Sharpe ratio, Sortino ratio, max drawdown, win rate, profit factor, per-strategy breakdown
- `bot_state.json` — Cumulative run statistics

## Configuration Reference

| Variable | Default | Description |
|---|---|---|
| `ALPACA_API_KEY` | — | Alpaca API key (required) |
| `ALPACA_SECRET_KEY` | — | Alpaca secret key (required) |
| `ALPACA_BASE_URL` | `https://paper-api.alpaca.markets` | Paper or live endpoint |
| `WATCHLIST` | `SPY,QQQ` | Comma-separated symbols to trade |
| `ACCOUNT_SIZE` | `25000` | Account size for position sizing |
| `MAX_POSITION_PCT` | `0.05` | Max allocation per position (5%) |
| `RISK_FREE_RATE` | `0.05` | Annual risk-free rate for BSM |
| `DATA_FEED` | `iex` | `iex` (free, 15-min delayed) or `sip` (paid, real-time) |
| `LOG_LEVEL` | `INFO` | Logging verbosity |

## Data Feed Notes

The free IEX feed provides 15-minute delayed data, which is fine for daily-bar strategies and end-of-day analysis. Options snapshots use the `indicative` feed on the free tier. For real-time options data, an OPRA subscription is required (set `DATA_FEED=sip`).

## Disclaimer

This software is for educational and research purposes. Options trading involves substantial risk of loss. Past performance does not guarantee future results. Always paper trade extensively before risking real capital, and never trade with money you cannot afford to lose. This is not financial advice.
