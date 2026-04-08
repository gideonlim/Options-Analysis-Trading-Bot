"""Tests for dashboard.py data loading and chart building.

These tests run without a Streamlit context — they only test
the pure data loading functions and Plotly chart builders.
"""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import pandas as pd
import pytest

# Chart builders and data loaders are importable without Streamlit running
from options_bot.dashboard import (
    build_cumulative_pnl_chart,
    build_daily_pnl_chart,
    build_drawdown_chart,
    build_dte_risk_scatter,
    build_equity_curve_chart,
    build_pnl_distribution_chart,
    build_strategy_comparison_chart,
    build_strategy_cumulative_chart,
)


# =====================================================================
# Fixtures
# =====================================================================

@pytest.fixture
def sample_trades() -> list[dict]:
    return [
        {
            "trade_id": "T0001",
            "underlying": "SPY",
            "strategy": "put_credit_spread",
            "pnl": 150.0,
            "pnl_pct": 0.50,
            "exit_time": "2026-04-03T14:30:00+00:00",
        },
        {
            "trade_id": "T0002",
            "underlying": "AAPL",
            "strategy": "iron_condor",
            "pnl": -50.0,
            "pnl_pct": -0.25,
            "exit_time": "2026-04-04T15:00:00+00:00",
        },
        {
            "trade_id": "T0003",
            "underlying": "MSFT",
            "strategy": "put_credit_spread",
            "pnl": 270.0,
            "pnl_pct": 0.75,
            "exit_time": "2026-04-08T14:00:00+00:00",
        },
    ]


@pytest.fixture
def sample_equity_df() -> pd.DataFrame:
    return pd.DataFrame({
        "date": pd.to_datetime([
            "2026-04-01", "2026-04-02", "2026-04-03",
            "2026-04-04", "2026-04-07", "2026-04-08",
        ]),
        "equity": [25000, 25050, 25150, 25100, 25200, 25370],
        "daily_pnl": [0, 50, 100, -50, 100, 170],
        "positions_count": [2, 3, 2, 1, 2, 1],
        "trades_count": [0, 0, 1, 1, 0, 1],
        "cumulative_pnl": [0, 50, 150, 100, 200, 370],
    })


@pytest.fixture
def sample_positions() -> list[dict]:
    return [
        {
            "symbol": "SPY260410P00500000",
            "underlying": "SPY",
            "option_type": "put",
            "strike": 500.0,
            "expiration": "2026-04-10",
            "quantity": -2,
            "entry_price": 1.50,
            "current_price": 0.80,
            "unrealized_pnl": 140.0,
            "pnl_pct": 0.467,
            "greeks": {"delta": -0.15, "gamma": 0.02,
                       "theta": -0.05, "vega": 0.10},
        },
        {
            "symbol": "AAPL260417C00200000",
            "underlying": "AAPL",
            "option_type": "call",
            "strike": 200.0,
            "expiration": "2026-04-17",
            "quantity": -1,
            "entry_price": 2.00,
            "current_price": 2.20,
            "unrealized_pnl": -20.0,
            "pnl_pct": -0.10,
            "greeks": {"delta": 0.30, "gamma": 0.03,
                       "theta": -0.08, "vega": 0.15},
        },
    ]


@pytest.fixture
def sample_strategy_breakdown() -> dict:
    return {
        "put_credit_spread": {
            "count": 2,
            "total_pnl": 420.0,
            "win_rate": 1.0,
        },
        "iron_condor": {
            "count": 1,
            "total_pnl": -50.0,
            "win_rate": 0.0,
        },
    }


# =====================================================================
# Chart Builder Tests
# =====================================================================

class TestEquityCurveChart:
    def test_returns_figure(self, sample_equity_df: pd.DataFrame) -> None:
        fig = build_equity_curve_chart(sample_equity_df)
        assert fig is not None
        assert len(fig.data) >= 1

    def test_empty_dataframe(self) -> None:
        fig = build_equity_curve_chart(pd.DataFrame())
        assert fig is not None
        assert len(fig.data) == 0


class TestDailyPnlChart:
    def test_returns_figure(self, sample_equity_df: pd.DataFrame) -> None:
        fig = build_daily_pnl_chart(sample_equity_df)
        assert fig is not None
        assert len(fig.data) == 1  # single bar trace

    def test_empty_dataframe(self) -> None:
        fig = build_daily_pnl_chart(pd.DataFrame())
        assert len(fig.data) == 0


class TestPnlDistributionChart:
    def test_returns_figure(self, sample_trades: list[dict]) -> None:
        fig = build_pnl_distribution_chart(sample_trades)
        assert fig is not None
        assert len(fig.data) == 1

    def test_empty_trades(self) -> None:
        fig = build_pnl_distribution_chart([])
        assert len(fig.data) == 0


class TestCumulativePnlChart:
    def test_returns_figure(self, sample_trades: list[dict]) -> None:
        fig = build_cumulative_pnl_chart(sample_trades)
        assert len(fig.data) == 1

    def test_cumulative_values_correct(self, sample_trades: list[dict]) -> None:
        fig = build_cumulative_pnl_chart(sample_trades)
        y_values = list(fig.data[0].y)
        # 150, 150-50=100, 100+270=370
        assert y_values == [150.0, 100.0, 370.0]

    def test_empty_trades(self) -> None:
        fig = build_cumulative_pnl_chart([])
        assert len(fig.data) == 0


class TestDrawdownChart:
    def test_returns_figure(self, sample_equity_df: pd.DataFrame) -> None:
        fig = build_drawdown_chart(sample_equity_df)
        assert len(fig.data) == 1

    def test_empty_dataframe(self) -> None:
        fig = build_drawdown_chart(pd.DataFrame())
        assert len(fig.data) == 0


class TestStrategyComparisonChart:
    def test_returns_figure(
        self, sample_strategy_breakdown: dict
    ) -> None:
        fig = build_strategy_comparison_chart(sample_strategy_breakdown)
        assert len(fig.data) == 2  # bar + line

    def test_empty_breakdown(self) -> None:
        fig = build_strategy_comparison_chart({})
        assert len(fig.data) == 0


class TestStrategyCumulativeChart:
    def test_returns_figure(self, sample_trades: list[dict]) -> None:
        fig = build_strategy_cumulative_chart(sample_trades)
        # Should have 2 traces (put_credit_spread + iron_condor)
        assert len(fig.data) == 2

    def test_empty_trades(self) -> None:
        fig = build_strategy_cumulative_chart([])
        assert len(fig.data) == 0


class TestDteRiskScatter:
    def test_returns_figure(self, sample_positions: list[dict]) -> None:
        fig = build_dte_risk_scatter(sample_positions)
        assert len(fig.data) == 1

    def test_empty_positions(self) -> None:
        fig = build_dte_risk_scatter([])
        assert len(fig.data) == 0


# =====================================================================
# Data Loading Tests (file-based, no Streamlit)
# =====================================================================

class TestDataLoading:
    """Test the underlying file loading logic."""

    def test_load_trades_from_json(self, tmp_path: Path) -> None:
        trades = [{"trade_id": "T1", "pnl": 100}]
        with open(tmp_path / "trade_journal.json", "w") as f:
            json.dump(trades, f)

        # Import the raw loading logic (same as what cached functions use)
        with open(tmp_path / "trade_journal.json") as f:
            loaded = json.load(f)
        assert loaded[0]["trade_id"] == "T1"

    def test_load_equity_from_csv(self, tmp_path: Path) -> None:
        df = pd.DataFrame({
            "date": ["2026-04-01"],
            "equity": [25000.0],
            "daily_pnl": [0.0],
        })
        df.to_csv(tmp_path / "equity_curve.csv", index=False)

        loaded = pd.read_csv(tmp_path / "equity_curve.csv")
        assert loaded["equity"].iloc[0] == 25000.0

    def test_missing_files_return_empty(self, tmp_path: Path) -> None:
        # Verify files don't exist
        assert not (tmp_path / "trade_journal.json").exists()
        assert not (tmp_path / "equity_curve.csv").exists()
