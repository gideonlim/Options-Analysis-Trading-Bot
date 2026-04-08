"""Tests for report_generator.py."""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import pandas as pd
import pytest

from options_bot.report_generator import ReportGenerator


# =====================================================================
# Fixtures
# =====================================================================

@pytest.fixture
def data_dir(tmp_path: Path) -> Path:
    """Create a temporary data directory with synthetic data."""
    # Trade journal
    trades = [
        {
            "trade_id": "T0001",
            "symbol": "SPY260410P00500000",
            "underlying": "SPY",
            "strategy": "put_credit_spread",
            "side": "sell",
            "quantity": 2,
            "entry_price": 1.50,
            "exit_price": 0.75,
            "entry_time": "2026-04-01T10:00:00+00:00",
            "exit_time": "2026-04-03T14:30:00+00:00",
            "pnl": 150.0,
            "pnl_pct": 0.50,
            "commission": 2.60,
            "notes": "",
        },
        {
            "trade_id": "T0002",
            "symbol": "AAPL260410C00200000",
            "underlying": "AAPL",
            "strategy": "iron_condor",
            "side": "sell",
            "quantity": 1,
            "entry_price": 2.00,
            "exit_price": 2.50,
            "entry_time": "2026-04-02T10:00:00+00:00",
            "exit_time": "2026-04-04T15:00:00+00:00",
            "pnl": -50.0,
            "pnl_pct": -0.25,
            "commission": 5.20,
            "notes": "",
        },
        {
            "trade_id": "T0003",
            "symbol": "MSFT260417P00400000",
            "underlying": "MSFT",
            "strategy": "put_credit_spread",
            "side": "sell",
            "quantity": 3,
            "entry_price": 1.20,
            "exit_price": 0.30,
            "entry_time": "2026-04-07T09:35:00+00:00",
            "exit_time": "2026-04-08T14:00:00+00:00",
            "pnl": 270.0,
            "pnl_pct": 0.75,
            "commission": 3.90,
            "notes": "",
        },
    ]
    with open(tmp_path / "trade_journal.json", "w") as f:
        json.dump(trades, f)

    # Equity curve
    eq_data = {
        "date": ["2026-04-01", "2026-04-02", "2026-04-03",
                 "2026-04-04", "2026-04-07", "2026-04-08"],
        "equity": [25000, 25050, 25150, 25100, 25200, 25370],
        "daily_pnl": [0, 50, 100, -50, 100, 170],
        "positions_count": [2, 3, 2, 1, 2, 1],
        "trades_count": [0, 0, 1, 1, 0, 1],
        "cumulative_pnl": [0, 50, 150, 100, 200, 370],
    }
    pd.DataFrame(eq_data).to_csv(tmp_path / "equity_curve.csv", index=False)

    # Performance metrics
    metrics = {
        "total_pnl": 370.0,
        "total_return_pct": 1.48,
        "annualized_return_pct": 18.5,
        "total_trades": 3,
        "winning_trades": 2,
        "losing_trades": 1,
        "win_rate": 0.667,
        "avg_win": 210.0,
        "avg_loss": -50.0,
        "profit_factor": 8.4,
        "expectancy": 123.33,
        "max_drawdown_pct": -0.40,
        "max_drawdown_dollar": -50.0,
        "current_drawdown_pct": 0.0,
        "sharpe_ratio": 2.15,
        "sortino_ratio": 3.10,
        "avg_holding_days": 2.0,
        "trading_days": 6,
        "start_date": "2026-04-01",
        "end_date": "2026-04-08",
        "strategy_breakdown": {
            "put_credit_spread": {
                "count": 2,
                "total_pnl": 420.0,
                "win_rate": 1.0,
                "avg_pnl": 210.0,
            },
            "iron_condor": {
                "count": 1,
                "total_pnl": -50.0,
                "win_rate": 0.0,
                "avg_pnl": -50.0,
            },
        },
    }
    with open(tmp_path / "performance_metrics.json", "w") as f:
        json.dump(metrics, f)

    # Bot state
    bot_state = {
        "last_run": "2026-04-08T14:30:00+00:00",
        "total_runs": 6,
        "signals_generated": 120,
        "trades_submitted": 3,
        "trades_closed": 3,
        "errors": 0,
        "mode": "paper",
    }
    with open(tmp_path / "bot_state.json", "w") as f:
        json.dump(bot_state, f)

    return tmp_path


@pytest.fixture
def empty_data_dir(tmp_path: Path) -> Path:
    """Create an empty data directory."""
    return tmp_path


# =====================================================================
# Tests
# =====================================================================

class TestReportGeneratorLoading:
    """Test data loading with various states."""

    def test_load_trades(self, data_dir: Path) -> None:
        rg = ReportGenerator(data_dir)
        trades = rg._load_trades()
        assert len(trades) == 3
        assert trades[0]["trade_id"] == "T0001"

    def test_load_trades_empty(self, empty_data_dir: Path) -> None:
        rg = ReportGenerator(empty_data_dir)
        trades = rg._load_trades()
        assert trades == []

    def test_load_equity_curve(self, data_dir: Path) -> None:
        rg = ReportGenerator(data_dir)
        df = rg._load_equity_curve()
        assert len(df) == 6
        assert "equity" in df.columns

    def test_load_equity_curve_empty(self, empty_data_dir: Path) -> None:
        rg = ReportGenerator(empty_data_dir)
        df = rg._load_equity_curve()
        assert df.empty or len(df) == 0

    def test_load_metrics(self, data_dir: Path) -> None:
        rg = ReportGenerator(data_dir)
        m = rg._load_metrics()
        assert m["total_pnl"] == 370.0
        assert m["sharpe_ratio"] == 2.15

    def test_load_bot_state(self, data_dir: Path) -> None:
        rg = ReportGenerator(data_dir)
        bs = rg._load_bot_state()
        assert bs["mode"] == "paper"
        assert bs["total_runs"] == 6


class TestDailyReport:
    """Test daily report generation."""

    def test_generates_markdown(self, data_dir: Path) -> None:
        rg = ReportGenerator(data_dir)
        report = rg.generate_daily_report(date(2026, 4, 8))
        assert "# Daily Performance Report" in report
        assert "April 08, 2026" in report

    def test_includes_trades(self, data_dir: Path) -> None:
        rg = ReportGenerator(data_dir)
        report = rg.generate_daily_report(date(2026, 4, 8))
        assert "MSFT" in report
        assert "+$270.00" in report

    def test_no_trades_day(self, data_dir: Path) -> None:
        rg = ReportGenerator(data_dir)
        report = rg.generate_daily_report(date(2026, 4, 1))
        assert "No trades closed today" in report

    def test_empty_data(self, empty_data_dir: Path) -> None:
        rg = ReportGenerator(empty_data_dir)
        report = rg.generate_daily_report(date(2026, 4, 8))
        assert "Daily Performance Report" in report
        assert "No trades closed today" in report


class TestWeeklyReport:
    """Test weekly report generation."""

    def test_generates_markdown(self, data_dir: Path) -> None:
        rg = ReportGenerator(data_dir)
        # Week of April 6-10
        report = rg.generate_weekly_report(date(2026, 4, 10))
        assert "# Weekly Performance Report" in report

    def test_includes_best_worst(self, data_dir: Path) -> None:
        rg = ReportGenerator(data_dir)
        report = rg.generate_weekly_report(date(2026, 4, 10))
        assert "Best Trade" in report or "Notable Trades" in report

    def test_empty_data(self, empty_data_dir: Path) -> None:
        rg = ReportGenerator(empty_data_dir)
        report = rg.generate_weekly_report(date(2026, 4, 10))
        assert "Weekly Performance Report" in report


class TestMonthlyReport:
    """Test monthly report generation."""

    def test_generates_markdown(self, data_dir: Path) -> None:
        rg = ReportGenerator(data_dir)
        report = rg.generate_monthly_report(2026, 4)
        assert "# Monthly Performance Report" in report
        assert "April 2026" in report

    def test_includes_strategy_breakdown(self, data_dir: Path) -> None:
        rg = ReportGenerator(data_dir)
        report = rg.generate_monthly_report(2026, 4)
        assert "Strategy Breakdown" in report
        assert "Put Credit Spread" in report

    def test_includes_all_time_metrics(self, data_dir: Path) -> None:
        rg = ReportGenerator(data_dir)
        report = rg.generate_monthly_report(2026, 4)
        assert "Sharpe Ratio" in report

    def test_empty_data(self, empty_data_dir: Path) -> None:
        rg = ReportGenerator(empty_data_dir)
        report = rg.generate_monthly_report(2026, 4)
        assert "Monthly Performance Report" in report


class TestReportPersistence:
    """Test saving and listing reports."""

    def test_save_report(self, data_dir: Path) -> None:
        rg = ReportGenerator(data_dir)
        content = rg.generate_daily_report(date(2026, 4, 8))
        path = rg.save_report(content, "daily", date(2026, 4, 8))
        assert path.exists()
        assert path.name == "daily_2026-04-08.md"
        assert path.read_text() == content

    def test_generate_and_save_daily(self, data_dir: Path) -> None:
        rg = ReportGenerator(data_dir)
        path = rg.generate_and_save_daily(date(2026, 4, 8))
        assert path.exists()
        assert "daily_2026-04-08.md" in path.name

    def test_generate_and_save_weekly(self, data_dir: Path) -> None:
        rg = ReportGenerator(data_dir)
        path = rg.generate_and_save_weekly(date(2026, 4, 10))
        assert path.exists()
        assert "weekly_" in path.name

    def test_generate_and_save_monthly(self, data_dir: Path) -> None:
        rg = ReportGenerator(data_dir)
        path = rg.generate_and_save_monthly(2026, 4)
        assert path.exists()
        assert "monthly_2026-04-01.md" in path.name

    def test_list_reports(self, data_dir: Path) -> None:
        rg = ReportGenerator(data_dir)
        rg.generate_and_save_daily(date(2026, 4, 7))
        rg.generate_and_save_daily(date(2026, 4, 8))
        rg.generate_and_save_weekly(date(2026, 4, 10))

        all_reports = rg.list_reports()
        assert len(all_reports) == 3

        daily_only = rg.list_reports("daily")
        assert len(daily_only) == 2

    def test_list_reports_empty(self, empty_data_dir: Path) -> None:
        rg = ReportGenerator(empty_data_dir)
        assert rg.list_reports() == []

    def test_read_report(self, data_dir: Path) -> None:
        rg = ReportGenerator(data_dir)
        path = rg.generate_and_save_daily(date(2026, 4, 8))
        content = rg.read_report(path)
        assert "Daily Performance Report" in content
