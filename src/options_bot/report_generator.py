"""Report Generator: daily, weekly, and monthly performance summaries.

Reads from the same data files that PerformanceTracker writes
(trade_journal.json, equity_curve.csv, performance_metrics.json,
bot_state.json) and produces markdown reports saved to data/reports/.

No Streamlit dependency — works standalone and on GitHub Actions.
"""

from __future__ import annotations

import json
import logging
import tempfile
from datetime import date, datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd

logger = logging.getLogger(__name__)

_ET = ZoneInfo("America/New_York")

# Strategy enum values → display names
_STRATEGY_NAMES = {
    "short_put": "Short Put",
    "short_call": "Short Call",
    "short_strangle": "Short Strangle",
    "iron_condor": "Iron Condor",
    "put_credit_spread": "Put Credit Spread",
    "call_credit_spread": "Call Credit Spread",
    "no_trade": "No Trade",
}


def _fmt_dollar(value: float) -> str:
    """Format a dollar value with sign and commas."""
    sign = "+" if value >= 0 else ""
    return f"{sign}${value:,.2f}"


def _fmt_pct(value: float) -> str:
    """Format a percentage value with sign."""
    sign = "+" if value >= 0 else ""
    return f"{sign}{value:.1f}%"


def _strategy_display(raw: str) -> str:
    """Convert strategy enum value to display name."""
    return _STRATEGY_NAMES.get(raw, raw.replace("_", " ").title())


class ReportGenerator:
    """Generates markdown performance reports from persisted data files."""

    def __init__(self, data_dir: Path) -> None:
        self._data_dir = Path(data_dir)
        self._reports_dir = self._data_dir / "reports"

    # ------------------------------------------------------------------
    # Data Loading
    # ------------------------------------------------------------------

    def _load_trades(self) -> list[dict]:
        """Load trade journal from JSON."""
        path = self._data_dir / "trade_journal.json"
        if not path.exists():
            return []
        try:
            with open(path) as f:
                return json.load(f)
        except (json.JSONDecodeError, OSError):
            logger.warning("Could not load trade journal: %s", path)
            return []

    def _load_equity_curve(self) -> pd.DataFrame:
        """Load equity curve from CSV."""
        path = self._data_dir / "equity_curve.csv"
        if not path.exists():
            return pd.DataFrame(
                columns=["date", "equity", "daily_pnl",
                          "positions_count", "trades_count", "cumulative_pnl"]
            )
        try:
            df = pd.read_csv(path, parse_dates=["date"])
            return df
        except Exception:
            logger.warning("Could not load equity curve: %s", path)
            return pd.DataFrame()

    def _load_metrics(self) -> dict:
        """Load performance metrics from JSON."""
        path = self._data_dir / "performance_metrics.json"
        if not path.exists():
            return {}
        try:
            with open(path) as f:
                return json.load(f)
        except (json.JSONDecodeError, OSError):
            logger.warning("Could not load metrics: %s", path)
            return {}

    def _load_bot_state(self) -> dict:
        """Load bot state from JSON."""
        path = self._data_dir / "bot_state.json"
        if not path.exists():
            return {}
        try:
            with open(path) as f:
                return json.load(f)
        except (json.JSONDecodeError, OSError):
            logger.warning("Could not load bot state: %s", path)
            return {}

    # ------------------------------------------------------------------
    # Report Generation
    # ------------------------------------------------------------------

    def generate_daily_report(self, target_date: date | None = None) -> str:
        """Generate a daily performance report.

        Args:
            target_date: Date to report on (defaults to today ET).

        Returns:
            Markdown-formatted report string.
        """
        if target_date is None:
            target_date = datetime.now(_ET).date()

        target_str = target_date.isoformat()
        trades = self._load_trades()
        equity_df = self._load_equity_curve()
        bot_state = self._load_bot_state()

        # Filter trades for target date (by exit_time)
        day_trades = [
            t for t in trades
            if t.get("exit_time", "")[:10] == target_str
        ]

        # Get equity snapshot for target date
        day_equity = None
        if not equity_df.empty and "date" in equity_df.columns:
            mask = equity_df["date"].dt.date == target_date
            if mask.any():
                day_equity = equity_df[mask].iloc[-1]

        # Compute daily stats
        day_pnl = sum(t.get("pnl", 0) for t in day_trades)
        winners = [t for t in day_trades if t.get("pnl", 0) > 0]
        losers = [t for t in day_trades if t.get("pnl", 0) <= 0]

        # Strategy breakdown for the day
        strategy_stats: dict[str, dict] = {}
        for t in day_trades:
            strat = t.get("strategy", "unknown")
            if strat not in strategy_stats:
                strategy_stats[strat] = {"count": 0, "pnl": 0.0, "wins": 0}
            strategy_stats[strat]["count"] += 1
            strategy_stats[strat]["pnl"] += t.get("pnl", 0)
            if t.get("pnl", 0) > 0:
                strategy_stats[strat]["wins"] += 1

        # Build report
        lines = [
            f"# Daily Performance Report -- {target_date.strftime('%A, %B %d, %Y')}",
            "",
            "## Summary",
            "",
            "| Metric | Value |",
            "|--------|-------|",
            f"| Day's P&L | {_fmt_dollar(day_pnl)} |",
        ]

        if day_equity is not None:
            lines.append(
                f"| Portfolio Equity | ${day_equity['equity']:,.2f} |"
            )
            lines.append(
                f"| Cumulative P&L | {_fmt_dollar(day_equity['cumulative_pnl'])} |"
            )
            lines.append(
                f"| Open Positions | {int(day_equity['positions_count'])} |"
            )

        lines.extend([
            f"| Trades Closed | {len(day_trades)} |",
            f"| Winners | {len(winners)} |",
            f"| Losers | {len(losers)} |",
        ])

        # Kill switch status
        kill_switch = bot_state.get("kill_switch", False)
        kill_status = "ACTIVE" if kill_switch else "OFF"
        lines.append(f"| Kill Switch | {kill_status} |")
        lines.append("")

        # Trades table
        if day_trades:
            lines.extend([
                "## Trades",
                "",
                "| Trade ID | Underlying | Strategy | P&L | P&L % |",
                "|----------|-----------|----------|-----|-------|",
            ])
            for t in day_trades:
                lines.append(
                    f"| {t.get('trade_id', '-')} "
                    f"| {t.get('underlying', '-')} "
                    f"| {_strategy_display(t.get('strategy', ''))} "
                    f"| {_fmt_dollar(t.get('pnl', 0))} "
                    f"| {_fmt_pct(t.get('pnl_pct', 0) * 100)} |"
                )
            lines.append("")
        else:
            lines.extend(["## Trades", "", "No trades closed today.", ""])

        # Strategy breakdown
        if strategy_stats:
            lines.extend([
                "## Strategy Breakdown",
                "",
                "| Strategy | Trades | P&L | Win Rate |",
                "|----------|--------|-----|----------|",
            ])
            for strat, stats in sorted(strategy_stats.items()):
                win_rate = (
                    stats["wins"] / stats["count"] * 100
                    if stats["count"] else 0
                )
                lines.append(
                    f"| {_strategy_display(strat)} "
                    f"| {stats['count']} "
                    f"| {_fmt_dollar(stats['pnl'])} "
                    f"| {win_rate:.0f}% |"
                )
            lines.append("")

        # Bot status
        lines.extend([
            "## Bot Status",
            "",
            f"- **Mode:** {bot_state.get('mode', 'unknown')}",
            f"- **Total Runs:** {bot_state.get('total_runs', 0)}",
            f"- **Last Run:** {bot_state.get('last_run', 'N/A')}",
            f"- **Total Errors:** {bot_state.get('errors', 0)}",
            "",
        ])

        return "\n".join(lines)

    def generate_weekly_report(self, week_ending: date | None = None) -> str:
        """Generate a weekly performance report.

        Args:
            week_ending: Last day of the reporting week (defaults to
                         most recent Friday or today if Friday).

        Returns:
            Markdown-formatted report string.
        """
        if week_ending is None:
            today = datetime.now(_ET).date()
            # Find most recent Friday (or today if Friday)
            days_since_friday = (today.weekday() - 4) % 7
            week_ending = today - timedelta(days=days_since_friday)

        week_start = week_ending - timedelta(days=4)  # Monday

        trades = self._load_trades()
        equity_df = self._load_equity_curve()
        metrics = self._load_metrics()

        # Filter trades for the week
        week_trades = [
            t for t in trades
            if (t.get("exit_time", "")[:10] >= week_start.isoformat()
                and t.get("exit_time", "")[:10] <= week_ending.isoformat())
        ]

        # Week stats
        week_pnl = sum(t.get("pnl", 0) for t in week_trades)
        winners = [t for t in week_trades if t.get("pnl", 0) > 0]
        losers = [t for t in week_trades if t.get("pnl", 0) <= 0]
        win_rate = len(winners) / len(week_trades) * 100 if week_trades else 0

        # Best and worst trades
        best_trade = max(week_trades, key=lambda t: t.get("pnl", 0), default=None)
        worst_trade = min(week_trades, key=lambda t: t.get("pnl", 0), default=None)

        # Equity change over the week
        equity_start = None
        equity_end = None
        if not equity_df.empty and "date" in equity_df.columns:
            week_eq = equity_df[
                (equity_df["date"].dt.date >= week_start)
                & (equity_df["date"].dt.date <= week_ending)
            ]
            if not week_eq.empty:
                equity_start = week_eq.iloc[0]["equity"]
                equity_end = week_eq.iloc[-1]["equity"]

        # Strategy breakdown
        strategy_stats: dict[str, dict] = {}
        for t in week_trades:
            strat = t.get("strategy", "unknown")
            if strat not in strategy_stats:
                strategy_stats[strat] = {"count": 0, "pnl": 0.0, "wins": 0}
            strategy_stats[strat]["count"] += 1
            strategy_stats[strat]["pnl"] += t.get("pnl", 0)
            if t.get("pnl", 0) > 0:
                strategy_stats[strat]["wins"] += 1

        # Daily P&L breakdown
        daily_pnl: dict[str, float] = {}
        for t in week_trades:
            day = t.get("exit_time", "")[:10]
            daily_pnl[day] = daily_pnl.get(day, 0) + t.get("pnl", 0)

        # Build report
        lines = [
            f"# Weekly Performance Report",
            f"## {week_start.strftime('%B %d')} -- {week_ending.strftime('%B %d, %Y')}",
            "",
            "## Summary",
            "",
            "| Metric | Value |",
            "|--------|-------|",
            f"| Week's P&L | {_fmt_dollar(week_pnl)} |",
            f"| Trades Closed | {len(week_trades)} |",
            f"| Winners / Losers | {len(winners)} / {len(losers)} |",
            f"| Win Rate | {win_rate:.1f}% |",
        ]

        if equity_start is not None and equity_end is not None:
            eq_change = equity_end - equity_start
            lines.extend([
                f"| Equity Start | ${equity_start:,.2f} |",
                f"| Equity End | ${equity_end:,.2f} |",
                f"| Equity Change | {_fmt_dollar(eq_change)} |",
            ])

        lines.append("")

        # Best / worst trades
        if best_trade:
            lines.extend([
                "## Notable Trades",
                "",
                f"- **Best Trade:** {best_trade.get('underlying', '?')} "
                f"({_strategy_display(best_trade.get('strategy', ''))}) "
                f"-- {_fmt_dollar(best_trade.get('pnl', 0))}",
            ])
        if worst_trade and worst_trade.get("pnl", 0) < 0:
            lines.append(
                f"- **Worst Trade:** {worst_trade.get('underlying', '?')} "
                f"({_strategy_display(worst_trade.get('strategy', ''))}) "
                f"-- {_fmt_dollar(worst_trade.get('pnl', 0))}"
            )
        lines.append("")

        # Daily breakdown
        if daily_pnl:
            lines.extend([
                "## Daily P&L",
                "",
                "| Date | P&L |",
                "|------|-----|",
            ])
            for day in sorted(daily_pnl.keys()):
                lines.append(f"| {day} | {_fmt_dollar(daily_pnl[day])} |")
            lines.append("")

        # Strategy breakdown
        if strategy_stats:
            lines.extend([
                "## Strategy Breakdown",
                "",
                "| Strategy | Trades | P&L | Win Rate |",
                "|----------|--------|-----|----------|",
            ])
            for strat, stats in sorted(strategy_stats.items()):
                wr = stats["wins"] / stats["count"] * 100 if stats["count"] else 0
                lines.append(
                    f"| {_strategy_display(strat)} "
                    f"| {stats['count']} "
                    f"| {_fmt_dollar(stats['pnl'])} "
                    f"| {wr:.0f}% |"
                )
            lines.append("")

        # Overall metrics snapshot
        if metrics:
            lines.extend([
                "## Overall Performance Snapshot",
                "",
                "| Metric | Value |",
                "|--------|-------|",
                f"| Total P&L | {_fmt_dollar(metrics.get('total_pnl', 0))} |",
                f"| Total Return | {_fmt_pct(metrics.get('total_return_pct', 0))} |",
                f"| Sharpe Ratio | {metrics.get('sharpe_ratio', 0):.2f} |",
                f"| Max Drawdown | {_fmt_pct(metrics.get('max_drawdown_pct', 0))} |",
                "",
            ])

        return "\n".join(lines)

    def generate_monthly_report(self, year: int, month: int) -> str:
        """Generate a monthly performance report.

        Args:
            year: Report year.
            month: Report month (1-12).

        Returns:
            Markdown-formatted report string.
        """
        month_start = date(year, month, 1)
        if month == 12:
            month_end = date(year + 1, 1, 1) - timedelta(days=1)
        else:
            month_end = date(year, month + 1, 1) - timedelta(days=1)

        trades = self._load_trades()
        equity_df = self._load_equity_curve()
        metrics = self._load_metrics()

        # Filter trades for the month
        month_trades = [
            t for t in trades
            if (t.get("exit_time", "")[:10] >= month_start.isoformat()
                and t.get("exit_time", "")[:10] <= month_end.isoformat())
        ]

        # Month stats
        month_pnl = sum(t.get("pnl", 0) for t in month_trades)
        winners = [t for t in month_trades if t.get("pnl", 0) > 0]
        losers = [t for t in month_trades if t.get("pnl", 0) <= 0]
        win_rate = len(winners) / len(month_trades) * 100 if month_trades else 0
        avg_pnl = month_pnl / len(month_trades) if month_trades else 0

        # Best / worst
        best_trade = max(month_trades, key=lambda t: t.get("pnl", 0), default=None)
        worst_trade = min(month_trades, key=lambda t: t.get("pnl", 0), default=None)

        # Equity delta
        equity_start = None
        equity_end = None
        if not equity_df.empty and "date" in equity_df.columns:
            month_eq = equity_df[
                (equity_df["date"].dt.date >= month_start)
                & (equity_df["date"].dt.date <= month_end)
            ]
            if not month_eq.empty:
                equity_start = month_eq.iloc[0]["equity"]
                equity_end = month_eq.iloc[-1]["equity"]

        # Strategy breakdown
        strategy_stats: dict[str, dict] = {}
        for t in month_trades:
            strat = t.get("strategy", "unknown")
            if strat not in strategy_stats:
                strategy_stats[strat] = {
                    "count": 0, "pnl": 0.0, "wins": 0,
                    "total_pnl_pct": 0.0,
                }
            strategy_stats[strat]["count"] += 1
            strategy_stats[strat]["pnl"] += t.get("pnl", 0)
            strategy_stats[strat]["total_pnl_pct"] += t.get("pnl_pct", 0)
            if t.get("pnl", 0) > 0:
                strategy_stats[strat]["wins"] += 1

        # Previous month comparison
        prev_month = month - 1
        prev_year = year
        if prev_month < 1:
            prev_month = 12
            prev_year -= 1
        prev_start = date(prev_year, prev_month, 1)
        if prev_month == 12:
            prev_end = date(prev_year + 1, 1, 1) - timedelta(days=1)
        else:
            prev_end = date(prev_year, prev_month + 1, 1) - timedelta(days=1)

        prev_trades = [
            t for t in trades
            if (t.get("exit_time", "")[:10] >= prev_start.isoformat()
                and t.get("exit_time", "")[:10] <= prev_end.isoformat())
        ]
        prev_pnl = sum(t.get("pnl", 0) for t in prev_trades)

        # Build report
        month_name = month_start.strftime("%B %Y")
        lines = [
            f"# Monthly Performance Report -- {month_name}",
            "",
            "## Summary",
            "",
            "| Metric | Value |",
            "|--------|-------|",
            f"| Month's P&L | {_fmt_dollar(month_pnl)} |",
            f"| Total Trades | {len(month_trades)} |",
            f"| Winners / Losers | {len(winners)} / {len(losers)} |",
            f"| Win Rate | {win_rate:.1f}% |",
            f"| Avg P&L per Trade | {_fmt_dollar(avg_pnl)} |",
        ]

        if equity_start is not None and equity_end is not None:
            eq_change = equity_end - equity_start
            eq_return = (eq_change / equity_start * 100) if equity_start else 0
            lines.extend([
                f"| Equity Start | ${equity_start:,.2f} |",
                f"| Equity End | ${equity_end:,.2f} |",
                f"| Monthly Return | {_fmt_pct(eq_return)} |",
            ])

        lines.append("")

        # Comparison to previous month
        if prev_trades:
            prev_win_rate = (
                len([t for t in prev_trades if t.get("pnl", 0) > 0])
                / len(prev_trades) * 100
            )
            pnl_delta = month_pnl - prev_pnl
            lines.extend([
                "## vs Previous Month",
                "",
                "| Metric | This Month | Last Month | Delta |",
                "|--------|-----------|------------|-------|",
                f"| P&L | {_fmt_dollar(month_pnl)} "
                f"| {_fmt_dollar(prev_pnl)} "
                f"| {_fmt_dollar(pnl_delta)} |",
                f"| Trades | {len(month_trades)} "
                f"| {len(prev_trades)} "
                f"| {len(month_trades) - len(prev_trades):+d} |",
                f"| Win Rate | {win_rate:.1f}% "
                f"| {prev_win_rate:.1f}% "
                f"| {win_rate - prev_win_rate:+.1f}% |",
                "",
            ])

        # Best / worst
        lines.append("## Notable Trades")
        lines.append("")
        if best_trade:
            lines.append(
                f"- **Best:** {best_trade.get('underlying', '?')} "
                f"({_strategy_display(best_trade.get('strategy', ''))}) "
                f"-- {_fmt_dollar(best_trade.get('pnl', 0))}"
            )
        if worst_trade and worst_trade.get("pnl", 0) < 0:
            lines.append(
                f"- **Worst:** {worst_trade.get('underlying', '?')} "
                f"({_strategy_display(worst_trade.get('strategy', ''))}) "
                f"-- {_fmt_dollar(worst_trade.get('pnl', 0))}"
            )
        if not best_trade and not worst_trade:
            lines.append("No trades this month.")
        lines.append("")

        # Strategy breakdown
        if strategy_stats:
            lines.extend([
                "## Strategy Breakdown",
                "",
                "| Strategy | Trades | P&L | Win Rate | Avg P&L |",
                "|----------|--------|-----|----------|---------|",
            ])
            for strat, stats in sorted(
                strategy_stats.items(), key=lambda x: x[1]["pnl"], reverse=True
            ):
                wr = stats["wins"] / stats["count"] * 100 if stats["count"] else 0
                avg = stats["pnl"] / stats["count"] if stats["count"] else 0
                lines.append(
                    f"| {_strategy_display(strat)} "
                    f"| {stats['count']} "
                    f"| {_fmt_dollar(stats['pnl'])} "
                    f"| {wr:.0f}% "
                    f"| {_fmt_dollar(avg)} |"
                )
            lines.append("")

        # Overall metrics
        if metrics:
            lines.extend([
                "## Overall Performance (All-Time)",
                "",
                "| Metric | Value |",
                "|--------|-------|",
                f"| Total P&L | {_fmt_dollar(metrics.get('total_pnl', 0))} |",
                f"| Total Return | {_fmt_pct(metrics.get('total_return_pct', 0))} |",
                f"| Sharpe Ratio | {metrics.get('sharpe_ratio', 0):.2f} |",
                f"| Sortino Ratio | {metrics.get('sortino_ratio', 0):.2f} |",
                f"| Max Drawdown | {_fmt_pct(metrics.get('max_drawdown_pct', 0))} |",
                f"| Profit Factor | {metrics.get('profit_factor', 0):.2f} |",
                "",
            ])

        return "\n".join(lines)

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def save_report(
        self,
        content: str,
        report_type: str,
        report_date: date,
    ) -> Path:
        """Save a report to disk with atomic write.

        Args:
            content: Markdown report content.
            report_type: "daily", "weekly", or "monthly".
            report_date: Date for the filename.

        Returns:
            Path to the saved report file.
        """
        self._reports_dir.mkdir(parents=True, exist_ok=True)
        target = self._reports_dir / f"{report_type}_{report_date.isoformat()}.md"

        # Atomic write: write to temp file then rename
        try:
            fd, tmp_path = tempfile.mkstemp(
                dir=self._reports_dir, suffix=".tmp"
            )
            with open(fd, "w") as f:
                f.write(content)
            Path(tmp_path).replace(target)
        except OSError:
            # Fallback to direct write
            with open(target, "w") as f:
                f.write(content)

        logger.info("Report saved: %s", target)
        return target

    def generate_and_save_daily(
        self, target_date: date | None = None,
    ) -> Path:
        """Generate and save a daily report."""
        if target_date is None:
            target_date = datetime.now(_ET).date()
        content = self.generate_daily_report(target_date)
        return self.save_report(content, "daily", target_date)

    def generate_and_save_weekly(
        self, week_ending: date | None = None,
    ) -> Path:
        """Generate and save a weekly report."""
        if week_ending is None:
            today = datetime.now(_ET).date()
            days_since_friday = (today.weekday() - 4) % 7
            week_ending = today - timedelta(days=days_since_friday)
        content = self.generate_weekly_report(week_ending)
        return self.save_report(content, "weekly", week_ending)

    def generate_and_save_monthly(
        self, year: int, month: int,
    ) -> Path:
        """Generate and save a monthly report."""
        report_date = date(year, month, 1)
        content = self.generate_monthly_report(year, month)
        return self.save_report(content, "monthly", report_date)

    # ------------------------------------------------------------------
    # Listing
    # ------------------------------------------------------------------

    def list_reports(self, report_type: str | None = None) -> list[Path]:
        """List saved report files.

        Args:
            report_type: Filter by type ("daily", "weekly", "monthly")
                         or None for all.

        Returns:
            List of report file paths, sorted newest first.
        """
        if not self._reports_dir.exists():
            return []

        pattern = f"{report_type}_*.md" if report_type else "*.md"
        reports = sorted(self._reports_dir.glob(pattern), reverse=True)
        return reports

    def read_report(self, report_path: Path) -> str:
        """Read a saved report file."""
        return report_path.read_text()
