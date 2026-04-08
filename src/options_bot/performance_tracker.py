"""Performance Tracker: trade logging, P&L tracking, and analytics.

Tracks every trade, computes running performance metrics, and persists
state to disk for continuity across sessions. Key metrics:
- Win rate, average win/loss
- Sharpe ratio, Sortino ratio
- Max drawdown, current drawdown
- Total return, annualized return
- Daily P&L journal with equity curve
- Per-strategy breakdown

Phase 5 of the Options Bot implementation.
"""

from __future__ import annotations

import csv
import json
import logging
from dataclasses import asdict, dataclass, field
from datetime import date, datetime, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np

logger = logging.getLogger(__name__)

# Trading dates use Eastern Time (market timezone)
_ET = ZoneInfo("America/New_York")


# =====================================================================
# Data Structures
# =====================================================================

@dataclass
class TradeRecord:
    """Immutable record of a completed trade."""
    trade_id: str = ""
    symbol: str = ""  # OCC symbol
    underlying: str = ""
    strategy: str = ""  # Strategy enum value
    side: str = ""  # sell / buy
    quantity: int = 0
    entry_price: float = 0.0
    exit_price: float = 0.0
    entry_time: str = ""
    exit_time: str = ""
    pnl: float = 0.0  # Dollar P&L
    pnl_pct: float = 0.0  # P&L as % of premium
    commission: float = 0.0
    notes: str = ""

    @property
    def is_winner(self) -> bool:
        return self.pnl > 0

    @property
    def holding_days(self) -> int:
        try:
            entry = datetime.fromisoformat(self.entry_time)
            exit_ = datetime.fromisoformat(self.exit_time)
            return (exit_ - entry).days
        except (ValueError, TypeError):
            return 0


@dataclass
class DailySnapshot:
    """Daily portfolio snapshot for equity curve."""
    date: str = ""
    equity: float = 0.0
    daily_pnl: float = 0.0
    positions_count: int = 0
    trades_count: int = 0  # Trades closed today
    cumulative_pnl: float = 0.0


@dataclass
class PerformanceMetrics:
    """Comprehensive performance analytics."""
    # Returns
    total_pnl: float = 0.0
    total_return_pct: float = 0.0
    annualized_return_pct: float = 0.0

    # Win/loss
    total_trades: int = 0
    winning_trades: int = 0
    losing_trades: int = 0
    win_rate: float = 0.0
    avg_win: float = 0.0
    avg_loss: float = 0.0
    profit_factor: float = 0.0  # Gross profit / gross loss
    expectancy: float = 0.0  # Avg $ per trade

    # Risk
    max_drawdown_pct: float = 0.0
    max_drawdown_dollar: float = 0.0
    current_drawdown_pct: float = 0.0
    sharpe_ratio: float = 0.0
    sortino_ratio: float = 0.0

    # Time
    avg_holding_days: float = 0.0
    trading_days: int = 0
    start_date: str = ""
    end_date: str = ""

    # Per-strategy
    strategy_breakdown: dict = field(default_factory=dict)


# =====================================================================
# Performance Tracker
# =====================================================================

class PerformanceTracker:
    """Track and analyze trading performance.

    Maintains:
    - Trade journal (all completed trades)
    - Daily equity snapshots
    - Running performance metrics

    Persists to JSON + CSV files for analysis.

    Usage:
        tracker = PerformanceTracker(data_dir, initial_equity=100000)
        tracker.record_trade(trade_record)
        tracker.record_daily_snapshot(equity, positions, ...)
        metrics = tracker.compute_metrics()
        tracker.save()
    """

    def __init__(
        self,
        data_dir: Path,
        initial_equity: float = 100000.0,
    ) -> None:
        self._data_dir = data_dir
        self._initial_equity = initial_equity
        self._trades: list[TradeRecord] = []
        self._daily_snapshots: list[DailySnapshot] = []
        self._trade_counter = 0

        # File paths
        self._trades_file = data_dir / "trade_journal.json"
        self._snapshots_file = data_dir / "equity_curve.csv"
        self._metrics_file = data_dir / "performance_metrics.json"
        self._state_file = data_dir / "tracker_state.json"

        # Load existing state
        self._load_state()

    # ------------------------------------------------------------------
    # Recording
    # ------------------------------------------------------------------

    def record_trade(self, trade: TradeRecord) -> None:
        """Record a completed trade."""
        if not trade.trade_id:
            self._trade_counter += 1
            trade.trade_id = f"T{self._trade_counter:04d}"

        self._trades.append(trade)
        logger.info(
            "Trade recorded: %s %s %d×%s P&L=$%.2f (%.1f%%)",
            trade.trade_id,
            trade.side,
            trade.quantity,
            trade.symbol,
            trade.pnl,
            trade.pnl_pct * 100,
        )

    def record_daily_snapshot(
        self,
        equity: float,
        positions_count: int = 0,
        trades_closed_today: int = 0,
    ) -> None:
        """Record daily equity snapshot."""
        today = datetime.now(_ET).date().isoformat()

        # Compute daily P&L
        prev_equity = (
            self._daily_snapshots[-1].equity
            if self._daily_snapshots
            else self._initial_equity
        )
        daily_pnl = equity - prev_equity
        cumulative_pnl = equity - self._initial_equity

        # Update or append for today
        if self._daily_snapshots and self._daily_snapshots[-1].date == today:
            snap = self._daily_snapshots[-1]
            snap.equity = equity
            snap.daily_pnl = daily_pnl
            snap.positions_count = positions_count
            snap.trades_count += trades_closed_today
            snap.cumulative_pnl = cumulative_pnl
        else:
            self._daily_snapshots.append(DailySnapshot(
                date=today,
                equity=equity,
                daily_pnl=daily_pnl,
                positions_count=positions_count,
                trades_count=trades_closed_today,
                cumulative_pnl=cumulative_pnl,
            ))

    # ------------------------------------------------------------------
    # Analytics
    # ------------------------------------------------------------------

    def compute_metrics(self) -> PerformanceMetrics:
        """Compute comprehensive performance metrics."""
        metrics = PerformanceMetrics()

        if not self._trades:
            return metrics

        # Basic stats
        pnls = [t.pnl for t in self._trades]
        winners = [t for t in self._trades if t.is_winner]
        losers = [t for t in self._trades if not t.is_winner]

        metrics.total_trades = len(self._trades)
        metrics.winning_trades = len(winners)
        metrics.losing_trades = len(losers)
        metrics.total_pnl = sum(pnls)
        metrics.win_rate = len(winners) / len(self._trades) if self._trades else 0

        # Avg win/loss
        metrics.avg_win = np.mean([t.pnl for t in winners]) if winners else 0
        metrics.avg_loss = np.mean([abs(t.pnl) for t in losers]) if losers else 0

        # Profit factor
        gross_profit = sum(t.pnl for t in winners) if winners else 0
        gross_loss = sum(abs(t.pnl) for t in losers) if losers else 0
        metrics.profit_factor = gross_profit / gross_loss if gross_loss > 0 else float("inf")

        # Expectancy
        metrics.expectancy = np.mean(pnls) if pnls else 0

        # Return
        metrics.total_return_pct = (
            metrics.total_pnl / self._initial_equity * 100
            if self._initial_equity > 0 else 0
        )

        # Holding time
        hold_days = [t.holding_days for t in self._trades if t.holding_days > 0]
        metrics.avg_holding_days = np.mean(hold_days) if hold_days else 0

        # Drawdown from equity curve
        if self._daily_snapshots:
            equities = [s.equity for s in self._daily_snapshots]
            dd = self._compute_drawdown(equities)
            metrics.max_drawdown_pct = dd["max_dd_pct"]
            metrics.max_drawdown_dollar = dd["max_dd_dollar"]
            metrics.current_drawdown_pct = dd["current_dd_pct"]

            # Sharpe / Sortino from daily returns
            daily_returns = [s.daily_pnl / max(s.equity - s.daily_pnl, 1) for s in self._daily_snapshots]
            if len(daily_returns) >= 5:
                metrics.sharpe_ratio = self._sharpe(daily_returns)
                metrics.sortino_ratio = self._sortino(daily_returns)

            metrics.trading_days = len(self._daily_snapshots)
            metrics.start_date = self._daily_snapshots[0].date
            metrics.end_date = self._daily_snapshots[-1].date

            # Annualized return
            if metrics.trading_days > 0:
                years = metrics.trading_days / 252
                if years > 0 and self._initial_equity > 0:
                    final_eq = equities[-1]
                    metrics.annualized_return_pct = (
                        ((final_eq / self._initial_equity) ** (1 / years) - 1) * 100
                    )

        # Per-strategy breakdown
        strategy_groups: dict[str, list[TradeRecord]] = {}
        for t in self._trades:
            strategy_groups.setdefault(t.strategy, []).append(t)

        for strat, trades in strategy_groups.items():
            s_pnls = [t.pnl for t in trades]
            s_winners = [t for t in trades if t.is_winner]
            metrics.strategy_breakdown[strat] = {
                "count": len(trades),
                "total_pnl": sum(s_pnls),
                "win_rate": len(s_winners) / len(trades) if trades else 0,
                "avg_pnl": float(np.mean(s_pnls)),
            }

        return metrics

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def save(self) -> None:
        """Persist all data to disk."""
        self._data_dir.mkdir(parents=True, exist_ok=True)

        # Trade journal → JSON
        trades_data = [asdict(t) for t in self._trades]
        with open(self._trades_file, "w") as f:
            json.dump(trades_data, f, indent=2, default=str)

        # Equity curve → CSV
        if self._daily_snapshots:
            with open(self._snapshots_file, "w", newline="") as f:
                writer = csv.DictWriter(
                    f,
                    fieldnames=[
                        "date", "equity", "daily_pnl",
                        "positions_count", "trades_count", "cumulative_pnl",
                    ],
                )
                writer.writeheader()
                for snap in self._daily_snapshots:
                    writer.writerow(asdict(snap))

        # Performance metrics → JSON
        metrics = self.compute_metrics()
        with open(self._metrics_file, "w") as f:
            json.dump(asdict(metrics), f, indent=2, default=str)

        # State → JSON
        state = {
            "initial_equity": self._initial_equity,
            "trade_counter": self._trade_counter,
        }
        with open(self._state_file, "w") as f:
            json.dump(state, f, indent=2)

        logger.info(
            "Performance data saved: %d trades, %d daily snapshots → %s",
            len(self._trades),
            len(self._daily_snapshots),
            self._data_dir,
        )

    def _load_state(self) -> None:
        """Load existing state from disk if available."""
        # Trade journal
        if self._trades_file.exists():
            try:
                with open(self._trades_file) as f:
                    trades_data = json.load(f)
                self._trades = [
                    TradeRecord(**t) for t in trades_data
                ]
                logger.info("Loaded %d historical trades", len(self._trades))
            except (json.JSONDecodeError, TypeError) as exc:
                logger.warning("Could not load trade journal: %s", exc)

        # Equity curve
        if self._snapshots_file.exists():
            try:
                with open(self._snapshots_file) as f:
                    reader = csv.DictReader(f)
                    self._daily_snapshots = [
                        DailySnapshot(
                            date=row["date"],
                            equity=float(row["equity"]),
                            daily_pnl=float(row["daily_pnl"]),
                            positions_count=int(row["positions_count"]),
                            trades_count=int(row["trades_count"]),
                            cumulative_pnl=float(row["cumulative_pnl"]),
                        )
                        for row in reader
                    ]
                logger.info(
                    "Loaded %d daily snapshots", len(self._daily_snapshots)
                )
            except (KeyError, ValueError) as exc:
                logger.warning("Could not load equity curve: %s", exc)

        # State
        if self._state_file.exists():
            try:
                with open(self._state_file) as f:
                    state = json.load(f)
                self._trade_counter = state.get("trade_counter", 0)
                stored_equity = state.get("initial_equity")
                if stored_equity:
                    self._initial_equity = stored_equity
            except (json.JSONDecodeError, KeyError):
                pass

    # ------------------------------------------------------------------
    # Static Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _compute_drawdown(equities: list[float]) -> dict:
        """Compute drawdown metrics from equity curve."""
        if not equities:
            return {"max_dd_pct": 0, "max_dd_dollar": 0, "current_dd_pct": 0}

        peak = equities[0]
        max_dd_pct = 0.0
        max_dd_dollar = 0.0

        for eq in equities:
            if eq > peak:
                peak = eq
            dd_dollar = peak - eq
            dd_pct = dd_dollar / peak if peak > 0 else 0
            if dd_pct > max_dd_pct:
                max_dd_pct = dd_pct
                max_dd_dollar = dd_dollar

        current_dd = (peak - equities[-1]) / peak if peak > 0 else 0

        return {
            "max_dd_pct": max_dd_pct,
            "max_dd_dollar": max_dd_dollar,
            "current_dd_pct": current_dd,
        }

    @staticmethod
    def _sharpe(daily_returns: list[float], rf_daily: float = 0.0) -> float:
        """Annualized Sharpe ratio from daily returns."""
        if len(daily_returns) < 2:
            return 0.0
        excess = [r - rf_daily for r in daily_returns]
        mean = np.mean(excess)
        std = np.std(excess)
        if std < 1e-10:
            return 0.0
        return float(mean / std * np.sqrt(252))

    @staticmethod
    def _sortino(daily_returns: list[float], rf_daily: float = 0.0) -> float:
        """Annualized Sortino ratio (penalizes only downside vol)."""
        if len(daily_returns) < 2:
            return 0.0
        excess = [r - rf_daily for r in daily_returns]
        mean = np.mean(excess)
        downside = [r for r in excess if r < 0]
        if not downside:
            return float("inf")
        downside_std = np.std(downside)
        if downside_std < 1e-10:
            return 0.0
        return float(mean / downside_std * np.sqrt(252))

    def format_report(self) -> str:
        """Generate a human-readable performance report."""
        m = self.compute_metrics()
        lines = [
            "=" * 60,
            "  PERFORMANCE REPORT",
            "=" * 60,
            f"  Period:             {m.start_date} → {m.end_date} ({m.trading_days} days)",
            f"  Initial Equity:     ${self._initial_equity:,.2f}",
            "",
            "  ─── Returns ───",
            f"  Total P&L:          ${m.total_pnl:,.2f}",
            f"  Total Return:       {m.total_return_pct:+.2f}%",
            f"  Annualized:         {m.annualized_return_pct:+.2f}%",
            "",
            "  ─── Risk ───",
            f"  Sharpe Ratio:       {m.sharpe_ratio:.2f}",
            f"  Sortino Ratio:      {m.sortino_ratio:.2f}",
            f"  Max Drawdown:       {m.max_drawdown_pct:.2f}% (${m.max_drawdown_dollar:,.2f})",
            f"  Current Drawdown:   {m.current_drawdown_pct:.2f}%",
            "",
            "  ─── Trades ───",
            f"  Total Trades:       {m.total_trades}",
            f"  Win Rate:           {m.win_rate:.1%}",
            f"  Avg Win:            ${m.avg_win:,.2f}",
            f"  Avg Loss:           ${m.avg_loss:,.2f}",
            f"  Profit Factor:      {m.profit_factor:.2f}",
            f"  Expectancy:         ${m.expectancy:,.2f}/trade",
            f"  Avg Hold Time:      {m.avg_holding_days:.1f} days",
        ]

        if m.strategy_breakdown:
            lines.append("")
            lines.append("  ─── By Strategy ───")
            for strat, data in m.strategy_breakdown.items():
                lines.append(
                    f"  {strat:20s}: {data['count']} trades, "
                    f"${data['total_pnl']:,.2f}, "
                    f"WR={data['win_rate']:.0%}"
                )

        lines.append("=" * 60)
        return "\n".join(lines)
