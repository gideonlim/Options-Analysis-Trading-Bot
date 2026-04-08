"""Trading Loop: end-to-end automated paper trading orchestrator.

Runs the complete trading pipeline on a schedule:
1. Pre-market checks (kill switches, account status)
2. Signal generation (vol analysis → intelligence → composite score)
3. Contract selection (find optimal strikes/expirations)
4. Order execution (submit via Alpaca or dry-run)
5. Position monitoring (check P&L, DTE, profit targets)
6. Position management (close winners/losers/expiring)
7. Performance tracking (log trades, update equity curve)
8. Post-market reporting

Designed to run once per trading day at market open (9:35 AM ET)
or on a configurable schedule.

Phase 5 of the Options Bot implementation.
"""

from __future__ import annotations

import json
import logging
import signal
import sys
import time
from dataclasses import asdict, dataclass
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np

from options_bot.alt_data import AlternativeDataEngine
from options_bot.config import AppConfig
from options_bot.contract_selector import ContractSelector, ContractSelection
from options_bot.data_engine import DataEngine
from options_bot.execution_engine import ExecutionEngine
from options_bot.feature_pipeline import FeaturePipeline
from options_bot.iv_engine import IVEngine
from options_bot.logging_config import setup_logging
from options_bot.ml_pipeline import VolEnsemble
from options_bot.models import Regime
from options_bot.performance_tracker import (
    DailySnapshot,
    PerformanceTracker,
    TradeRecord,
)
from options_bot.risk_manager import (
    OrderSide,
    OrderStatus,
    Position,
    RiskManager,
    SpreadPosition,
)
from options_bot.report_generator import ReportGenerator
from options_bot.signal_engine import SignalEngine, Strategy, TradeSignal

logger = logging.getLogger(__name__)


# =====================================================================
# Bot State (persisted between runs)
# =====================================================================

@dataclass
class BotState:
    """Persisted bot state between runs."""
    last_run: str = ""
    total_runs: int = 0
    signals_generated: int = 0
    trades_submitted: int = 0
    trades_closed: int = 0
    errors: int = 0
    mode: str = "paper"  # paper / live

    def to_json(self) -> str:
        return json.dumps(asdict(self), indent=2)

    @classmethod
    def from_json(cls, data: str) -> BotState:
        try:
            return cls(**json.loads(data))
        except (json.JSONDecodeError, TypeError):
            return cls()


# =====================================================================
# Trading Loop
# =====================================================================

class TradingLoop:
    """Automated paper trading loop.

    Orchestrates the full pipeline from signal generation through
    execution to performance tracking. Designed to be run either:
    - Once per day via scheduler/cron
    - In continuous mode with configurable interval

    Usage:
        loop = TradingLoop(dry_run=True)  # Paper trading with dry-run execution
        loop.run_once()  # Single cycle
        loop.run_continuous(interval_seconds=3600)  # Hourly
    """

    def __init__(
        self,
        config: AppConfig | None = None,
        dry_run: bool = True,
        mode: str = "paper",
    ) -> None:
        # Config
        self._config = config or AppConfig()
        self._dry_run = dry_run
        self._mode = mode

        # Core engines (initialized lazily on first run)
        self._data_engine: DataEngine | None = None
        self._pipeline: FeaturePipeline | None = None
        self._signal_engine: SignalEngine | None = None
        self._ensemble: VolEnsemble | None = None
        self._risk_manager: RiskManager | None = None
        self._execution: ExecutionEngine | None = None
        self._selector: ContractSelector | None = None
        self._tracker: PerformanceTracker | None = None

        # State
        self._state = BotState(mode=mode)
        self._state_file = self._config.data_dir / "bot_state.json"
        self._running = False
        self._initialized = False

        # Load persisted state
        self._load_state()

    # ------------------------------------------------------------------
    # Initialization
    # ------------------------------------------------------------------

    def _initialize(self) -> None:
        """Initialize all engines (called once on first run)."""
        if self._initialized:
            return

        logger.info("=" * 60)
        logger.info("INITIALIZING OPTIONS BOT (%s mode, %s execution)",
                     self._mode.upper(),
                     "DRY RUN" if self._dry_run else "LIVE")
        logger.info("=" * 60)

        self._config.validate()

        self._data_engine = DataEngine(self._config)
        self._iv_engine = IVEngine(self._config)
        self._alt_data = AlternativeDataEngine(self._config, self._data_engine)
        self._pipeline = FeaturePipeline(self._data_engine, self._config)
        self._signal_engine = SignalEngine(
            self._config, self._data_engine, self._alt_data
        )
        self._ensemble = VolEnsemble(self._config, self._data_engine)
        self._risk_manager = RiskManager(self._config)
        self._execution = ExecutionEngine(
            self._config, self._risk_manager, dry_run=self._dry_run
        )
        self._selector = ContractSelector()
        self._tracker = PerformanceTracker(
            self._config.data_dir,
            initial_equity=self._config.trading.account_size,
        )

        self._initialized = True
        logger.info("All engines initialized successfully")

    # ------------------------------------------------------------------
    # Main Loop
    # ------------------------------------------------------------------

    def run_once(self) -> dict:
        """Execute a single trading cycle.

        Returns:
            Summary dict with cycle results.
        """
        self._initialize()
        cycle_start = time.time()
        self._state.total_runs += 1
        # Timestamps are UTC; trading dates use ET (see performance_tracker)
        self._state.last_run = datetime.now(timezone.utc).isoformat()

        summary = {
            "timestamp": self._state.last_run,
            "run_number": self._state.total_runs,
            "mode": self._mode,
            "dry_run": self._dry_run,
            "signals": {},
            "selections": {},
            "orders_submitted": 0,
            "positions_closed": 0,
            "errors": [],
        }

        try:
            # ── Step 1: Pre-market checks ──
            logger.info("-" * 60)
            logger.info("STEP 1: Pre-market checks")
            logger.info("-" * 60)

            account_equity = self._pre_market_checks()
            if account_equity <= 0:
                summary["errors"].append("Pre-market checks failed")
                return summary

            # ── Step 2: Generate signals ──
            logger.info("-" * 60)
            logger.info("STEP 2: Signal generation")
            logger.info("-" * 60)

            signals = self._generate_signals()
            summary["signals"] = {
                sym: {
                    "score": sig.composite_score,
                    "strategy": sig.strategy.value,
                    "actionable": sig.is_actionable,
                    "regime": sig.regime.value,
                }
                for sym, sig in signals.items()
            }

            # ── Step 3: Position management (close first) ──
            logger.info("-" * 60)
            logger.info("STEP 3: Position management")
            logger.info("-" * 60)

            closed = self._manage_positions(account_equity)
            summary["positions_closed"] = closed

            # ── Step 4: Contract selection ──
            logger.info("-" * 60)
            logger.info("STEP 4: Contract selection")
            logger.info("-" * 60)

            selections = self._select_contracts(signals)
            summary["selections"] = {
                sym: {
                    "strategy": sel.strategy.value,
                    "valid": sel.is_valid,
                    "credit": sel.net_credit,
                    "reason": sel.reason,
                }
                for sym, sel in selections.items()
            }

            # ── Step 5: Order execution ──
            logger.info("-" * 60)
            logger.info("STEP 5: Order execution")
            logger.info("-" * 60)

            submitted = self._execute_trades(
                signals, selections, account_equity
            )
            summary["orders_submitted"] = submitted

            # ── Step 6: Performance tracking ──
            logger.info("-" * 60)
            logger.info("STEP 6: Performance update")
            logger.info("-" * 60)

            self._update_performance(account_equity, closed)

            # ── Step 7: Report ──
            logger.info("-" * 60)
            logger.info("STEP 7: Cycle report")
            logger.info("-" * 60)

            self._report(summary, account_equity)

        except Exception as exc:
            self._state.errors += 1
            summary["errors"].append(str(exc))
            logger.error("Trading cycle error: %s", exc, exc_info=True)

        finally:
            # Save state
            self._save_state()
            if self._tracker:
                self._tracker.save()

            elapsed = time.time() - cycle_start
            logger.info(
                "Cycle #%d complete in %.1f seconds",
                self._state.total_runs,
                elapsed,
            )

        return summary

    def run_continuous(self, interval_seconds: int = 3600) -> None:
        """Run the trading loop continuously.

        Args:
            interval_seconds: Seconds between cycles (default: 1 hour).
        """
        self._running = True

        # Graceful shutdown handler
        def _shutdown(signum, frame):
            logger.info("Shutdown signal received — completing current cycle...")
            self._running = False

        signal.signal(signal.SIGINT, _shutdown)
        signal.signal(signal.SIGTERM, _shutdown)

        logger.info(
            "Starting continuous trading loop "
            "(interval=%ds, mode=%s, dry_run=%s)",
            interval_seconds,
            self._mode,
            self._dry_run,
        )

        while self._running:
            try:
                self.run_once()
            except Exception as exc:
                logger.error("Cycle failed: %s", exc, exc_info=True)

            if self._running:
                logger.info(
                    "Next cycle in %d seconds (Ctrl+C to stop)...",
                    interval_seconds,
                )
                # Sleep in small increments so we can catch shutdown signals
                for _ in range(interval_seconds):
                    if not self._running:
                        break
                    time.sleep(1)

        logger.info("Trading loop stopped gracefully")

    # ------------------------------------------------------------------
    # Pipeline Steps
    # ------------------------------------------------------------------

    def _pre_market_checks(self) -> float:
        """Run pre-market checks. Returns account equity (0 if failed)."""
        # Fetch account
        try:
            account = self._data_engine.get_account()
            equity = account["equity"]
            buying_power = account["buying_power"]
            status = account["status"]

            logger.info(
                "Account: equity=$%s, buying_power=$%s, status=%s",
                f"{equity:,.2f}",
                f"{buying_power:,.2f}",
                status,
            )
        except Exception as exc:
            logger.error("Could not fetch account: %s", exc)
            return 0.0

        # Initialize risk manager state
        self._risk_manager.kill_state.current_equity = equity
        if equity > self._risk_manager.kill_state.peak_equity:
            self._risk_manager.kill_state.peak_equity = equity

        # Check kill switches
        killed = self._risk_manager.check_kill_switches(equity)
        if killed:
            logger.critical(
                "KILL SWITCH ACTIVE: %s — no trading this cycle",
                self._risk_manager.kill_state.kill_reason,
            )
            return 0.0

        # Sync positions from Alpaca
        if not self._dry_run:
            synced = self._execution.sync_positions()
            logger.info("Synced %d positions from Alpaca", synced)

        logger.info(
            "Pre-market OK: equity=$%s, positions=%d, kill_switch=OFF",
            f"{equity:,.2f}",
            len(self._risk_manager.positions),
        )
        return equity

    def _generate_signals(self) -> dict[str, TradeSignal]:
        """Generate trade signals for all watchlist symbols."""
        signals = self._signal_engine.generate_signals()
        self._state.signals_generated += len(signals)

        for sym, sig in signals.items():
            logger.info(
                "%s: score=%d (%s), strategy=%s, regime=%s, actionable=%s",
                sym,
                sig.composite_score,
                sig.signal_strength,
                sig.strategy.value,
                sig.regime.value,
                sig.is_actionable,
            )

        return signals

    def _update_position_prices(self) -> None:
        """Update current prices for all open positions from live data.

        Uses the IVEngine to fetch option snapshots for held OCC symbols,
        then updates the RiskManager's position book with current mid prices.
        """
        if not self._risk_manager.positions:
            return

        occ_symbols = list(self._risk_manager.positions.keys())

        try:
            # Use IVEngine's snapshot fetcher directly for held symbols
            snapshots = self._iv_engine.get_option_snapshots(occ_symbols)
            price_map: dict[str, float] = {}

            for occ, snap in snapshots.items():
                # Alpaca snapshot: latest_quote has bid_price/ask_price,
                # latest_trade has price
                bid = 0.0
                ask = 0.0
                last = 0.0

                if snap.latest_quote is not None:
                    bid = float(getattr(snap.latest_quote, "bid_price", 0) or 0)
                    ask = float(getattr(snap.latest_quote, "ask_price", 0) or 0)
                if snap.latest_trade is not None:
                    last = float(getattr(snap.latest_trade, "price", 0) or 0)

                # Mid price from bid/ask, fall back to last trade
                if bid > 0 and ask > 0:
                    mid = (bid + ask) / 2
                elif bid > 0 or ask > 0:
                    mid = bid or ask
                elif last > 0:
                    mid = last
                else:
                    continue

                price_map[occ] = mid

            if price_map:
                self._risk_manager.update_position_prices(price_map)
                logger.info(
                    "Updated prices for %d/%d positions via snapshots",
                    len(price_map), len(occ_symbols),
                )
            else:
                logger.warning("No snapshot prices returned, trying chain fallback")
                self._update_prices_via_chain()

        except Exception as exc:
            # Fallback: try per-underlying chain fetch
            logger.warning("Snapshot price update failed (%s), trying chain fallback", exc)
            self._update_prices_via_chain()

    def _update_prices_via_chain(self) -> None:
        """Fallback price update: fetch chains per underlying and match legs.

        Slower than direct snapshot but works when the snapshot endpoint
        returns empty (e.g., outside market hours on the free tier).
        """
        # Collect unique underlyings from open positions
        underlyings: dict[str, list[str]] = {}
        for occ, pos in self._risk_manager.positions.items():
            underlyings.setdefault(pos.underlying, []).append(occ)

        price_map: dict[str, float] = {}

        for underlying, occ_list in underlyings.items():
            try:
                chain = self._data_engine.get_options_chain(
                    underlying, min_dte=0, max_dte=90,
                )
                chain = self._iv_engine.enrich_chain_with_snapshots(chain)

                # Build a lookup from OCC symbol → contract
                chain_map = {c.symbol: c for c in chain.contracts}

                for occ in occ_list:
                    contract = chain_map.get(occ)
                    if contract:
                        mid = contract.mid_price
                        if mid > 0:
                            price_map[occ] = mid

            except Exception as exc:
                logger.warning(
                    "Chain fallback failed for %s: %s", underlying, exc,
                )

        if price_map:
            self._risk_manager.update_position_prices(price_map)
            logger.info(
                "Updated prices for %d positions via chain fallback",
                len(price_map),
            )

    def _manage_positions(self, account_equity: float) -> int:
        """Check existing positions and close as needed. Returns count closed."""
        # Update position prices with live market data
        if self._risk_manager.positions:
            self._update_position_prices()

        closed_count = 0

        # ── Check spread-level exits first ──
        spreads_to_close = self._risk_manager.get_spreads_to_close()
        for spread_id in spreads_to_close:
            try:
                spread = self._risk_manager.spread_positions.get(spread_id)
                if not spread:
                    continue

                pnl = spread.compute_pnl(self._risk_manager.positions)
                pnl_pct = spread.compute_pnl_pct(self._risk_manager.positions)

                logger.info(
                    "Closing spread: %s %s (P&L=$%.2f, %.0f%%)",
                    spread.underlying,
                    spread.strategy,
                    pnl,
                    pnl_pct * 100,
                )

                # Record trade
                self._tracker.record_trade(TradeRecord(
                    symbol=spread.spread_id,
                    underlying=spread.underlying,
                    strategy=spread.strategy,
                    side="sell",
                    quantity=spread.quantity,
                    entry_price=spread.entry_credit / 100 / max(spread.quantity, 1),
                    exit_price=0.0,
                    entry_time=spread.entry_time,
                    exit_time=datetime.now(timezone.utc).isoformat(),
                    pnl=pnl,
                    pnl_pct=pnl_pct,
                ))

                # Remove spread and its legs
                self._risk_manager.remove_spread_position(spread_id)
                closed_count += 1

            except Exception as exc:
                logger.error("Failed to close spread %s: %s", spread_id, exc)

        # ── Check individual (non-spread) leg exits ──
        to_close = self._risk_manager.get_positions_to_close()
        for symbol in to_close:
            # Skip if already closed as part of a spread
            if symbol not in self._risk_manager.positions:
                continue

            try:
                pos = self._risk_manager.positions[symbol]
                logger.info(
                    "Closing position: %s (P&L=%.1f%%)",
                    symbol,
                    pos.pnl_pct * 100,
                )

                closed = self._risk_manager.remove_position(symbol)
                if closed:
                    self._tracker.record_trade(TradeRecord(
                        symbol=symbol,
                        underlying=pos.underlying,
                        strategy="close",
                        side="buy" if pos.quantity < 0 else "sell",
                        quantity=abs(pos.quantity),
                        entry_price=pos.entry_price,
                        exit_price=pos.current_price,
                        entry_time=pos.entry_time,
                        exit_time=datetime.now(timezone.utc).isoformat(),
                        pnl=pos.unrealized_pnl,
                        pnl_pct=pos.pnl_pct,
                    ))
                    closed_count += 1

            except Exception as exc:
                logger.error("Failed to close %s: %s", symbol, exc)

        self._state.trades_closed += closed_count
        logger.info(
            "Position management: %d spreads + %d legs flagged, %d closed",
            len(spreads_to_close),
            len(to_close),
            closed_count,
        )
        return closed_count

    def _select_contracts(
        self,
        signals: dict[str, TradeSignal],
    ) -> dict[str, ContractSelection]:
        """Select optimal contracts for actionable signals."""
        selections: dict[str, ContractSelection] = {}

        for symbol, sig in signals.items():
            if not sig.is_actionable:
                continue

            try:
                # Get the chain (already fetched by signal engine and cached)
                chain = self._data_engine.get_options_chain(
                    symbol,
                    min_dte=max((sig.target_dte or 30) - 10, 14),
                    max_dte=(sig.target_dte or 30) + 10,
                )

                # Get spot price
                spot = self._data_engine.get_current_price(symbol)

                # Enrich with live data
                iv_engine = IVEngine(self._config)
                chain = iv_engine.enrich_chain_with_snapshots(chain)

                # Select contracts
                selection = self._selector.select(sig, chain, spot)
                selections[symbol] = selection

                if selection.is_valid:
                    logger.info(
                        "%s SELECTION: %s — credit=$%.2f, max_loss=$%.2f, PoP=%.0f%%",
                        symbol,
                        selection.reason,
                        selection.net_credit,
                        selection.max_loss if selection.max_loss != float("inf") else -1,
                        selection.expected_pop * 100,
                    )
                else:
                    logger.info(
                        "%s: No valid selection — %s",
                        symbol,
                        selection.reason,
                    )

            except Exception as exc:
                logger.error("Contract selection for %s: %s", symbol, exc)

        return selections

    def _execute_trades(
        self,
        signals: dict[str, TradeSignal],
        selections: dict[str, ContractSelection],
        account_equity: float,
    ) -> int:
        """Execute trades for valid selections. Returns count submitted."""
        submitted = 0

        for symbol, selection in selections.items():
            if not selection.is_valid:
                continue

            sig = signals.get(symbol)
            if not sig:
                continue

            # ── Duplicate-underlying check ──
            if self._risk_manager.has_position_on_underlying(symbol):
                logger.info(
                    "%s: Skipping — already have open position on this underlying",
                    symbol,
                )
                continue

            try:
                # Compute position size
                premium_est = selection.net_credit / 100 if selection.net_credit > 0 else 0
                spot = self._data_engine.get_current_price(symbol)

                # For defined-risk strategies, pass actual max loss for sizing
                max_loss = (
                    selection.max_loss
                    if selection.max_loss and selection.max_loss > 0
                    else None
                )

                contracts = self._risk_manager.compute_position_size(
                    composite_score=sig.composite_score,
                    regime=sig.regime,
                    account_equity=account_equity,
                    premium_per_contract=premium_est,
                    underlying_price=spot,
                    n_existing_positions=len(self._risk_manager.positions),
                    max_loss_per_contract=max_loss,
                )

                if contracts <= 0:
                    logger.info("%s: Position sizing returned 0 contracts", symbol)
                    continue

                # Execute based on strategy
                now_ts = datetime.now(timezone.utc).isoformat()

                if selection.strategy in (
                    Strategy.PUT_CREDIT_SPREAD,
                    Strategy.CALL_CREDIT_SPREAD,
                ) and selection.short_leg and selection.long_leg:
                    # Submit as 2-leg MLEG spread
                    spread = self._execution.build_credit_spread(
                        selection.short_leg,
                        selection.long_leg,
                        contracts,
                    )
                    result = self._execution.submit_spread(spread)

                    if result.status == OrderStatus.FILLED:
                        submitted += 1
                        self._state.trades_submitted += 1

                        # Register as spread position
                        sp = SpreadPosition(
                            spread_id=f"{symbol}_{selection.strategy.value}_{now_ts[:10]}",
                            underlying=symbol,
                            strategy=selection.strategy.value,
                            legs=[leg.symbol for leg in spread.legs],
                            entry_credit=spread.net_credit,
                            max_loss=spread.max_loss,
                            entry_time=now_ts,
                            quantity=contracts,
                        )
                        self._risk_manager.add_spread_position(sp)

                        logger.info(
                            "TRADE FILLED: %s %s %d × spread, credit=$%.2f",
                            symbol,
                            selection.strategy.value,
                            contracts,
                            spread.net_credit,
                        )

                elif selection.strategy == Strategy.SHORT_PUT and selection.short_leg:
                    # Single leg
                    order = self._execution.build_order(
                        selection.short_leg,
                        OrderSide.SELL,
                        contracts,
                    )
                    result = self._execution.submit_order(order)

                    if result.status == OrderStatus.FILLED:
                        submitted += 1
                        self._state.trades_submitted += 1
                        logger.info(
                            "TRADE FILLED: %s short put %d × %s @ $%.2f",
                            symbol,
                            contracts,
                            selection.short_leg.symbol,
                            result.filled_price,
                        )

                elif selection.strategy == Strategy.IRON_CONDOR:
                    # Submit as single 4-leg MLEG order
                    if (
                        selection.put_short
                        and selection.put_long
                        and selection.call_short
                        and selection.call_long
                    ):
                        condor = self._execution.build_iron_condor(
                            selection.put_short,
                            selection.put_long,
                            selection.call_short,
                            selection.call_long,
                            contracts,
                        )
                        result = self._execution.submit_spread(condor)

                        if result.status == OrderStatus.FILLED:
                            submitted += 1
                            self._state.trades_submitted += 1

                            # Register as spread position
                            sp = SpreadPosition(
                                spread_id=f"{symbol}_iron_condor_{now_ts[:10]}",
                                underlying=symbol,
                                strategy="iron_condor",
                                legs=[leg.symbol for leg in condor.legs],
                                entry_credit=condor.net_credit,
                                max_loss=condor.max_loss,
                                entry_time=now_ts,
                                quantity=contracts,
                            )
                            self._risk_manager.add_spread_position(sp)

                            logger.info(
                                "%s: Iron condor %d contracts, "
                                "credit=$%.2f, max_loss=$%.2f",
                                symbol,
                                contracts,
                                condor.net_credit,
                                condor.max_loss,
                            )

            except Exception as exc:
                logger.error("Execution for %s: %s", symbol, exc)
                self._state.errors += 1

        logger.info("Orders submitted: %d", submitted)
        return submitted

    def _update_performance(
        self,
        account_equity: float,
        trades_closed: int,
    ) -> None:
        """Update performance tracker with today's data."""
        self._tracker.record_daily_snapshot(
            equity=account_equity,
            positions_count=len(self._risk_manager.positions),
            trades_closed_today=trades_closed,
        )

    def _report(self, summary: dict, account_equity: float) -> None:
        """Log cycle summary and performance report."""
        # Portfolio state
        port = self._risk_manager.portfolio_summary(account_equity)

        logger.info(
            "\nCYCLE #%d SUMMARY:\n"
            "  Signals:            %d\n"
            "  Actionable:         %d\n"
            "  Orders Submitted:   %d\n"
            "  Positions Closed:   %d\n"
            "  Open Positions:     %d\n"
            "  Net Delta:          %.2f\n"
            "  Net Theta/day:      $%.2f\n"
            "  Kill Switch:        %s\n"
            "  Errors:             %d",
            self._state.total_runs,
            len(summary.get("signals", {})),
            sum(1 for s in summary.get("signals", {}).values()
                if s.get("actionable")),
            summary.get("orders_submitted", 0),
            summary.get("positions_closed", 0),
            port["n_positions"],
            port["net_delta"],
            port["net_theta"] * 100,
            "ACTIVE" if port["kill_switch"] else "OK",
            len(summary.get("errors", [])),
        )

        # Performance report (if we have trade history)
        if self._tracker and self._tracker._trades:
            logger.info("\n%s", self._tracker.format_report())

        # Bot lifetime stats
        logger.info(
            "\nBOT LIFETIME STATS:\n"
            "  Total Runs:         %d\n"
            "  Signals Generated:  %d\n"
            "  Trades Submitted:   %d\n"
            "  Trades Closed:      %d\n"
            "  Total Errors:       %d",
            self._state.total_runs,
            self._state.signals_generated,
            self._state.trades_submitted,
            self._state.trades_closed,
            self._state.errors,
        )

        # Write portfolio snapshot for dashboard
        self._write_portfolio_snapshot(account_equity)

        # Generate daily report (and weekly on Fridays)
        try:
            rg = ReportGenerator(self._config.data_dir)
            rg.generate_and_save_daily()
            et_now = datetime.now(ZoneInfo("America/New_York"))
            if et_now.weekday() == 4:  # Friday
                rg.generate_and_save_weekly()
        except Exception:
            logger.warning("Report generation failed", exc_info=True)

    def _write_portfolio_snapshot(self, account_equity: float) -> None:
        """Write current portfolio state to JSON for the dashboard."""
        try:
            pg = self._risk_manager.compute_portfolio_greeks()
            ks = self._risk_manager.kill_state

            snapshot = {
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "account_equity": account_equity,
                "positions": [
                    {
                        "symbol": sym,
                        "underlying": pos.underlying,
                        "option_type": pos.option_type.value,
                        "strike": pos.strike,
                        "expiration": pos.expiration,
                        "quantity": pos.quantity,
                        "entry_price": pos.entry_price,
                        "current_price": pos.current_price,
                        "unrealized_pnl": pos.unrealized_pnl,
                        "pnl_pct": pos.pnl_pct,
                        "greeks": (
                            asdict(pos.greeks) if pos.greeks else None
                        ),
                    }
                    for sym, pos in self._risk_manager.positions.items()
                ],
                "spreads": [
                    {
                        "spread_id": sp.spread_id,
                        "underlying": sp.underlying,
                        "strategy": sp.strategy,
                        "legs": sp.legs,
                        "entry_credit": sp.entry_credit,
                        "max_loss": sp.max_loss,
                        "entry_time": sp.entry_time,
                        "quantity": sp.quantity,
                    }
                    for sp in self._risk_manager.spread_positions.values()
                ],
                "portfolio_greeks": {
                    "delta": pg.delta,
                    "gamma": pg.gamma,
                    "theta": pg.theta,
                    "vega": pg.vega,
                    "total_notional": pg.total_notional,
                    "total_premium": pg.total_premium,
                },
                "kill_switch": {
                    "is_killed": ks.is_killed,
                    "kill_reason": ks.kill_reason,
                    "kill_time": ks.kill_time,
                    "daily_pnl": ks.daily_pnl,
                    "weekly_pnl": ks.weekly_pnl,
                    "peak_equity": ks.peak_equity,
                },
            }

            # Atomic write
            self._config.data_dir.mkdir(parents=True, exist_ok=True)
            target = self._config.data_dir / "portfolio_snapshot.json"
            fd, tmp_path = tempfile.mkstemp(
                dir=self._config.data_dir, suffix=".tmp"
            )
            with open(fd, "w") as f:
                json.dump(snapshot, f, indent=2, default=str)
            Path(tmp_path).replace(target)

        except Exception:
            logger.warning("Portfolio snapshot write failed", exc_info=True)

    # ------------------------------------------------------------------
    # State Persistence
    # ------------------------------------------------------------------

    def _save_state(self) -> None:
        """Save bot state to disk."""
        self._config.data_dir.mkdir(parents=True, exist_ok=True)
        with open(self._state_file, "w") as f:
            f.write(self._state.to_json())

    def _load_state(self) -> None:
        """Load bot state from disk."""
        if self._state_file.exists():
            try:
                with open(self._state_file) as f:
                    self._state = BotState.from_json(f.read())
                logger.info(
                    "Loaded bot state: %d runs, %d trades",
                    self._state.total_runs,
                    self._state.trades_submitted,
                )
            except Exception:
                self._state = BotState(mode=self._mode)


# =====================================================================
# Entry Point
# =====================================================================

def run_paper_trading(
    single_run: bool = True,
    interval: int = 3600,
    dry_run: bool = True,
) -> None:
    """Entry point for paper trading.

    Args:
        single_run: If True, run once and exit. If False, run continuously.
        interval: Seconds between cycles in continuous mode.
        dry_run: If True, simulate fills locally. If False, submit to Alpaca.
    """
    config = AppConfig()
    setup_logging(
        level=config.trading.log_level,
        log_dir=config.log_dir,
    )

    logger.info("=" * 60)
    logger.info("OPTIONS BOT — Phase 5: Paper Trading")
    logger.info("=" * 60)

    loop = TradingLoop(
        config=config,
        dry_run=dry_run,
        mode="paper" if config.alpaca.is_paper else "live",
    )

    if single_run:
        summary = loop.run_once()
        logger.info("Single run complete. Errors: %d", len(summary.get("errors", [])))
    else:
        loop.run_continuous(interval_seconds=interval)
