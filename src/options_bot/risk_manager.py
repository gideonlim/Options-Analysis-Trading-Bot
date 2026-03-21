"""Risk Manager: position sizing, portfolio Greeks, and kill switches.

Implements institutional-grade risk controls:
- Kelly Criterion with fractional sizing and correlation adjustment
- Portfolio-level Greeks aggregation and limits
- Per-position and portfolio-wide drawdown tracking
- Kill switches and circuit breakers that halt trading automatically

Phase 4 of the Options Bot implementation.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum

import numpy as np

from options_bot.config import AppConfig
from options_bot.exceptions import RiskLimitError
from options_bot.models import Greeks, OptionContract, OptionType, Regime

logger = logging.getLogger(__name__)


# =====================================================================
# Data Structures
# =====================================================================

class OrderSide(str, Enum):
    """Whether we are selling or buying to open."""
    SELL = "sell"
    BUY = "buy"


class OrderType(str, Enum):
    """Order type."""
    LIMIT = "limit"
    MARKET = "market"


class OrderStatus(str, Enum):
    """Lifecycle of an order."""
    PENDING = "pending"
    SUBMITTED = "submitted"
    FILLED = "filled"
    PARTIALLY_FILLED = "partially_filled"
    CANCELLED = "cancelled"
    REJECTED = "rejected"


@dataclass(slots=True)
class Position:
    """A single options position in the portfolio."""
    symbol: str  # OCC symbol (e.g., SPY260417P00550000)
    underlying: str
    option_type: OptionType
    strike: float
    expiration: str  # ISO date
    quantity: int  # positive = long, negative = short
    entry_price: float  # per-contract premium (mid at entry)
    entry_time: str
    current_price: float = 0.0
    greeks: Greeks | None = None

    @property
    def notional(self) -> float:
        """Notional exposure = strike × 100 × |quantity|."""
        return self.strike * 100 * abs(self.quantity)

    @property
    def market_value(self) -> float:
        """Current market value of position."""
        return self.current_price * 100 * self.quantity

    @property
    def unrealized_pnl(self) -> float:
        """Unrealized P&L (positive = profitable)."""
        # For short positions: profit when price drops
        return (self.entry_price - self.current_price) * 100 * abs(self.quantity) \
            if self.quantity < 0 else \
            (self.current_price - self.entry_price) * 100 * abs(self.quantity)

    @property
    def pnl_pct(self) -> float:
        """P&L as % of premium collected/paid."""
        premium = self.entry_price * 100 * abs(self.quantity)
        return self.unrealized_pnl / premium if premium > 0 else 0.0


@dataclass
class SpreadPosition:
    """A grouped spread/condor position (multiple legs on same underlying).

    Tracks the spread as a single unit for P&L, exit rules, and
    duplicate-underlying detection.
    """
    spread_id: str  # Unique identifier (e.g., "JPM_iron_condor_20260410")
    underlying: str
    strategy: str  # iron_condor, put_credit_spread, etc.
    legs: list[str] = field(default_factory=list)  # OCC symbols of legs
    entry_credit: float = 0.0  # Net credit received (total $)
    max_loss: float = 0.0  # Max possible loss ($)
    entry_time: str = ""
    quantity: int = 1  # Number of spreads

    @property
    def net_pnl(self) -> float:
        """Compute net P&L from legs. Needs external position data."""
        # Calculated externally from leg positions
        return 0.0

    def compute_pnl(self, positions: dict[str, "Position"]) -> float:
        """Compute spread P&L from individual leg positions.

        For a credit spread: profit = entry_credit - current cost to close
        Current cost to close = sum of (current_price × 100 × |qty|) for each leg,
        with sign: short legs cost to buy back, long legs recovered by selling.
        """
        total_pnl = 0.0
        for occ in self.legs:
            pos = positions.get(occ)
            if pos:
                total_pnl += pos.unrealized_pnl
        return total_pnl

    def compute_pnl_pct(self, positions: dict[str, "Position"]) -> float:
        """P&L as % of credit received."""
        if self.entry_credit <= 0:
            return 0.0
        return self.compute_pnl(positions) / self.entry_credit


@dataclass(slots=True)
class PortfolioGreeks:
    """Aggregated Greeks across all positions."""
    delta: float = 0.0
    gamma: float = 0.0
    theta: float = 0.0  # daily
    vega: float = 0.0
    total_notional: float = 0.0
    total_premium: float = 0.0

    @property
    def delta_dollars(self) -> float:
        """Dollar delta = delta × 100 (per $1 move in underlying)."""
        return self.delta * 100

    @property
    def gamma_dollars(self) -> float:
        """Dollar gamma = gamma × 100 (per $1 move)."""
        return self.gamma * 100

    @property
    def theta_dollars(self) -> float:
        """Daily theta income in dollars."""
        return self.theta * 100

    @property
    def vega_dollars(self) -> float:
        """Dollar vega per 1% IV move."""
        return self.vega * 100


@dataclass(slots=True)
class RiskLimits:
    """Configurable risk limits for the portfolio."""
    # Position-level limits
    max_position_pct: float = 0.05  # Max % of account per position
    max_positions: int = 10  # Max concurrent positions
    max_contracts_per_trade: int = 10
    min_dte: int = 14  # Don't sell options with <14 DTE
    max_dte: int = 60  # Don't sell options with >60 DTE
    min_delta: float = 0.10  # Min |delta| for short options
    max_delta: float = 0.35  # Max |delta| for short options

    # Portfolio-level limits
    max_portfolio_delta: float = 50.0  # Max |net delta| across portfolio
    max_portfolio_vega: float = 500.0  # Max |net vega|
    max_portfolio_notional_pct: float = 0.50  # Max notional as % of account
    max_sector_concentration: float = 0.30  # Max % in single underlying

    # Drawdown limits (kill switches)
    max_daily_loss_pct: float = 0.02  # -2% daily → halt trading
    max_weekly_loss_pct: float = 0.05  # -5% weekly → halt trading
    max_position_loss_pct: float = 2.0  # Position loss > 2× premium → close

    # Circuit breakers
    max_vix_for_entry: float = 35.0  # Don't enter new trades above VIX 35
    min_account_equity_pct: float = 0.80  # Stop if equity drops below 80% of peak


@dataclass
class KillSwitchState:
    """Tracks kill switch / circuit breaker state."""
    is_killed: bool = False
    kill_reason: str = ""
    kill_time: str = ""
    daily_pnl: float = 0.0
    weekly_pnl: float = 0.0
    peak_equity: float = 0.0
    current_equity: float = 0.0
    trades_today: int = 0
    last_reset_date: str = ""

    def activate(self, reason: str) -> None:
        """Activate kill switch."""
        self.is_killed = True
        self.kill_reason = reason
        self.kill_time = datetime.now(timezone.utc).isoformat()
        logger.critical("KILL SWITCH ACTIVATED: %s", reason)

    def reset(self) -> None:
        """Reset kill switch (manual override)."""
        self.is_killed = False
        self.kill_reason = ""
        self.kill_time = ""
        logger.warning("Kill switch manually reset")


# =====================================================================
# Kelly Criterion
# =====================================================================

def kelly_fraction(
    win_rate: float,
    avg_win: float,
    avg_loss: float,
    fraction: float = 0.25,
) -> float:
    """Compute fractional Kelly criterion for position sizing.

    Full Kelly:  f* = (p × b - q) / b
    where p = win probability, q = 1-p, b = win/loss ratio

    We use fractional Kelly (default 25%) to reduce drawdowns.
    Half Kelly reduces max drawdown by ~75% with only ~25% less return.
    Quarter Kelly is even more conservative — appropriate for options
    where tail risks are extreme.

    Args:
        win_rate: Probability of profit (0-1).
        avg_win: Average winning trade return.
        avg_loss: Average losing trade return (positive number).
        fraction: Kelly fraction (0.25 = quarter Kelly).

    Returns:
        Position size as fraction of account (0 to max_cap).
    """
    if avg_loss <= 0 or win_rate <= 0 or win_rate >= 1:
        return 0.0

    b = avg_win / avg_loss  # Win/loss ratio
    p = win_rate
    q = 1.0 - p

    full_kelly = (p * b - q) / b

    if full_kelly <= 0:
        return 0.0

    # Apply fractional Kelly
    sized = full_kelly * fraction

    # Cap at reasonable maximum
    return min(sized, 0.10)  # Never more than 10% per position


def kelly_with_correlation(
    win_rate: float,
    avg_win: float,
    avg_loss: float,
    n_positions: int,
    avg_correlation: float = 0.5,
    fraction: float = 0.25,
) -> float:
    """Kelly sizing adjusted for portfolio correlation.

    When positions are correlated, we need to reduce each position
    size to prevent concentrated drawdowns. The adjustment divides
    by an effective number of independent bets.

    Args:
        win_rate: Win probability.
        avg_win: Average win.
        avg_loss: Average loss (positive).
        n_positions: Current number of positions.
        avg_correlation: Average pairwise correlation (0-1).
        fraction: Kelly fraction.

    Returns:
        Adjusted position size as fraction of account.
    """
    base_kelly = kelly_fraction(win_rate, avg_win, avg_loss, fraction)

    if n_positions <= 1 or base_kelly <= 0:
        return base_kelly

    # Effective number of independent bets
    # With perfect correlation, effective_n = 1
    # With zero correlation, effective_n = n_positions
    effective_n = n_positions / (
        1 + (n_positions - 1) * avg_correlation
    )

    # Scale Kelly by diversification factor
    return base_kelly / max(effective_n, 1.0)


# =====================================================================
# Risk Manager
# =====================================================================

class RiskManager:
    """Portfolio risk management and position sizing.

    Enforces risk limits at position and portfolio level,
    manages kill switches, and computes optimal position sizes.

    Usage:
        rm = RiskManager(config)
        size = rm.compute_position_size(signal, regime, account_equity)
        rm.validate_new_trade(contract, quantity, account_equity)
        rm.check_kill_switches(account_equity)
    """

    def __init__(
        self,
        config: AppConfig,
        limits: RiskLimits | None = None,
    ) -> None:
        self._config = config
        self.limits = limits or RiskLimits(
            max_position_pct=config.trading.max_position_pct,
        )
        self.positions: dict[str, Position] = {}
        self.spread_positions: dict[str, SpreadPosition] = {}
        self.kill_state = KillSwitchState()
        self._trade_history: list[dict] = []

    # ------------------------------------------------------------------
    # Spread Position Management
    # ------------------------------------------------------------------

    def add_spread_position(self, spread: SpreadPosition) -> None:
        """Register a spread position (groups legs by underlying)."""
        self.spread_positions[spread.spread_id] = spread
        logger.info(
            "Spread position added: %s %s (%d legs), credit=$%.2f",
            spread.underlying,
            spread.strategy,
            len(spread.legs),
            spread.entry_credit,
        )

    def remove_spread_position(self, spread_id: str) -> SpreadPosition | None:
        """Remove a closed spread position and its legs."""
        spread = self.spread_positions.pop(spread_id, None)
        if spread:
            pnl = spread.compute_pnl(self.positions)
            logger.info(
                "Spread closed: %s %s, P&L=$%.2f",
                spread.underlying,
                spread.strategy,
                pnl,
            )
            # Remove individual legs
            for occ in spread.legs:
                self.positions.pop(occ, None)
        return spread

    def has_position_on_underlying(self, underlying: str) -> bool:
        """Check if there's already an open position on this underlying."""
        # Check spread positions
        for sp in self.spread_positions.values():
            if sp.underlying == underlying:
                return True
        # Check individual positions
        for pos in self.positions.values():
            if pos.underlying == underlying:
                return True
        return False

    def get_spreads_to_close(self) -> list[str]:
        """Identify spread positions that should be closed.

        Reasons:
        1. Spread P&L exceeds profit target (50% of credit)
        2. Spread P&L exceeds max loss threshold
        3. Any leg approaching expiration (<7 DTE)

        Returns:
            List of spread_ids to close.
        """
        to_close: list[str] = []
        from datetime import date as date_cls

        for spread_id, spread in self.spread_positions.items():
            reasons: list[str] = []

            pnl = spread.compute_pnl(self.positions)
            pnl_pct = spread.compute_pnl_pct(self.positions)

            # Profit target: close at 50% of credit received
            if pnl > 0 and spread.entry_credit > 0 and pnl_pct >= 0.50:
                reasons.append(f"profit target {pnl_pct:.0%} of credit")

            # Max loss: close if loss exceeds credit received
            if pnl < 0 and abs(pnl) > spread.entry_credit:
                reasons.append(f"loss ${abs(pnl):.0f} > credit ${spread.entry_credit:.0f}")

            # DTE check on any leg
            for occ in spread.legs:
                pos = self.positions.get(occ)
                if pos:
                    try:
                        exp_date = date_cls.fromisoformat(pos.expiration)
                        dte = (exp_date - date_cls.today()).days
                        if dte < 7:
                            reasons.append(f"DTE={dte} (gamma risk)")
                            break
                    except (ValueError, TypeError):
                        pass

            if reasons:
                logger.info(
                    "Spread %s flagged for close: %s (P&L=$%.2f, %.0f%%)",
                    spread_id,
                    ", ".join(reasons),
                    pnl,
                    pnl_pct * 100,
                )
                to_close.append(spread_id)

        return to_close

    # ------------------------------------------------------------------
    # Position Sizing
    # ------------------------------------------------------------------

    def compute_position_size(
        self,
        composite_score: float,
        regime: Regime,
        account_equity: float,
        premium_per_contract: float,
        underlying_price: float,
        n_existing_positions: int = 0,
        max_loss_per_contract: float | None = None,
    ) -> int:
        """Compute optimal number of contracts to trade.

        Uses Kelly Criterion as a starting point, then applies:
        1. Regime-based scaling (reduced in correction/crisis)
        2. Correlation adjustment for existing positions
        3. Hard caps from RiskLimits

        Args:
            composite_score: Signal score (0-100).
            regime: Current market regime.
            account_equity: Total account equity.
            premium_per_contract: Expected premium per contract (×100).
            underlying_price: Current price of underlying.
            n_existing_positions: Number of open positions.
            max_loss_per_contract: For defined-risk strategies (spreads, condors),
                the actual max loss per contract. If None, uses margin estimate.

        Returns:
            Number of contracts (0 if trade rejected).
        """
        if self.kill_state.is_killed:
            logger.warning("Kill switch active — no new positions")
            return 0

        # Estimate win rate from composite score
        # Premium selling strategies have high base win rates:
        # Iron condors / credit spreads at 0.15-0.20 delta → ~70-80% win rate
        # Score modulates: 60 → 68%, 70 → 72%, 80 → 76%, 90+ → 80%
        win_rate = 0.60 + (composite_score - 50) * 0.004
        win_rate = np.clip(win_rate, 0.55, 0.85)

        # Premium selling P&L profile:
        # Manage winners at ~50% of max profit (take profits early)
        # Avg loss depends on strategy — defined-risk caps at spread width
        # Empirical: well-managed premium selling → avg_win ≈ avg_loss (1:1)
        # The edge comes from win rate, not payoff ratio
        avg_win = premium_per_contract * 100   # Full premium on winners
        avg_loss = premium_per_contract * 100 * 1.5  # Avg loss ~1.5× premium

        # Kelly with correlation
        kelly_pct = kelly_with_correlation(
            win_rate=win_rate,
            avg_win=avg_win,
            avg_loss=avg_loss,
            n_positions=max(n_existing_positions, 1),
            avg_correlation=0.6,  # Options tend to be correlated
            fraction=0.25,
        )

        # Regime scaling
        regime_scale = {
            Regime.BULL: 1.0,
            Regime.CORRECTION: 0.5,
            Regime.CRISIS: 0.0,  # No new positions in crisis
        }
        kelly_pct *= regime_scale.get(regime, 0.5)

        # Score-based scaling (linear from 55-100)
        # Minimum score of 55 to trade; ramps up to full Kelly at 90+
        if composite_score < 55:
            return 0
        score_scale = np.clip((composite_score - 55) / 35.0, 0.15, 1.0)
        kelly_pct *= score_scale

        # Ensure minimum Kelly of 1% when all filters passed
        # This prevents triple-dampening from zeroing out valid signals
        if kelly_pct > 0:
            kelly_pct = max(kelly_pct, 0.01)

        # Cap at position limit
        max_pct = self.limits.max_position_pct
        position_pct = min(kelly_pct, max_pct)

        # Convert to number of contracts
        position_dollars = account_equity * position_pct

        # Risk per contract: use actual max loss for defined-risk, margin for naked
        if max_loss_per_contract is not None and max_loss_per_contract > 0:
            # Defined-risk strategies (spreads, condors): risk = max loss
            risk_per_contract = max_loss_per_contract
        else:
            # Naked/undefined-risk: use ~20% margin of notional
            risk_per_contract = underlying_price * 100 * 0.20

        contracts = int(position_dollars / max(risk_per_contract, 1))
        contracts = min(contracts, self.limits.max_contracts_per_trade)
        contracts = max(contracts, 0)

        # Minimum 1 contract for valid positive-edge signals
        if contracts == 0 and kelly_pct > 0 and risk_per_contract <= account_equity * max_pct:
            contracts = 1

        logger.info(
            "Position sizing: score=%.0f, regime=%s, kelly=%.2f%%, "
            "regime_scale=%.1f, contracts=%d",
            composite_score,
            regime.value,
            kelly_pct * 100,
            regime_scale.get(regime, 0.5),
            contracts,
        )

        return contracts

    # ------------------------------------------------------------------
    # Trade Validation
    # ------------------------------------------------------------------

    def validate_new_trade(
        self,
        contract: OptionContract,
        quantity: int,
        account_equity: float,
        side: OrderSide = OrderSide.SELL,
    ) -> None:
        """Validate a proposed trade against all risk limits.

        Raises RiskLimitError if any limit would be breached.

        Args:
            contract: The option contract to trade.
            quantity: Number of contracts.
            account_equity: Current account equity.
            side: Buy or sell.
        """
        errors: list[str] = []

        # Kill switch
        if self.kill_state.is_killed:
            raise RiskLimitError(
                f"Kill switch active: {self.kill_state.kill_reason}"
            )

        # DTE limits
        if contract.dte is not None:
            if contract.dte < self.limits.min_dte:
                errors.append(
                    f"DTE {contract.dte} < minimum {self.limits.min_dte}"
                )
            if contract.dte > self.limits.max_dte:
                errors.append(
                    f"DTE {contract.dte} > maximum {self.limits.max_dte}"
                )

        # Delta limits (for selling)
        if side == OrderSide.SELL and contract.greeks:
            delta = abs(contract.greeks.delta)
            if delta < self.limits.min_delta:
                errors.append(
                    f"|Delta| {delta:.2f} < minimum {self.limits.min_delta}"
                )
            if delta > self.limits.max_delta:
                errors.append(
                    f"|Delta| {delta:.2f} > maximum {self.limits.max_delta}"
                )

        # Contracts limit
        if quantity > self.limits.max_contracts_per_trade:
            errors.append(
                f"Quantity {quantity} > max {self.limits.max_contracts_per_trade}"
            )

        # Position count
        if len(self.positions) >= self.limits.max_positions:
            errors.append(
                f"At max positions ({self.limits.max_positions})"
            )

        # Notional exposure
        new_notional = contract.strike * 100 * quantity
        portfolio = self.compute_portfolio_greeks()
        total_notional = portfolio.total_notional + new_notional
        max_notional = account_equity * self.limits.max_portfolio_notional_pct
        if total_notional > max_notional:
            errors.append(
                f"Notional {total_notional:,.0f} exceeds "
                f"{self.limits.max_portfolio_notional_pct:.0%} limit "
                f"({max_notional:,.0f})"
            )

        # Sector concentration
        underlying_notional = sum(
            p.notional for p in self.positions.values()
            if p.underlying == contract.underlying
        ) + new_notional
        if underlying_notional / max(account_equity, 1) > self.limits.max_sector_concentration:
            errors.append(
                f"{contract.underlying} concentration "
                f"{underlying_notional / account_equity:.1%} exceeds "
                f"{self.limits.max_sector_concentration:.0%} limit"
            )

        if errors:
            raise RiskLimitError(
                f"Trade rejected — {len(errors)} limit(s) breached: "
                + "; ".join(errors)
            )

        logger.info(
            "Trade validated: %s %d × %s @ %.2f",
            side.value,
            quantity,
            contract.symbol,
            contract.mid_price or 0,
        )

    # ------------------------------------------------------------------
    # Portfolio Greeks
    # ------------------------------------------------------------------

    def compute_portfolio_greeks(self) -> PortfolioGreeks:
        """Aggregate Greeks across all open positions.

        Returns:
            PortfolioGreeks with summed delta/gamma/theta/vega.
        """
        pg = PortfolioGreeks()

        for pos in self.positions.values():
            multiplier = pos.quantity  # negative for shorts
            if pos.greeks:
                pg.delta += pos.greeks.delta * multiplier
                pg.gamma += pos.greeks.gamma * multiplier
                pg.theta += pos.greeks.theta * multiplier
                pg.vega += pos.greeks.vega * multiplier
            pg.total_notional += pos.notional
            pg.total_premium += abs(pos.entry_price * 100 * pos.quantity)

        return pg

    def check_portfolio_greek_limits(self) -> list[str]:
        """Check if portfolio Greeks exceed limits.

        Returns:
            List of warning messages (empty = all OK).
        """
        pg = self.compute_portfolio_greeks()
        warnings: list[str] = []

        if abs(pg.delta) > self.limits.max_portfolio_delta:
            warnings.append(
                f"Portfolio |delta| {abs(pg.delta):.1f} exceeds "
                f"limit {self.limits.max_portfolio_delta}"
            )
        if abs(pg.vega) > self.limits.max_portfolio_vega:
            warnings.append(
                f"Portfolio |vega| {abs(pg.vega):.1f} exceeds "
                f"limit {self.limits.max_portfolio_vega}"
            )

        for w in warnings:
            logger.warning("GREEK LIMIT: %s", w)

        return warnings

    # ------------------------------------------------------------------
    # Kill Switches & Circuit Breakers
    # ------------------------------------------------------------------

    def check_kill_switches(
        self,
        account_equity: float,
        daily_pnl: float | None = None,
        weekly_pnl: float | None = None,
    ) -> bool:
        """Check all kill switch conditions.

        Args:
            account_equity: Current account equity.
            daily_pnl: Today's P&L (if known).
            weekly_pnl: This week's P&L (if known).

        Returns:
            True if trading is halted (kill switch triggered).
        """
        if self.kill_state.is_killed:
            return True

        # Update peak equity
        if account_equity > self.kill_state.peak_equity:
            self.kill_state.peak_equity = account_equity
        self.kill_state.current_equity = account_equity

        # Daily loss check
        if daily_pnl is not None:
            self.kill_state.daily_pnl = daily_pnl
            max_daily_loss = account_equity * self.limits.max_daily_loss_pct
            if daily_pnl < -max_daily_loss:
                self.kill_state.activate(
                    f"Daily loss ${daily_pnl:,.2f} exceeds "
                    f"-${max_daily_loss:,.2f} limit"
                )
                return True

        # Weekly loss check
        if weekly_pnl is not None:
            self.kill_state.weekly_pnl = weekly_pnl
            max_weekly_loss = account_equity * self.limits.max_weekly_loss_pct
            if weekly_pnl < -max_weekly_loss:
                self.kill_state.activate(
                    f"Weekly loss ${weekly_pnl:,.2f} exceeds "
                    f"-${max_weekly_loss:,.2f} limit"
                )
                return True

        # Equity drawdown from peak
        if self.kill_state.peak_equity > 0:
            equity_ratio = account_equity / self.kill_state.peak_equity
            if equity_ratio < self.limits.min_account_equity_pct:
                self.kill_state.activate(
                    f"Equity {equity_ratio:.1%} of peak — below "
                    f"{self.limits.min_account_equity_pct:.0%} threshold"
                )
                return True

        # Per-position loss check
        for pos_id, pos in list(self.positions.items()):
            if pos.pnl_pct < -self.limits.max_position_loss_pct:
                logger.warning(
                    "Position %s loss %.0f%% exceeds %.0f%% limit — "
                    "flagged for closure",
                    pos_id,
                    pos.pnl_pct * 100,
                    self.limits.max_position_loss_pct * 100,
                )

        return False

    def check_entry_conditions(
        self,
        current_vix: float | None = None,
    ) -> tuple[bool, str]:
        """Check if market conditions allow new entries.

        Args:
            current_vix: Current VIX level (if available).

        Returns:
            (allowed, reason) tuple.
        """
        if self.kill_state.is_killed:
            return False, f"Kill switch: {self.kill_state.kill_reason}"

        if current_vix is not None and current_vix > self.limits.max_vix_for_entry:
            return False, f"VIX {current_vix:.1f} > {self.limits.max_vix_for_entry} limit"

        return True, "OK"

    # ------------------------------------------------------------------
    # Position Management
    # ------------------------------------------------------------------

    def add_position(self, position: Position) -> None:
        """Register a new position after fill."""
        self.positions[position.symbol] = position
        logger.info(
            "Position added: %s %d × %s @ %.2f",
            "SHORT" if position.quantity < 0 else "LONG",
            abs(position.quantity),
            position.symbol,
            position.entry_price,
        )

    def remove_position(self, symbol: str) -> Position | None:
        """Remove a closed position."""
        pos = self.positions.pop(symbol, None)
        if pos:
            logger.info(
                "Position closed: %s, P&L: $%.2f (%.1f%%)",
                symbol,
                pos.unrealized_pnl,
                pos.pnl_pct * 100,
            )
            self._trade_history.append({
                "symbol": symbol,
                "underlying": pos.underlying,
                "type": pos.option_type.value,
                "quantity": pos.quantity,
                "entry_price": pos.entry_price,
                "exit_price": pos.current_price,
                "pnl": pos.unrealized_pnl,
                "pnl_pct": pos.pnl_pct,
                "closed_at": datetime.now(timezone.utc).isoformat(),
            })
        return pos

    def update_position_prices(
        self,
        prices: dict[str, float],
        greeks: dict[str, Greeks] | None = None,
    ) -> None:
        """Update current prices and Greeks for all positions.

        Args:
            prices: Map of OCC symbol → current mid price.
            greeks: Optional map of OCC symbol → current Greeks.
        """
        for sym, price in prices.items():
            if sym in self.positions:
                self.positions[sym].current_price = price
                if greeks and sym in greeks:
                    self.positions[sym].greeks = greeks[sym]

    def get_positions_to_close(self) -> list[str]:
        """Identify positions that should be closed.

        Reasons to close:
        1. P&L exceeds max loss threshold
        2. DTE < min_dte (approaching expiration)
        3. Profit target hit (>50% of max profit for shorts)

        Returns:
            List of OCC symbols to close.
        """
        to_close: list[str] = []

        for sym, pos in self.positions.items():
            reasons: list[str] = []

            # Max loss exceeded
            if pos.pnl_pct < -self.limits.max_position_loss_pct:
                reasons.append(
                    f"loss {pos.pnl_pct:.0%} > "
                    f"{self.limits.max_position_loss_pct:.0%}"
                )

            # Approaching expiration (for shorts)
            from datetime import date

            try:
                exp_date = date.fromisoformat(pos.expiration)
                dte = (exp_date - date.today()).days
                if dte < 7 and pos.quantity < 0:
                    reasons.append(f"DTE={dte} (gamma risk)")
            except (ValueError, TypeError):
                pass

            # Profit target (close short at 50% of max profit)
            if pos.quantity < 0 and pos.pnl_pct > 0.50:
                reasons.append(
                    f"profit target hit ({pos.pnl_pct:.0%} of max)"
                )

            if reasons:
                logger.info(
                    "Close signal for %s: %s", sym, ", ".join(reasons)
                )
                to_close.append(sym)

        return to_close

    # ------------------------------------------------------------------
    # Analytics
    # ------------------------------------------------------------------

    @property
    def trade_history(self) -> list[dict]:
        """Return trade history for performance analysis."""
        return self._trade_history.copy()

    def portfolio_summary(self, account_equity: float) -> dict:
        """Generate a summary of portfolio state.

        Returns:
            Dict with key portfolio metrics.
        """
        pg = self.compute_portfolio_greeks()
        total_pnl = sum(p.unrealized_pnl for p in self.positions.values())

        return {
            "n_positions": len(self.positions),
            "total_pnl": total_pnl,
            "total_pnl_pct": total_pnl / account_equity if account_equity else 0,
            "net_delta": pg.delta,
            "net_gamma": pg.gamma,
            "net_theta": pg.theta,
            "net_vega": pg.vega,
            "total_notional": pg.total_notional,
            "notional_pct": pg.total_notional / account_equity if account_equity else 0,
            "total_premium": pg.total_premium,
            "kill_switch": self.kill_state.is_killed,
            "kill_reason": self.kill_state.kill_reason,
        }
