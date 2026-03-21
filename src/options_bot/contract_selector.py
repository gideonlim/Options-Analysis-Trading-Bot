"""Contract Selector: find optimal option contracts from a chain.

Given a trade signal (strategy, target delta, target DTE), scans the
options chain and selects the best contracts for execution. Handles:
- Short put selection (OTM put by delta)
- Credit spread leg selection (short + long legs)
- Iron condor construction (put spread + call spread)
- Liquidity filtering (bid-ask spread, volume, open interest)
- Strike selection by delta target with nearest-neighbor matching

Phase 5 of the Options Bot implementation.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import date, datetime

import numpy as np

from options_bot.models import (
    Greeks,
    OptionContract,
    OptionsChain,
    OptionType,
)
from options_bot.signal_engine import Strategy, TradeSignal

logger = logging.getLogger(__name__)


# =====================================================================
# Data Structures
# =====================================================================

@dataclass
class ContractSelection:
    """Result of contract selection for a strategy."""
    strategy: Strategy = Strategy.NO_TRADE
    symbol: str = ""
    contracts: list[OptionContract] = field(default_factory=list)
    short_leg: OptionContract | None = None
    long_leg: OptionContract | None = None
    # For iron condors: put side + call side
    put_short: OptionContract | None = None
    put_long: OptionContract | None = None
    call_short: OptionContract | None = None
    call_long: OptionContract | None = None
    # Metrics
    net_credit: float = 0.0  # Expected credit per spread
    max_loss: float = 0.0  # Max loss per spread
    credit_to_width: float = 0.0  # Credit / spread width
    expected_pop: float = 0.0  # Probability of profit estimate
    reason: str = ""  # Why this selection

    @property
    def is_valid(self) -> bool:
        """Whether a valid selection was made."""
        if self.strategy == Strategy.SHORT_PUT:
            return self.short_leg is not None
        if self.strategy in (Strategy.PUT_CREDIT_SPREAD, Strategy.CALL_CREDIT_SPREAD):
            return self.short_leg is not None and self.long_leg is not None
        if self.strategy == Strategy.IRON_CONDOR:
            return all([
                self.put_short, self.put_long,
                self.call_short, self.call_long,
            ])
        return False


# =====================================================================
# Liquidity Filters
# =====================================================================

@dataclass(slots=True)
class LiquidityFilter:
    """Minimum liquidity requirements for a contract."""
    min_bid: float = 0.05  # Min bid price
    max_spread_pct: float = 0.20  # Max bid-ask spread as % of mid
    min_volume: int = 0  # Min daily volume (0 = disabled)
    min_open_interest: int = 10  # Min open interest


def passes_liquidity(
    contract: OptionContract,
    filt: LiquidityFilter,
) -> bool:
    """Check if a contract passes liquidity filters."""
    if (contract.bid or 0) < filt.min_bid:
        return False
    spread_pct = contract.spread_pct
    if spread_pct is not None and spread_pct > filt.max_spread_pct:
        return False
    if filt.min_volume > 0 and (contract.volume or 0) < filt.min_volume:
        return False
    if filt.min_open_interest > 0 and (contract.open_interest or 0) < filt.min_open_interest:
        return False
    return True


# =====================================================================
# Contract Selector
# =====================================================================

class ContractSelector:
    """Select optimal contracts from an options chain.

    Given a TradeSignal, scans the chain for contracts that match
    the recommended strategy parameters (delta, DTE) while meeting
    liquidity requirements.

    Usage:
        selector = ContractSelector()
        selection = selector.select(signal, chain, spot)
    """

    # Spread width targets (as % of underlying)
    SPREAD_WIDTH_PCT = 0.05  # 5% wide spreads
    IC_WING_WIDTH_PCT = 0.03  # 3% wings for iron condors

    def __init__(
        self,
        liquidity: LiquidityFilter | None = None,
    ) -> None:
        self._liquidity = liquidity or LiquidityFilter()

    def select(
        self,
        signal: TradeSignal,
        chain: OptionsChain,
        spot: float,
    ) -> ContractSelection:
        """Select the best contracts for a signal's recommended strategy.

        Args:
            signal: Trade signal with strategy recommendation.
            chain: Full options chain for the underlying.
            spot: Current underlying price.

        Returns:
            ContractSelection with chosen contracts.
        """
        if signal.strategy == Strategy.NO_TRADE or not signal.is_actionable:
            return ContractSelection(
                strategy=Strategy.NO_TRADE,
                symbol=signal.symbol,
                reason="Signal not actionable",
            )

        target_dte = signal.target_dte or 30
        target_delta = abs(signal.target_delta) if signal.target_delta else 0.20

        # Filter to contracts in target DTE range
        dte_contracts = chain.by_dte_range(
            min_dte=max(target_dte - 10, 14),
            max_dte=target_dte + 10,
        )

        if not dte_contracts:
            return ContractSelection(
                strategy=signal.strategy,
                symbol=signal.symbol,
                reason=f"No contracts in DTE range {target_dte}±10",
            )

        # Apply liquidity filter
        liquid = [c for c in dte_contracts if passes_liquidity(c, self._liquidity)]
        if not liquid:
            # Relax filter: try wider spread tolerance
            relaxed = LiquidityFilter(
                min_bid=0.01,
                max_spread_pct=0.40,
                min_open_interest=1,
            )
            liquid = [c for c in dte_contracts if passes_liquidity(c, relaxed)]
            if not liquid:
                return ContractSelection(
                    strategy=signal.strategy,
                    symbol=signal.symbol,
                    reason="No contracts pass liquidity filter",
                )

        # Dispatch to strategy-specific selector
        if signal.strategy == Strategy.SHORT_PUT:
            return self._select_short_put(signal, liquid, spot, target_delta)
        elif signal.strategy == Strategy.PUT_CREDIT_SPREAD:
            return self._select_put_credit_spread(signal, liquid, spot, target_delta)
        elif signal.strategy == Strategy.CALL_CREDIT_SPREAD:
            return self._select_call_credit_spread(signal, liquid, spot, target_delta)
        elif signal.strategy == Strategy.IRON_CONDOR:
            return self._select_iron_condor(signal, liquid, spot, target_delta)
        elif signal.strategy == Strategy.SHORT_STRANGLE:
            return self._select_short_strangle(signal, liquid, spot, target_delta)
        else:
            return ContractSelection(
                strategy=signal.strategy,
                symbol=signal.symbol,
                reason=f"Strategy {signal.strategy.value} not yet implemented",
            )

    # ------------------------------------------------------------------
    # Strategy selectors
    # ------------------------------------------------------------------

    def _select_short_put(
        self,
        signal: TradeSignal,
        contracts: list[OptionContract],
        spot: float,
        target_delta: float,
    ) -> ContractSelection:
        """Select an OTM put for a short put strategy."""
        puts = [
            c for c in contracts
            if c.option_type == OptionType.PUT and c.strike < spot
        ]
        if not puts:
            return ContractSelection(
                strategy=Strategy.SHORT_PUT,
                symbol=signal.symbol,
                reason="No OTM puts available",
            )

        best = self._find_by_delta(puts, target_delta)
        mid = best.mid_price or 0
        pop = 1.0 - target_delta  # Rough PoP estimate

        return ContractSelection(
            strategy=Strategy.SHORT_PUT,
            symbol=signal.symbol,
            short_leg=best,
            contracts=[best],
            net_credit=mid * 100,
            max_loss=(best.strike * 100) - (mid * 100),
            expected_pop=pop,
            reason=f"Short put: {best.strike} strike, delta≈{target_delta:.2f}",
        )

    def _select_put_credit_spread(
        self,
        signal: TradeSignal,
        contracts: list[OptionContract],
        spot: float,
        target_delta: float,
    ) -> ContractSelection:
        """Select a put credit spread (bull put spread)."""
        puts = sorted(
            [c for c in contracts if c.option_type == OptionType.PUT and c.strike < spot],
            key=lambda c: c.strike,
            reverse=True,  # Highest strike first
        )
        if len(puts) < 2:
            return ContractSelection(
                strategy=Strategy.PUT_CREDIT_SPREAD,
                symbol=signal.symbol,
                reason="Need at least 2 OTM puts for spread",
            )

        # Short leg: closest to target delta
        short = self._find_by_delta(puts, target_delta)

        # Long leg: lower strike for protection
        width_target = spot * self.SPREAD_WIDTH_PCT
        long_candidates = [
            c for c in puts
            if c.strike < short.strike
            and abs(short.strike - c.strike - width_target) < width_target * 0.5
        ]

        if not long_candidates:
            # Just pick the next lower strike
            lower = [c for c in puts if c.strike < short.strike]
            if not lower:
                return ContractSelection(
                    strategy=Strategy.PUT_CREDIT_SPREAD,
                    symbol=signal.symbol,
                    reason="No lower strike available for long leg",
                )
            long = lower[0]  # Highest of the lower strikes
        else:
            long = min(long_candidates, key=lambda c: abs(short.strike - c.strike - width_target))

        short_mid = short.mid_price or 0
        long_mid = long.mid_price or 0
        width = short.strike - long.strike
        credit = short_mid - long_mid

        return ContractSelection(
            strategy=Strategy.PUT_CREDIT_SPREAD,
            symbol=signal.symbol,
            short_leg=short,
            long_leg=long,
            contracts=[short, long],
            net_credit=credit * 100,
            max_loss=(width - credit) * 100,
            credit_to_width=credit / width if width > 0 else 0,
            expected_pop=1.0 - target_delta,
            reason=f"Put spread: {short.strike}/{long.strike} (${credit:.2f} credit, ${width:.0f} wide)",
        )

    def _select_call_credit_spread(
        self,
        signal: TradeSignal,
        contracts: list[OptionContract],
        spot: float,
        target_delta: float,
    ) -> ContractSelection:
        """Select a call credit spread (bear call spread)."""
        calls = sorted(
            [c for c in contracts if c.option_type == OptionType.CALL and c.strike > spot],
            key=lambda c: c.strike,
        )
        if len(calls) < 2:
            return ContractSelection(
                strategy=Strategy.CALL_CREDIT_SPREAD,
                symbol=signal.symbol,
                reason="Need at least 2 OTM calls for spread",
            )

        short = self._find_by_delta(calls, target_delta)

        width_target = spot * self.SPREAD_WIDTH_PCT
        long_candidates = [
            c for c in calls
            if c.strike > short.strike
            and abs(c.strike - short.strike - width_target) < width_target * 0.5
        ]

        if not long_candidates:
            higher = [c for c in calls if c.strike > short.strike]
            if not higher:
                return ContractSelection(
                    strategy=Strategy.CALL_CREDIT_SPREAD,
                    symbol=signal.symbol,
                    reason="No higher strike for long leg",
                )
            long = higher[0]
        else:
            long = min(long_candidates, key=lambda c: abs(c.strike - short.strike - width_target))

        short_mid = short.mid_price or 0
        long_mid = long.mid_price or 0
        width = long.strike - short.strike
        credit = short_mid - long_mid

        return ContractSelection(
            strategy=Strategy.CALL_CREDIT_SPREAD,
            symbol=signal.symbol,
            short_leg=short,
            long_leg=long,
            contracts=[short, long],
            net_credit=credit * 100,
            max_loss=(width - credit) * 100,
            credit_to_width=credit / width if width > 0 else 0,
            expected_pop=1.0 - target_delta,
            reason=f"Call spread: {short.strike}/{long.strike} (${credit:.2f} credit, ${width:.0f} wide)",
        )

    def _select_iron_condor(
        self,
        signal: TradeSignal,
        contracts: list[OptionContract],
        spot: float,
        target_delta: float,
    ) -> ContractSelection:
        """Select an iron condor (put spread + call spread)."""
        put_sel = self._select_put_credit_spread(signal, contracts, spot, target_delta)
        call_signal = TradeSignal(
            symbol=signal.symbol,
            timestamp=signal.timestamp,
            composite_score=signal.composite_score,
            strategy=Strategy.CALL_CREDIT_SPREAD,
            target_delta=signal.target_delta,
            target_dte=signal.target_dte,
        )
        call_sel = self._select_call_credit_spread(call_signal, contracts, spot, target_delta)

        if not put_sel.is_valid or not call_sel.is_valid:
            return ContractSelection(
                strategy=Strategy.IRON_CONDOR,
                symbol=signal.symbol,
                reason=f"Could not build IC: put_side={put_sel.reason}, call_side={call_sel.reason}",
            )

        total_credit = put_sel.net_credit + call_sel.net_credit
        max_loss = max(put_sel.max_loss, call_sel.max_loss) - min(put_sel.net_credit, call_sel.net_credit)

        return ContractSelection(
            strategy=Strategy.IRON_CONDOR,
            symbol=signal.symbol,
            put_short=put_sel.short_leg,
            put_long=put_sel.long_leg,
            call_short=call_sel.short_leg,
            call_long=call_sel.long_leg,
            short_leg=put_sel.short_leg,  # Primary short for reference
            long_leg=put_sel.long_leg,
            contracts=[
                c for c in [
                    put_sel.short_leg, put_sel.long_leg,
                    call_sel.short_leg, call_sel.long_leg,
                ] if c is not None
            ],
            net_credit=total_credit,
            max_loss=max_loss,
            credit_to_width=(
                total_credit / (put_sel.max_loss + put_sel.net_credit)
                if put_sel.max_loss + put_sel.net_credit > 0 else 0
            ),
            expected_pop=(1.0 - 2 * target_delta),
            reason=f"Iron condor: {put_sel.reason} + {call_sel.reason}",
        )

    def _select_short_strangle(
        self,
        signal: TradeSignal,
        contracts: list[OptionContract],
        spot: float,
        target_delta: float,
    ) -> ContractSelection:
        """Select a short strangle (naked put + naked call)."""
        puts = [c for c in contracts if c.option_type == OptionType.PUT and c.strike < spot]
        calls = [c for c in contracts if c.option_type == OptionType.CALL and c.strike > spot]

        if not puts or not calls:
            return ContractSelection(
                strategy=Strategy.SHORT_STRANGLE,
                symbol=signal.symbol,
                reason="Need OTM puts and calls for strangle",
            )

        short_put = self._find_by_delta(puts, target_delta)
        short_call = self._find_by_delta(calls, target_delta)

        put_mid = short_put.mid_price or 0
        call_mid = short_call.mid_price or 0
        total_credit = (put_mid + call_mid) * 100

        return ContractSelection(
            strategy=Strategy.SHORT_STRANGLE,
            symbol=signal.symbol,
            short_leg=short_put,  # Primary reference
            contracts=[short_put, short_call],
            net_credit=total_credit,
            max_loss=float("inf"),  # Undefined for naked
            expected_pop=1.0 - 2 * target_delta,
            reason=f"Strangle: {short_put.strike}P / {short_call.strike}C",
        )

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _find_by_delta(
        contracts: list[OptionContract],
        target_delta: float,
    ) -> OptionContract:
        """Find the contract closest to a target |delta|.

        Falls back to strike-based selection if no Greeks available.
        """
        # Try delta-based first
        with_delta = [
            c for c in contracts
            if c.greeks and c.greeks.delta is not None
        ]
        if with_delta:
            return min(
                with_delta,
                key=lambda c: abs(abs(c.greeks.delta) - target_delta),
            )

        # Fallback: approximate delta from moneyness
        # For puts: delta ≈ -N(d1), so OTM put at target_delta
        # means strike ≈ spot × (1 - target_delta)
        # Sort by strike and pick the one at ~target_delta distance
        return contracts[len(contracts) // 3]  # Roughly 30-delta
