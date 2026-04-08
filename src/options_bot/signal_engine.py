"""Signal Engine: generate trade signals from vol analysis and regime.

Combines IV extraction, GARCH forecasting, and regime detection into
actionable trade signals for premium selling strategies. Each signal
includes a composite score and recommended strategy.

Signal Components:
    1. VRP Signal: IV > forecasted RV → premium is rich
    2. IV Rank Signal: IVR > threshold → vol is elevated vs history
    3. Regime Signal: regime-appropriate position sizing
    4. Term Structure Signal: contango/backwardation in IV
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum

import numpy as np
import pandas as pd

from options_bot.alt_data import (
    AlternativeDataEngine,
    AltDataSnapshot,
    score_earnings_event,
    score_market_vrp,
    score_put_call_ratio,
    score_sector_strength,
    score_vix_term_structure,
    score_yield_curve,
)
from options_bot.config import AppConfig
from options_bot.data_engine import DataEngine
from options_bot.garch import GARCHResult, fit_garch, forecast_vol_annual
from options_bot.iv_engine import IVEngine
from options_bot.models import (
    OptionsChain,
    OptionType,
    Regime,
    VolatilitySnapshot,
)
from options_bot.regime import RegimeDetector, RegimeState
from options_bot.volatility_engine import (
    compute_volatility_snapshot,
    iv_rank,
    iv_percentile,
)

logger = logging.getLogger(__name__)


class Strategy(str, Enum):
    """Recommended premium selling strategy."""

    SHORT_PUT = "short_put"
    SHORT_CALL = "short_call"
    SHORT_STRANGLE = "short_strangle"
    IRON_CONDOR = "iron_condor"
    PUT_CREDIT_SPREAD = "put_credit_spread"
    CALL_CREDIT_SPREAD = "call_credit_spread"
    NO_TRADE = "no_trade"


@dataclass(slots=True)
class TradeSignal:
    """A scored trade signal for a single underlying."""

    symbol: str
    timestamp: datetime

    # Component scores (0-100 each)
    vrp_score: float = 0.0
    iv_rank_score: float = 0.0
    regime_score: float = 0.0
    term_structure_score: float = 0.0

    # Alternative data scores — tier 1 (0-100 each)
    vix_term_score: float = 0.0
    put_call_score: float = 0.0
    sector_strength_score: float = 0.0

    # Alternative data scores — tier 2 (0-100 each)
    earnings_score: float = 0.0
    yield_curve_score: float = 0.0
    market_vrp_score: float = 0.0

    # Composite score (0-100, weighted combination)
    composite_score: float = 0.0

    # Underlying data
    atm_iv: float = 0.0
    garch_forecast_rv: float = 0.0
    vrp: float = 0.0  # IV - forecasted RV
    iv_rank_value: float = 0.0
    iv_percentile_value: float = 0.0
    regime: Regime = Regime.BULL
    regime_confidence: float = 0.0

    # Alternative data values
    vix_vix3m_ratio: float = 1.0
    put_call_ratio: float = 0.0
    sector_rank: int = 0
    earnings_event: bool = False
    yield_curve_slope: float = 0.0
    market_vrp_value: float = 0.0

    # Recommendation
    strategy: Strategy = Strategy.NO_TRADE
    target_delta: float = 0.0
    target_dte: int = 30
    position_size_pct: float = 0.0  # % of account

    @property
    def is_actionable(self) -> bool:
        """Signal is strong enough to trade."""
        return self.composite_score >= 60.0

    @property
    def signal_strength(self) -> str:
        """Human-readable signal strength."""
        if self.composite_score >= 80:
            return "STRONG"
        if self.composite_score >= 60:
            return "MODERATE"
        if self.composite_score >= 40:
            return "WEAK"
        return "NO_SIGNAL"


class SignalEngine:
    """Generate and score trade signals.

    Orchestrates IV extraction, GARCH forecasting, and regime detection
    to produce composite trade signals for premium selling.

    Usage:
        signal_engine = SignalEngine(config, data_engine)
        signals = signal_engine.generate_signals()
    """

    # Scoring weights — 10 components (sum to 1.00)
    #
    # Core signals (~55%) — per-symbol vol analysis
    VRP_WEIGHT = 0.20          # Individual VRP (IV - GARCH RV)
    IVR_WEIGHT = 0.17          # IV Rank
    REGIME_WEIGHT = 0.13       # HMM regime detection
    TERM_WEIGHT = 0.05         # Per-symbol IV term structure
    #
    # Market-wide signals (~30%) — rising tide lifts all boats
    MARKET_VRP_WEIGHT = 0.13   # SPY IV vs RV (the "tide")
    VIX_TERM_WEIGHT = 0.08     # VIX term structure shape
    PUT_CALL_WEIGHT = 0.06     # Contrarian sentiment
    YIELD_CURVE_WEIGHT = 0.04  # Macro regime from Treasuries
    #
    # Per-symbol modifiers (~15%) — tiebreakers & risk filters
    EARNINGS_WEIGHT = 0.06     # Earnings event detection (inverse)
    SECTOR_WEIGHT = 0.08       # Sector relative strength

    # Thresholds
    MIN_IVR_FOR_TRADE = 30.0   # IV Rank must be above this
    MIN_VRP_FOR_TRADE = 0.02   # VRP must be > 2% to sell premium
    CRISIS_POSITION_SCALE = 0.3  # Scale down in crisis regime

    def __init__(
        self,
        config: AppConfig,
        data_engine: DataEngine,
        alt_data_engine: AlternativeDataEngine | None = None,
    ) -> None:
        self._config = config
        self._data = data_engine
        self._iv_engine = IVEngine(config)
        self._regime_detector = RegimeDetector()
        self._garch_cache: dict[str, GARCHResult] = {}
        self._alt_data = alt_data_engine or AlternativeDataEngine(
            config, data_engine
        )

    def generate_signals(
        self,
        symbols: list[str] | None = None,
    ) -> dict[str, TradeSignal]:
        """Generate trade signals for all watchlist symbols.

        Args:
            symbols: Override symbols (default: config watchlist).

        Returns:
            Dict mapping symbol -> TradeSignal.
        """
        symbols = symbols or self._config.trading.symbols
        signals: dict[str, TradeSignal] = {}

        for symbol in symbols:
            try:
                signal = self._generate_single(symbol)
                signals[symbol] = signal
            except Exception as exc:
                logger.error(
                    "Failed to generate signal for %s: %s", symbol, exc
                )

        # Rank signals by composite score
        ranked = sorted(
            signals.items(),
            key=lambda x: x[1].composite_score,
            reverse=True,
        )

        logger.info(
            "Generated %d signals. Top: %s",
            len(signals),
            ", ".join(
                f"{s}={sig.composite_score:.0f}"
                for s, sig in ranked[:5]
            ),
        )

        return signals

    def _generate_single(self, symbol: str) -> TradeSignal:
        """Generate a trade signal for a single symbol."""
        now = datetime.now(timezone.utc)
        r = self._config.trading.risk_free_rate

        # 1. Fetch price data
        df = self._data.get_price_dataframe(symbol, lookback_days=500)
        returns = df["log_return"]
        spot = float(df["close"].iloc[-1])

        # 2. Fetch and enrich options chain
        chain = self._data.get_options_chain(symbol, min_dte=20, max_dte=60)
        chain = self._iv_engine.enrich_chain_with_snapshots(chain)

        # 3. Extract ATM IV
        atm_iv = self._iv_engine.get_atm_iv(
            chain, spot, target_dte=30, risk_free_rate=r
        )

        # 4. GARCH forecast
        garch_result = self._fit_or_get_garch(symbol, returns)
        garch_rv = forecast_vol_annual(garch_result, returns, horizon=22)

        # 5. VRP
        vrp = atm_iv - garch_rv if atm_iv > 0 else 0.0

        # 6. IV Rank / Percentile (using historical RV as proxy if no IV history)
        rv_history = (
            returns.rolling(20).std() * np.sqrt(252)
        ).dropna()
        ivr = iv_rank(atm_iv, rv_history) if atm_iv > 0 else 50.0
        ivp = iv_percentile(atm_iv, rv_history) if atm_iv > 0 else 50.0

        # 7. Regime detection
        regime_state = self._detect_regime(symbol, df)

        # 8. Score each component (original signals)
        vrp_score = self._score_vrp(vrp, garch_rv)
        ivr_score = self._score_iv_rank(ivr)
        regime_score = self._score_regime(regime_state)
        term_score = self._score_term_structure(chain, spot, r)

        # 9. Alternative data signals (tier 1 + tier 2)
        alt_snapshot = self._alt_data.get_snapshot(symbol)
        vix_term_score = score_vix_term_structure(alt_snapshot.vix_term)
        pc_score = score_put_call_ratio(alt_snapshot.put_call)
        sector_score = score_sector_strength(alt_snapshot.sector)
        earn_score = score_earnings_event(alt_snapshot.earnings)
        yc_score = score_yield_curve(alt_snapshot.yield_curve)
        mvrp_score = score_market_vrp(alt_snapshot.market_vrp)

        # 10. Composite score (10 weighted components)
        composite = (
            self.VRP_WEIGHT * vrp_score
            + self.IVR_WEIGHT * ivr_score
            + self.REGIME_WEIGHT * regime_score
            + self.TERM_WEIGHT * term_score
            + self.EARNINGS_WEIGHT * earn_score
            + self.MARKET_VRP_WEIGHT * mvrp_score
            + self.VIX_TERM_WEIGHT * vix_term_score
            + self.PUT_CALL_WEIGHT * pc_score
            + self.YIELD_CURVE_WEIGHT * yc_score
            + self.SECTOR_WEIGHT * sector_score
        )

        # 11. Strategy recommendation
        strategy, target_delta, target_dte = self._recommend_strategy(
            composite, vrp, ivr, regime_state
        )

        # 12. Position sizing (earnings event scales down further)
        position_pct = self._position_size(
            composite, regime_state, self._config.trading.max_position_pct
        )
        if alt_snapshot.earnings.is_event_detected:
            # Scale down position size when earnings are imminent
            position_pct *= 0.3

        signal = TradeSignal(
            symbol=symbol,
            timestamp=now,
            vrp_score=vrp_score,
            iv_rank_score=ivr_score,
            regime_score=regime_score,
            term_structure_score=term_score,
            vix_term_score=vix_term_score,
            put_call_score=pc_score,
            sector_strength_score=sector_score,
            earnings_score=earn_score,
            yield_curve_score=yc_score,
            market_vrp_score=mvrp_score,
            composite_score=composite,
            atm_iv=atm_iv,
            garch_forecast_rv=garch_rv,
            vrp=vrp,
            iv_rank_value=ivr,
            iv_percentile_value=ivp,
            regime=regime_state.regime,
            regime_confidence=regime_state.confidence,
            vix_vix3m_ratio=alt_snapshot.vix_term.ratio_vix_vix3m,
            put_call_ratio=alt_snapshot.put_call.equity_pc_ratio,
            sector_rank=alt_snapshot.sector.rank,
            earnings_event=alt_snapshot.earnings.is_event_detected,
            yield_curve_slope=alt_snapshot.yield_curve.slope_tlt_shy,
            market_vrp_value=alt_snapshot.market_vrp.market_vrp,
            strategy=strategy,
            target_delta=target_delta,
            target_dte=target_dte,
            position_size_pct=position_pct,
        )

        logger.info(
            "%s signal: composite=%.0f (%s), IV=%.1f%%, "
            "VRP=%.1f%%, IVR=%.0f, regime=%s, "
            "mktVRP=%.1f%%, earn=%s, YC=%s, strategy=%s",
            symbol,
            composite,
            signal.signal_strength,
            atm_iv * 100,
            vrp * 100,
            ivr,
            regime_state.regime.value,
            alt_snapshot.market_vrp.market_vrp * 100,
            alt_snapshot.earnings.event_risk_label,
            alt_snapshot.yield_curve.macro_regime,
            strategy.value,
        )

        return signal

    # ------------------------------------------------------------------
    # Component scoring (each returns 0-100)
    # ------------------------------------------------------------------

    @staticmethod
    def _score_vrp(vrp: float, garch_rv: float) -> float:
        """Score VRP: higher positive VRP = more premium to harvest.

        Maps VRP/RV ratio to 0-100 score.
        VRP < 0 → 0, VRP/RV > 0.5 → 100.
        """
        if vrp <= 0 or garch_rv <= 0:
            return 0.0

        # VRP as fraction of forecasted RV
        vrp_ratio = vrp / garch_rv
        # Linear map: 0→0, 0.5→100
        score = min(vrp_ratio / 0.5 * 100.0, 100.0)
        return max(score, 0.0)

    @staticmethod
    def _score_iv_rank(ivr: float) -> float:
        """Score IV Rank: higher = more elevated vol.

        IVR < 20 → 0 (vol too cheap to sell)
        IVR = 50 → 50
        IVR > 80 → 100 (vol very rich)
        """
        if ivr < 20:
            return 0.0
        # Linear map: 20→0, 80→100
        score = (ivr - 20) / 60.0 * 100.0
        return min(max(score, 0.0), 100.0)

    @staticmethod
    def _score_regime(regime_state: RegimeState) -> float:
        """Score regime for premium selling suitability.

        Bull: 80-100 (stable, good for selling)
        Correction: 40-60 (caution, but vol expansion helps premiums)
        Crisis: 0-30 (dangerous for naked selling, spreads only)
        """
        regime = regime_state.regime
        conf = regime_state.confidence

        base_scores = {
            Regime.BULL: 90.0,
            Regime.CORRECTION: 50.0,
            Regime.CRISIS: 15.0,
        }

        base = base_scores.get(regime, 50.0)
        # Scale by confidence
        return base * conf + 50.0 * (1 - conf)

    @staticmethod
    def _score_term_structure(
        chain: OptionsChain,
        spot: float,
        risk_free_rate: float,
    ) -> float:
        """Score IV term structure (contango favors calendar spreads).

        Contango (front < back) → 70-100 (normal, good for selling front)
        Flat → 50
        Backwardation (front > back) → 0-30 (market stress)
        """
        exps = chain.expirations
        if len(exps) < 2:
            return 50.0  # No term structure data

        # Get average IV for nearest and furthest expirations
        front_contracts = chain.by_expiration(exps[0])
        back_contracts = chain.by_expiration(exps[-1])

        def avg_iv(contracts: list) -> float:
            ivs = [
                c.implied_volatility
                for c in contracts
                if c.implied_volatility > 0.01
                and abs(c.strike - spot) / spot < 0.05  # Near ATM
            ]
            return float(np.mean(ivs)) if ivs else 0.0

        front_iv = avg_iv(front_contracts)
        back_iv = avg_iv(back_contracts)

        if front_iv <= 0 or back_iv <= 0:
            return 50.0

        # Contango ratio: back/front (> 1 = contango)
        ratio = back_iv / front_iv

        if ratio > 1.0:
            # Contango — map 1.0→70, 1.2→100
            score = 70.0 + (ratio - 1.0) / 0.2 * 30.0
        else:
            # Backwardation — map 1.0→70, 0.8→0
            score = 70.0 - (1.0 - ratio) / 0.2 * 70.0

        return min(max(score, 0.0), 100.0)

    # ------------------------------------------------------------------
    # Strategy recommendation
    # ------------------------------------------------------------------

    def _recommend_strategy(
        self,
        composite: float,
        vrp: float,
        ivr: float,
        regime_state: RegimeState,
    ) -> tuple[Strategy, float, int]:
        """Recommend a strategy based on signal components.

        Returns:
            (strategy, target_delta, target_dte)
        """
        regime = regime_state.regime

        # No trade if score too low
        if composite < 40:
            return Strategy.NO_TRADE, 0.0, 0

        if composite < 60:
            # Weak signal — only defined-risk strategies
            if regime == Regime.CRISIS:
                return Strategy.NO_TRADE, 0.0, 0
            return Strategy.PUT_CREDIT_SPREAD, 0.20, 30

        # Moderate to strong signal
        defined_risk = self._config.trading.defined_risk_only

        if regime == Regime.BULL:
            if ivr > 60:
                # High IV in bull → iron condor (or strangle if naked allowed)
                if defined_risk:
                    return Strategy.IRON_CONDOR, 0.16, 45
                return Strategy.SHORT_STRANGLE, 0.16, 45
            # Normal IV in bull → put credit spread (or naked put if allowed)
            if defined_risk:
                return Strategy.PUT_CREDIT_SPREAD, 0.20, 30
            return Strategy.SHORT_PUT, 0.20, 30

        if regime == Regime.CORRECTION:
            # Correction → defined risk only
            if vrp > 0.05:
                return Strategy.IRON_CONDOR, 0.16, 30
            return Strategy.PUT_CREDIT_SPREAD, 0.20, 30

        # Crisis regime — very conservative
        if composite >= 80 and vrp > 0.08:
            # Extreme VRP in crisis can be profitable (careful)
            return Strategy.PUT_CREDIT_SPREAD, 0.10, 45
        return Strategy.NO_TRADE, 0.0, 0

    # ------------------------------------------------------------------
    # Position sizing
    # ------------------------------------------------------------------

    def _position_size(
        self,
        composite: float,
        regime_state: RegimeState,
        max_pct: float,
    ) -> float:
        """Compute position size as % of account.

        Scales with signal strength and adjusts for regime risk.
        """
        if composite < 40:
            return 0.0

        # Base size proportional to score
        base = max_pct * (composite / 100.0)

        # Regime scaling
        regime_scale = {
            Regime.BULL: 1.0,
            Regime.CORRECTION: 0.6,
            Regime.CRISIS: self.CRISIS_POSITION_SCALE,
        }
        scale = regime_scale.get(regime_state.regime, 0.5)

        return min(base * scale, max_pct)

    # ------------------------------------------------------------------
    # GARCH caching
    # ------------------------------------------------------------------

    def _fit_or_get_garch(
        self, symbol: str, returns: pd.Series
    ) -> GARCHResult:
        """Fit GARCH if not cached, otherwise return cached result."""
        if symbol in self._garch_cache:
            return self._garch_cache[symbol]

        result = fit_garch(returns.values, model="gjr_garch")
        self._garch_cache[symbol] = result
        return result

    # ------------------------------------------------------------------
    # Regime detection
    # ------------------------------------------------------------------

    def _detect_regime(
        self, symbol: str, df: pd.DataFrame
    ) -> RegimeState:
        """Fit HMM if needed and detect current regime."""
        if not self._regime_detector.is_fitted:
            self._regime_detector.fit(df)
        return self._regime_detector.detect(df)
