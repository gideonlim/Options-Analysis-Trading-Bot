"""Alternative Data Engine: market-wide and sector-level signals.

Fetches supplementary signals that improve composite scoring beyond
single-underlying IV/RV analysis.  All data sourced from free Alpaca
price + options data — no extra API keys required.

Signal Components (Tier 1 — high impact, easy):
    1. VIX Term Structure — VIX / VIX3M ratio detects fear vs complacency.
    2. Put/Call Ratio — equity-only P/C from options volume.
    3. Sector Relative Strength — sector ETF rotation vs SPY.

Signal Components (Tier 2 — medium effort, strong edge):
    4. Earnings Event Detection — IV term kink flags upcoming binary events.
    5. Yield Curve Slope — Treasury ETF spread for macro regime context.
    6. Market-Wide VRP — SPY IV vs RV as a market-level risk premium gauge.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Any

import numpy as np
import pandas as pd

from options_bot.config import AppConfig
from options_bot.data_engine import DataEngine

logger = logging.getLogger(__name__)


# =====================================================================
# Data Models
# =====================================================================

@dataclass(slots=True)
class VIXTermStructure:
    """VIX term structure snapshot."""

    vix: float = 0.0           # VIX (30-day)
    vix9d: float = 0.0         # VIX 9-day
    vix3m: float = 0.0         # VIX 3-month
    vix6m: float = 0.0         # VIX 6-month
    ratio_vix_vix3m: float = 1.0   # VIX / VIX3M (>1 = backwardation)
    ratio_vix9d_vix: float = 1.0   # VIX9D / VIX (>1 = front fear spike)
    contango_slope: float = 0.0    # Normalized slope across curve
    timestamp: datetime = field(
        default_factory=lambda: datetime.now(timezone.utc)
    )

    @property
    def is_backwardation(self) -> bool:
        """True when near-term vol > longer-term vol (stress signal)."""
        return self.ratio_vix_vix3m > 1.0

    @property
    def regime_hint(self) -> str:
        """Quick regime label from term structure shape."""
        if self.ratio_vix_vix3m > 1.10:
            return "ACUTE_FEAR"
        if self.ratio_vix_vix3m > 1.0:
            return "ELEVATED"
        if self.ratio_vix_vix3m < 0.85:
            return "COMPLACENT"
        return "NORMAL"


@dataclass(slots=True)
class PutCallData:
    """Put/Call ratio data."""

    equity_pc_ratio: float = 0.0      # Equity-only P/C
    total_pc_ratio: float = 0.0       # Total (equity + index) P/C
    pc_5d_avg: float = 0.0            # 5-day moving average
    pc_10d_avg: float = 0.0           # 10-day moving average
    pc_percentile_20d: float = 50.0   # Percentile rank in 20-day window
    timestamp: datetime = field(
        default_factory=lambda: datetime.now(timezone.utc)
    )

    @property
    def sentiment(self) -> str:
        """Contrarian sentiment label."""
        if self.equity_pc_ratio > 1.0:
            return "FEARFUL"      # Contrarian bullish
        if self.equity_pc_ratio > 0.8:
            return "CAUTIOUS"
        if self.equity_pc_ratio < 0.6:
            return "EUPHORIC"     # Contrarian bearish
        return "NEUTRAL"


@dataclass(slots=True)
class SectorStrength:
    """Relative strength for a sector ETF vs SPY."""

    sector_etf: str = ""
    rs_5d: float = 0.0      # 5-day relative return vs SPY
    rs_20d: float = 0.0     # 20-day relative return vs SPY
    rs_60d: float = 0.0     # 60-day relative return vs SPY
    rs_composite: float = 0.0  # Weighted average of above
    rank: int = 0            # 1 = strongest sector, 11 = weakest
    total_sectors: int = 11
    timestamp: datetime = field(
        default_factory=lambda: datetime.now(timezone.utc)
    )

    @property
    def is_leading(self) -> bool:
        """Sector is in top quartile."""
        return self.rank <= max(1, self.total_sectors // 4)

    @property
    def is_lagging(self) -> bool:
        """Sector is in bottom quartile."""
        return self.rank >= self.total_sectors - max(1, self.total_sectors // 4)


@dataclass(slots=True)
class EarningsEvent:
    """Earnings event detection from options IV term structure.

    Detects upcoming binary events (earnings, FDA, etc.) by looking
    for an IV "kink" — when front-week IV is significantly elevated
    vs the 30-DTE IV.  This indicates the market is pricing a big move.
    """

    is_event_detected: bool = False
    iv_front_week: float = 0.0     # Nearest-expiry ATM IV
    iv_30d: float = 0.0            # ~30-DTE ATM IV
    iv_kink_ratio: float = 1.0     # front / 30d (>1.5 = likely event)
    days_to_nearest_exp: int = 0   # DTE of front expiration
    event_magnitude: float = 0.0   # Expected move as % of stock price
    timestamp: datetime = field(
        default_factory=lambda: datetime.now(timezone.utc)
    )

    @property
    def event_risk_label(self) -> str:
        """Risk label for premium sellers."""
        if not self.is_event_detected:
            return "CLEAR"
        if self.iv_kink_ratio > 2.0:
            return "HIGH_EVENT_RISK"
        if self.iv_kink_ratio > 1.5:
            return "MODERATE_EVENT_RISK"
        return "LOW_EVENT_RISK"


@dataclass(slots=True)
class YieldCurveData:
    """Yield curve slope from Treasury ETF price ratios.

    Uses SHY (1-3yr), IEF (7-10yr), TLT (20+yr) as duration proxies.
    A steepening curve (TLT underperforming SHY) signals risk-on macro.
    An inverting curve (TLT outperforming SHY) signals recession fear.
    """

    shy_return_20d: float = 0.0    # SHY 20-day return
    ief_return_20d: float = 0.0    # IEF 20-day return
    tlt_return_20d: float = 0.0    # TLT 20-day return
    slope_tlt_shy: float = 0.0     # TLT return - SHY return (positive = steepening)
    slope_ief_shy: float = 0.0     # IEF return - SHY return
    slope_20d_change: float = 0.0  # Change in slope vs 20 days ago
    is_inverted: bool = False      # True when long bonds outperform short
    timestamp: datetime = field(
        default_factory=lambda: datetime.now(timezone.utc)
    )

    @property
    def macro_regime(self) -> str:
        """Quick macro regime from curve shape."""
        if self.slope_tlt_shy > 2.0:
            return "STEEPENING"    # Risk-on, growth expectations
        if self.slope_tlt_shy < -2.0:
            return "INVERTING"     # Risk-off, recession fear
        return "FLAT"


@dataclass(slots=True)
class MarketVRP:
    """Market-wide Volatility Risk Premium from SPY.

    The difference between SPY implied vol and SPY realized vol
    represents the aggregate risk premium across the entire market.
    This is the "tide" that lifts or sinks all VRP strategies.
    """

    spy_iv_30d: float = 0.0        # SPY 30-day ATM IV
    spy_rv_30d: float = 0.0        # SPY 30-day realized vol
    spy_rv_10d: float = 0.0        # SPY 10-day realized vol (recent)
    market_vrp: float = 0.0        # IV - RV (positive = premium exists)
    vrp_percentile: float = 50.0   # Percentile rank in 60-day history
    vrp_zscore: float = 0.0        # Z-score of current VRP
    timestamp: datetime = field(
        default_factory=lambda: datetime.now(timezone.utc)
    )

    @property
    def vrp_regime(self) -> str:
        """VRP regime label."""
        if self.market_vrp > 0.08:
            return "RICH"          # Very wide premium — aggressive selling
        if self.market_vrp > 0.03:
            return "NORMAL"        # Standard premium — normal selling
        if self.market_vrp > 0.0:
            return "THIN"          # Narrow premium — be selective
        return "NEGATIVE"          # IV < RV — do NOT sell premium


@dataclass(slots=True)
class AltDataSnapshot:
    """Combined alternative data for a single signal evaluation."""

    # Tier 1 signals
    vix_term: VIXTermStructure = field(default_factory=VIXTermStructure)
    put_call: PutCallData = field(default_factory=PutCallData)
    sector: SectorStrength = field(default_factory=SectorStrength)
    # Tier 2 signals
    earnings: EarningsEvent = field(default_factory=EarningsEvent)
    yield_curve: YieldCurveData = field(default_factory=YieldCurveData)
    market_vrp: MarketVRP = field(default_factory=MarketVRP)


# =====================================================================
# Symbol → Sector Mapping
# =====================================================================

# Maps individual stocks to their SPDR sector ETF
SYMBOL_TO_SECTOR: dict[str, str] = {
    # Technology — XLK
    "AAPL": "XLK", "MSFT": "XLK", "NVDA": "XLK", "AVGO": "XLK",
    "CRM": "XLK", "ORCL": "XLK", "ADBE": "XLK", "INTC": "XLK",
    "AMD": "XLK", "MU": "XLK", "DELL": "XLK", "NET": "XLK",
    "PLTR": "XLK", "SNOW": "XLK", "CRWD": "XLK", "PANW": "XLK",
    "SMCI": "XLK",
    # Communication Services — XLC
    "GOOGL": "XLC", "META": "XLC", "NFLX": "XLC", "DIS": "XLC",
    "T": "XLC", "VZ": "XLC", "CMCSA": "XLC", "TMUS": "XLC",
    "SNAP": "XLC", "ROKU": "XLC",
    # Consumer Discretionary — XLY
    "AMZN": "XLY", "TSLA": "XLY", "HD": "XLY", "NKE": "XLY",
    "SBUX": "XLY", "MCD": "XLY", "TGT": "XLY", "COST": "XLY",
    "ABNB": "XLY", "DKNG": "XLY", "F": "XLY", "GM": "XLY",
    "UBER": "XLY", "RIVN": "XLY",
    # Financials — XLF
    "JPM": "XLF", "BAC": "XLF", "GS": "XLF", "MS": "XLF",
    "WFC": "XLF", "C": "XLF", "V": "XLF", "MA": "XLF",
    "AXP": "XLF", "SCHW": "XLF", "BRK.B": "XLF", "COIN": "XLF",
    "SOFI": "XLF",
    # Healthcare — XLV
    "JNJ": "XLV", "UNH": "XLV", "PFE": "XLV", "ABBV": "XLV",
    "MRK": "XLV", "LLY": "XLV", "BMY": "XLV", "AMGN": "XLV",
    "GILD": "XLV", "CVS": "XLV",
    # Energy — XLE
    "XOM": "XLE", "CVX": "XLE", "COP": "XLE", "SLB": "XLE",
    "OXY": "XLE",
    # Consumer Staples — XLP
    "WMT": "XLP", "KO": "XLP", "PEP": "XLP",
    # Industrials — XLI
    "BA": "XLI", "CAT": "XLI", "GE": "XLI", "UPS": "XLI",
    "DE": "XLI", "HON": "XLI", "RTX": "XLI", "LMT": "XLI",
    # Utilities — XLU (mapped directly via watchlist)
    # Materials — XLB
    "FCX": "XLB", "NEM": "XLB",
    # Real Estate — XLRE
    # Fintech / Payments — use XLF
    "SQ": "XLF", "PYPL": "XLF", "SHOP": "XLY",
}

# All sector ETFs for strength ranking
SECTOR_ETFS = [
    "XLK", "XLF", "XLV", "XLE", "XLY", "XLP",
    "XLI", "XLU", "XLB", "XLRE", "XLC",
]

# VIX products — these are the symbols we fetch for term structure
VIX_SYMBOLS = ["VIXY", "VXX"]  # ETF proxies (VIX index not directly available)
VIX_TERM_SYMBOLS = ["VIX9D", "VIX", "VIX3M", "VIX6M"]

# Treasury ETFs for yield curve slope
TREASURY_ETFS = {
    "short": "SHY",   # 1-3 year Treasury
    "mid": "IEF",     # 7-10 year Treasury
    "long": "TLT",    # 20+ year Treasury
}


# =====================================================================
# Alternative Data Engine
# =====================================================================

class AlternativeDataEngine:
    """Fetch and cache alternative market signals.

    Provides VIX term structure, put/call ratio (derived from
    volume data), and sector relative strength — all sourced from
    Alpaca price data so no extra API keys are needed.

    Usage:
        alt = AlternativeDataEngine(config, data_engine)
        snapshot = alt.get_snapshot("AAPL")
    """

    # Cache TTL — alt data doesn't need tick-level freshness
    _CACHE_TTL = timedelta(minutes=10)

    def __init__(
        self,
        config: AppConfig,
        data_engine: DataEngine,
    ) -> None:
        self._config = config
        self._data = data_engine

        # Tier 1 caches
        self._vix_cache: VIXTermStructure | None = None
        self._vix_cache_time: datetime | None = None
        self._pc_cache: PutCallData | None = None
        self._pc_cache_time: datetime | None = None
        self._sector_cache: dict[str, SectorStrength] = {}
        self._sector_cache_time: datetime | None = None
        self._spy_returns: pd.Series | None = None

        # Tier 2 caches
        self._earnings_cache: dict[str, EarningsEvent] = {}
        self._yield_cache: YieldCurveData | None = None
        self._yield_cache_time: datetime | None = None
        self._mvrp_cache: MarketVRP | None = None
        self._mvrp_cache_time: datetime | None = None

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def get_snapshot(self, symbol: str) -> AltDataSnapshot:
        """Get full alternative data snapshot for a symbol.

        Fetches (or returns cached) all tier-1 and tier-2 signals.
        Market-wide signals (VIX, P/C, yield curve, market VRP) are
        computed once per cycle.  Per-symbol signals (sector, earnings)
        are cached individually.
        """
        vix_term = self._get_vix_term_structure()
        put_call = self._get_put_call_ratio()
        sector = self._get_sector_strength(symbol)
        earnings = self._get_earnings_event(symbol)
        yield_curve = self._get_yield_curve()
        market_vrp = self._get_market_vrp()

        return AltDataSnapshot(
            vix_term=vix_term,
            put_call=put_call,
            sector=sector,
            earnings=earnings,
            yield_curve=yield_curve,
            market_vrp=market_vrp,
        )

    # ------------------------------------------------------------------
    # VIX Term Structure
    # ------------------------------------------------------------------

    def _get_vix_term_structure(self) -> VIXTermStructure:
        """Compute VIX term structure from proxy ETFs and SPY vol.

        Since Alpaca doesn't provide VIX index data directly, we
        approximate using:
        - SPY realized vol at different windows as a proxy term structure
        - VIXY/VXX price levels relative to historical for VIX level proxy
        """
        now = datetime.now(timezone.utc)
        if (
            self._vix_cache is not None
            and self._vix_cache_time is not None
            and (now - self._vix_cache_time) < self._CACHE_TTL
        ):
            return self._vix_cache

        try:
            result = self._compute_vix_term_from_spy()
        except Exception as exc:
            logger.warning("VIX term structure fetch failed: %s", exc)
            result = VIXTermStructure()

        self._vix_cache = result
        self._vix_cache_time = now
        return result

    def _compute_vix_term_from_spy(self) -> VIXTermStructure:
        """Build a synthetic term structure from SPY realized vol.

        We compute annualized RV at 9-day, 30-day, 60-day, and 120-day
        windows. The shape of this curve mirrors the VIX term structure
        closely during both calm and stressed markets.
        """
        df = self._data.get_price_dataframe("SPY", lookback_days=180)
        returns = df["log_return"].dropna()

        if len(returns) < 120:
            logger.warning("Insufficient SPY data for term structure")
            return VIXTermStructure()

        sqrt_252 = np.sqrt(252)

        # Annualized RV at different windows (proxy for VIX term points)
        rv_9d = float(returns.iloc[-9:].std() * sqrt_252)
        rv_30d = float(returns.iloc[-30:].std() * sqrt_252)
        rv_60d = float(returns.iloc[-60:].std() * sqrt_252)
        rv_120d = float(returns.iloc[-120:].std() * sqrt_252)

        # Map to VIX term structure points
        vix9d = rv_9d    # VIX9D proxy
        vix = rv_30d     # VIX proxy (30-day)
        vix3m = rv_60d   # VIX3M proxy
        vix6m = rv_120d  # VIX6M proxy

        # Avoid division by zero
        ratio_vix_vix3m = vix / vix3m if vix3m > 0.001 else 1.0
        ratio_vix9d_vix = vix9d / vix if vix > 0.001 else 1.0

        # Normalized contango slope: positive = contango, negative = backwardation
        # Use linear regression slope across the 4 term points
        term_points = np.array([vix9d, vix, vix3m, vix6m])
        if term_points.mean() > 0.001:
            tenors = np.array([9, 30, 60, 120], dtype=float)
            # Slope of IV vs tenor (positive = contango)
            coef = np.polyfit(tenors, term_points, 1)
            contango_slope = float(coef[0])  # Positive = contango
        else:
            contango_slope = 0.0

        result = VIXTermStructure(
            vix=vix,
            vix9d=vix9d,
            vix3m=vix3m,
            vix6m=vix6m,
            ratio_vix_vix3m=ratio_vix_vix3m,
            ratio_vix9d_vix=ratio_vix9d_vix,
            contango_slope=contango_slope,
        )

        logger.info(
            "VIX term structure: 9D=%.1f%%, 30D=%.1f%%, 3M=%.1f%%, "
            "6M=%.1f%%, ratio=%.3f (%s)",
            vix9d * 100, vix * 100, vix3m * 100, vix6m * 100,
            ratio_vix_vix3m, result.regime_hint,
        )

        return result

    # ------------------------------------------------------------------
    # Put/Call Ratio
    # ------------------------------------------------------------------

    def _get_put_call_ratio(self) -> PutCallData:
        """Compute equity put/call ratio from SPY/QQQ options volume.

        Uses the ratio of put volume to call volume on major index ETFs
        as a proxy for the CBOE equity put/call ratio.
        """
        now = datetime.now(timezone.utc)
        if (
            self._pc_cache is not None
            and self._pc_cache_time is not None
            and (now - self._pc_cache_time) < self._CACHE_TTL
        ):
            return self._pc_cache

        try:
            result = self._compute_put_call_ratio()
        except Exception as exc:
            logger.warning("Put/call ratio fetch failed: %s", exc)
            result = PutCallData()

        self._pc_cache = result
        self._pc_cache_time = now
        return result

    def _compute_put_call_ratio(self) -> PutCallData:
        """Compute P/C ratio from options chain volume on SPY and QQQ.

        Fetches the current options chain and sums put vs call volume
        across near-term expirations. This approximates the CBOE
        equity-only put/call ratio.
        """
        pc_ratios: list[float] = []

        for etf in ("SPY", "QQQ", "IWM"):
            try:
                chain = self._data.get_options_chain(
                    etf, min_dte=1, max_dte=30
                )
                call_vol = sum(
                    c.volume for c in chain.calls if c.volume > 0
                )
                put_vol = sum(
                    c.volume for c in chain.puts if c.volume > 0
                )

                if call_vol > 0:
                    pc_ratios.append(put_vol / call_vol)
            except Exception as exc:
                logger.debug("P/C ratio skip %s: %s", etf, exc)

        if not pc_ratios:
            logger.warning("No P/C ratio data available")
            return PutCallData()

        equity_pc = float(np.mean(pc_ratios))

        # For historical averages, use SPY volume trend
        # We'll use the current reading as both spot and average
        # since we don't persist historical P/C data across sessions.
        # The percentile is estimated from typical P/C distribution.
        pc_percentile = self._estimate_pc_percentile(equity_pc)

        result = PutCallData(
            equity_pc_ratio=equity_pc,
            total_pc_ratio=equity_pc,  # Same for our proxy
            pc_5d_avg=equity_pc,       # Single-session approximation
            pc_10d_avg=equity_pc,
            pc_percentile_20d=pc_percentile,
        )

        logger.info(
            "Put/Call ratio: %.3f (%s), percentile=%.0f",
            equity_pc, result.sentiment, pc_percentile,
        )

        return result

    @staticmethod
    def _estimate_pc_percentile(pc_ratio: float) -> float:
        """Estimate the percentile rank of a P/C ratio.

        Based on historical distribution of equity P/C ratios:
        - Mean ≈ 0.70, Std ≈ 0.15
        - Range roughly 0.40 - 1.30
        """
        from scipy.stats import norm

        mean_pc, std_pc = 0.70, 0.15
        percentile = norm.cdf(pc_ratio, loc=mean_pc, scale=std_pc) * 100.0
        return min(max(percentile, 0.0), 100.0)

    # ------------------------------------------------------------------
    # Sector Relative Strength
    # ------------------------------------------------------------------

    def _get_sector_strength(self, symbol: str) -> SectorStrength:
        """Get relative strength for the symbol's sector.

        Ranks all 11 SPDR sector ETFs by their relative return vs SPY
        over 5, 20, and 60 trading day windows.
        """
        now = datetime.now(timezone.utc)
        if (
            self._sector_cache
            and self._sector_cache_time is not None
            and (now - self._sector_cache_time) < self._CACHE_TTL
        ):
            sector_etf = SYMBOL_TO_SECTOR.get(symbol)
            if sector_etf and sector_etf in self._sector_cache:
                return self._sector_cache[sector_etf]

        # Rebuild full sector ranking
        try:
            self._compute_sector_rankings()
        except Exception as exc:
            logger.warning("Sector strength fetch failed: %s", exc)
            return SectorStrength()

        self._sector_cache_time = now

        # Look up this symbol's sector
        sector_etf = SYMBOL_TO_SECTOR.get(symbol)
        if sector_etf and sector_etf in self._sector_cache:
            return self._sector_cache[sector_etf]

        # ETFs that ARE sector ETFs map to themselves
        if symbol in SECTOR_ETFS and symbol in self._sector_cache:
            return self._sector_cache[symbol]

        # Broad market ETFs / unknown → neutral
        return SectorStrength()

    def _compute_sector_rankings(self) -> None:
        """Rank all sectors by relative strength vs SPY."""
        # Get SPY returns for relative comparison
        spy_df = self._data.get_price_dataframe("SPY", lookback_days=90)
        spy_close = spy_df["close"]

        sector_scores: list[tuple[str, float, float, float]] = []

        for etf in SECTOR_ETFS:
            try:
                df = self._data.get_price_dataframe(etf, lookback_days=90)
                etf_close = df["close"]

                # Align lengths
                min_len = min(len(spy_close), len(etf_close))
                spy_c = spy_close.iloc[-min_len:]
                etf_c = etf_close.iloc[-min_len:]

                # Relative returns at different windows
                rs_5d = self._relative_return(etf_c, spy_c, 5)
                rs_20d = self._relative_return(etf_c, spy_c, 20)
                rs_60d = self._relative_return(etf_c, spy_c, 60)

                sector_scores.append((etf, rs_5d, rs_20d, rs_60d))

            except Exception as exc:
                logger.debug("Sector strength skip %s: %s", etf, exc)

        if not sector_scores:
            return

        # Compute composite score: 40% recent + 35% medium + 25% long
        scored = []
        for etf, rs5, rs20, rs60 in sector_scores:
            composite = 0.40 * rs5 + 0.35 * rs20 + 0.25 * rs60
            scored.append((etf, rs5, rs20, rs60, composite))

        # Sort by composite (strongest first)
        scored.sort(key=lambda x: x[4], reverse=True)

        # Assign ranks and build cache
        total = len(scored)
        for rank, (etf, rs5, rs20, rs60, composite) in enumerate(scored, 1):
            self._sector_cache[etf] = SectorStrength(
                sector_etf=etf,
                rs_5d=rs5,
                rs_20d=rs20,
                rs_60d=rs60,
                rs_composite=composite,
                rank=rank,
                total_sectors=total,
            )

        logger.info(
            "Sector rankings: %s",
            " > ".join(
                f"{s[0]}({s[4]:+.1f}%%)" for s in scored[:5]
            ),
        )

    @staticmethod
    def _relative_return(
        asset: pd.Series,
        benchmark: pd.Series,
        window: int,
    ) -> float:
        """Compute relative return of asset vs benchmark over window days.

        Returns percentage outperformance (positive = asset outperforms).
        """
        if len(asset) < window or len(benchmark) < window:
            return 0.0

        asset_ret = (
            float(asset.iloc[-1]) / float(asset.iloc[-window]) - 1.0
        )
        bench_ret = (
            float(benchmark.iloc[-1]) / float(benchmark.iloc[-window]) - 1.0
        )
        return (asset_ret - bench_ret) * 100.0  # As percentage

    # ------------------------------------------------------------------
    # Earnings Event Detection (Tier 2)
    # ------------------------------------------------------------------

    def _get_earnings_event(self, symbol: str) -> EarningsEvent:
        """Detect upcoming earnings/binary events from IV term kink.

        Compares nearest-expiry ATM IV to ~30-DTE ATM IV. A large
        ratio (>1.5×) indicates the market is pricing an imminent
        binary event (earnings, FDA approval, etc.).
        """
        # Per-symbol cache (no TTL — changes with each chain fetch)
        if symbol in self._earnings_cache:
            return self._earnings_cache[symbol]

        try:
            result = self._detect_earnings_event(symbol)
        except Exception as exc:
            logger.debug("Earnings detection skip %s: %s", symbol, exc)
            result = EarningsEvent()

        self._earnings_cache[symbol] = result
        return result

    def _detect_earnings_event(self, symbol: str) -> EarningsEvent:
        """Detect earnings from options IV term structure kink.

        Strategy: fetch the options chain with wide DTE range, then
        compare ATM IV at the nearest expiration vs ~30-DTE.
        A large IV kink means a binary event sits between the two
        expirations.
        """
        # Need chain with both near-term and further-out expirations
        chain = self._data.get_options_chain(
            symbol, min_dte=1, max_dte=60
        )
        exps = chain.expirations
        if len(exps) < 2:
            return EarningsEvent()

        spot = self._data.get_current_price(symbol)
        if spot <= 0:
            return EarningsEvent()

        # Get ATM IV for the front expiration
        front_iv = self._atm_iv_for_expiration(chain, exps[0], spot)
        front_dte = (exps[0] - pd.Timestamp.now().date()).days

        # Find the expiration closest to 30 DTE for comparison
        target_dte = 30
        back_exp = min(
            [e for e in exps if (e - pd.Timestamp.now().date()).days >= 20],
            key=lambda e: abs((e - pd.Timestamp.now().date()).days - target_dte),
            default=exps[-1],
        )
        back_iv = self._atm_iv_for_expiration(chain, back_exp, spot)

        if front_iv <= 0.01 or back_iv <= 0.01:
            return EarningsEvent()

        kink_ratio = front_iv / back_iv

        # Expected move ≈ front IV × sqrt(DTE/365) × spot
        dte_frac = max(front_dte, 1) / 365.0
        expected_move_pct = front_iv * np.sqrt(dte_frac) * 100.0

        is_event = kink_ratio > 1.4  # 40%+ IV premium = event detected

        result = EarningsEvent(
            is_event_detected=is_event,
            iv_front_week=front_iv,
            iv_30d=back_iv,
            iv_kink_ratio=kink_ratio,
            days_to_nearest_exp=max(front_dte, 0),
            event_magnitude=expected_move_pct,
        )

        if is_event:
            logger.info(
                "%s EARNINGS DETECTED: front_IV=%.1f%%, 30d_IV=%.1f%%, "
                "kink=%.2fx, expected_move=%.1f%%, dte=%d (%s)",
                symbol, front_iv * 100, back_iv * 100,
                kink_ratio, expected_move_pct, front_dte,
                result.event_risk_label,
            )

        return result

    @staticmethod
    def _atm_iv_for_expiration(
        chain: "OptionsChain",
        expiration: "date",
        spot: float,
    ) -> float:
        """Get average ATM IV for a specific expiration date.

        Selects contracts within 3% of spot price and averages their IV.
        """
        contracts = chain.by_expiration(expiration)
        atm_ivs = [
            c.implied_volatility
            for c in contracts
            if c.implied_volatility > 0.01
            and abs(c.strike - spot) / spot < 0.03
        ]
        return float(np.mean(atm_ivs)) if atm_ivs else 0.0

    # ------------------------------------------------------------------
    # Yield Curve Slope (Tier 2)
    # ------------------------------------------------------------------

    def _get_yield_curve(self) -> YieldCurveData:
        """Compute yield curve slope from Treasury ETF price ratios.

        Uses SHY (1-3yr), IEF (7-10yr), TLT (20+yr) as duration
        proxies. When long bonds underperform short bonds (negative
        TLT-SHY spread), the curve is steepening → risk-on macro.
        When long bonds outperform, curve is inverting → risk-off.
        """
        now = datetime.now(timezone.utc)
        if (
            self._yield_cache is not None
            and self._yield_cache_time is not None
            and (now - self._yield_cache_time) < self._CACHE_TTL
        ):
            return self._yield_cache

        try:
            result = self._compute_yield_curve()
        except Exception as exc:
            logger.warning("Yield curve fetch failed: %s", exc)
            result = YieldCurveData()

        self._yield_cache = result
        self._yield_cache_time = now
        return result

    def _compute_yield_curve(self) -> YieldCurveData:
        """Build yield curve proxy from Treasury ETF returns.

        Bond prices move inversely to yields, so:
        - TLT dropping (rising long yields) + SHY flat = steepening
        - TLT rising (falling long yields) + SHY flat = flattening/inverting

        We measure the *return* spread: SHY_ret - TLT_ret
        Positive = long end yields rising faster (steepening = risk-on)
        Negative = long end yields falling faster (inverting = risk-off)
        """
        returns: dict[str, float] = {}
        returns_40d: dict[str, float] = {}

        for label, etf in TREASURY_ETFS.items():
            try:
                df = self._data.get_price_dataframe(etf, lookback_days=60)
                close = df["close"]
                if len(close) >= 40:
                    ret_20 = (
                        float(close.iloc[-1]) / float(close.iloc[-20]) - 1.0
                    ) * 100.0
                    ret_40 = (
                        float(close.iloc[-1]) / float(close.iloc[-40]) - 1.0
                    ) * 100.0
                    returns[label] = ret_20
                    returns_40d[label] = ret_40
            except Exception as exc:
                logger.debug("Yield curve skip %s: %s", etf, exc)

        if "short" not in returns or "long" not in returns:
            return YieldCurveData()

        shy_ret = returns["short"]
        ief_ret = returns.get("mid", 0.0)
        tlt_ret = returns["long"]

        # Slope = SHY return - TLT return
        # Positive means short outperforms long → yields steepening
        # We flip sign: steepening = TLT underperforming = SHY_ret - TLT_ret > 0
        slope_tlt_shy = shy_ret - tlt_ret
        slope_ief_shy = shy_ret - ief_ret

        # Slope change: compare current 20d slope to the 40d slope
        # to detect acceleration/deceleration
        slope_40d = returns_40d.get("short", 0.0) - returns_40d.get("long", 0.0)
        slope_change = slope_tlt_shy - slope_40d

        # Inverted = long bonds outperforming (flight to safety)
        is_inverted = tlt_ret > shy_ret + 1.0  # TLT > SHY by >1%

        result = YieldCurveData(
            shy_return_20d=shy_ret,
            ief_return_20d=ief_ret,
            tlt_return_20d=tlt_ret,
            slope_tlt_shy=slope_tlt_shy,
            slope_ief_shy=slope_ief_shy,
            slope_20d_change=slope_change,
            is_inverted=is_inverted,
        )

        logger.info(
            "Yield curve: SHY=%.2f%%, IEF=%.2f%%, TLT=%.2f%%, "
            "slope=%.2f%%, regime=%s",
            shy_ret, ief_ret, tlt_ret, slope_tlt_shy,
            result.macro_regime,
        )

        return result

    # ------------------------------------------------------------------
    # Market-Wide VRP (Tier 2)
    # ------------------------------------------------------------------

    def _get_market_vrp(self) -> MarketVRP:
        """Compute market-wide VRP from SPY IV vs realized vol.

        This is the aggregate risk premium — the "tide" underlying
        all individual VRP signals.  When market VRP is rich, even
        mediocre per-symbol signals tend to work.  When it's negative,
        the tide is against premium sellers.
        """
        now = datetime.now(timezone.utc)
        if (
            self._mvrp_cache is not None
            and self._mvrp_cache_time is not None
            and (now - self._mvrp_cache_time) < self._CACHE_TTL
        ):
            return self._mvrp_cache

        try:
            result = self._compute_market_vrp()
        except Exception as exc:
            logger.warning("Market VRP fetch failed: %s", exc)
            result = MarketVRP()

        self._mvrp_cache = result
        self._mvrp_cache_time = now
        return result

    def _compute_market_vrp(self) -> MarketVRP:
        """Compute SPY IV - RV spread with historical context.

        Uses the SPY options chain for 30-day ATM IV and historical
        returns for realized vol.  Computes z-score and percentile
        against a 60-day rolling window of VRP readings.
        """
        # Get SPY price data for realized vol
        df = self._data.get_price_dataframe("SPY", lookback_days=120)
        returns = df["log_return"].dropna()
        sqrt_252 = np.sqrt(252)

        if len(returns) < 60:
            return MarketVRP()

        rv_30d = float(returns.iloc[-30:].std() * sqrt_252)
        rv_10d = float(returns.iloc[-10:].std() * sqrt_252)

        # Get SPY ATM IV from options chain
        spy_iv = 0.0
        try:
            chain = self._data.get_options_chain("SPY", min_dte=20, max_dte=45)
            spot = float(df["close"].iloc[-1])
            spy_iv = self._atm_iv_for_expiration(
                chain, chain.expirations[0] if chain.expirations else None, spot
            ) if chain.expirations else 0.0

            # If front expiration IV is zero, try the next one
            if spy_iv <= 0.01 and len(chain.expirations) > 1:
                spy_iv = self._atm_iv_for_expiration(
                    chain, chain.expirations[1], spot
                )
        except Exception as exc:
            logger.debug("SPY IV fetch failed: %s", exc)

        # If we couldn't get live IV, use the VIX proxy (9d RV) as fallback
        if spy_iv <= 0.01:
            spy_iv = float(returns.iloc[-9:].std() * sqrt_252)

        market_vrp = spy_iv - rv_30d

        # Historical VRP context: compute rolling 30d VRP estimates
        # using rolling IV proxy (20d RV as a stand-in for where IV was)
        rolling_rv30 = returns.rolling(30).std() * sqrt_252
        rolling_rv20 = returns.rolling(20).std() * sqrt_252
        # Proxy VRP = 20d_rv - 30d_rv (crude but captures the spread shape)
        proxy_vrp = (rolling_rv20 - rolling_rv30).dropna()

        if len(proxy_vrp) >= 20:
            vrp_mean = float(proxy_vrp.iloc[-60:].mean())
            vrp_std = float(proxy_vrp.iloc[-60:].std())
            vrp_zscore = (
                (market_vrp - vrp_mean) / vrp_std if vrp_std > 0.001 else 0.0
            )
            # Percentile: what fraction of recent readings are below current
            vrp_pctl = float(
                (proxy_vrp.iloc[-60:] < market_vrp).mean() * 100.0
            )
        else:
            vrp_zscore = 0.0
            vrp_pctl = 50.0

        result = MarketVRP(
            spy_iv_30d=spy_iv,
            spy_rv_30d=rv_30d,
            spy_rv_10d=rv_10d,
            market_vrp=market_vrp,
            vrp_percentile=vrp_pctl,
            vrp_zscore=vrp_zscore,
        )

        logger.info(
            "Market VRP: SPY_IV=%.1f%%, SPY_RV30=%.1f%%, "
            "VRP=%.1f%%, z=%.2f, pctl=%.0f (%s)",
            spy_iv * 100, rv_30d * 100, market_vrp * 100,
            vrp_zscore, vrp_pctl, result.vrp_regime,
        )

        return result


# =====================================================================
# Scoring Functions (used by SignalEngine)
# =====================================================================

def score_vix_term_structure(vix_term: VIXTermStructure) -> float:
    """Score VIX term structure for premium selling suitability (0-100).

    Contango (VIX < VIX3M):
        Normal — good environment for selling premium. Score 60-90.
    Flat (VIX ≈ VIX3M):
        Neutral. Score 40-60.
    Backwardation (VIX > VIX3M):
        Stress — dangerous for naked selling, but high premiums
        if using defined-risk. Score 10-40 depending on severity.

    The key insight: mild backwardation with defined-risk strategies
    actually offers the best VRP harvesting opportunities.
    """
    ratio = vix_term.ratio_vix_vix3m

    if ratio <= 0.85:
        # Deep contango — complacent market, premiums are thin
        return 70.0
    if ratio <= 0.95:
        # Normal contango — ideal environment
        return 85.0
    if ratio <= 1.00:
        # Flat — transitional
        return 65.0
    if ratio <= 1.05:
        # Mild backwardation — elevated premiums, manageable risk
        return 55.0
    if ratio <= 1.15:
        # Moderate backwardation — rich premiums but risky
        return 35.0
    # Severe backwardation — extreme fear
    return 15.0


def score_put_call_ratio(put_call: PutCallData) -> float:
    """Score put/call ratio as a contrarian sentiment indicator (0-100).

    High P/C (>0.9): Market is fearful → contrarian bullish signal
        for premium sellers. Elevated premiums. Score 70-100.
    Normal P/C (0.6-0.9): Balanced sentiment. Score 40-60.
    Low P/C (<0.6): Euphoria → low premiums, crowded longs.
        Poor time to sell premium. Score 10-30.
    """
    pc = put_call.equity_pc_ratio

    if pc <= 0:
        return 50.0  # No data

    if pc > 1.2:
        # Extreme fear — maximum premium available
        return 95.0
    if pc > 1.0:
        return 70.0 + (pc - 1.0) / 0.2 * 25.0
    if pc > 0.8:
        # Normal range
        return 50.0 + (pc - 0.8) / 0.2 * 20.0
    if pc > 0.6:
        # Getting euphoric
        return 30.0 + (pc - 0.6) / 0.2 * 20.0
    # Extreme euphoria — premiums are crushed
    return max(10.0, 30.0 * pc / 0.6)


def score_sector_strength(sector: SectorStrength) -> float:
    """Score sector relative strength for premium selling (0-100).

    Leading sectors (top quartile):
        Strong momentum → bullish put spreads do well. Score 70-90.
    Middle sectors:
        Neutral — standard signal quality. Score 40-60.
    Lagging sectors (bottom quartile):
        Rotation headwind — higher risk of drawdown.
        Still good for iron condors if IV is rich. Score 20-40.

    This signal acts as a tiebreaker and risk modifier rather
    than a primary signal generator.
    """
    if sector.total_sectors == 0:
        return 50.0  # No data

    # Normalize rank to 0-1 scale (1 = strongest)
    normalized = 1.0 - (sector.rank - 1) / max(sector.total_sectors - 1, 1)

    # Map to score with a slight S-curve for emphasis at extremes
    # Linear base with bonus for leading/penalty for lagging
    base = 20.0 + normalized * 60.0  # 20-80 range

    # Composite RS adds conviction
    if sector.rs_composite > 2.0:
        base = min(base + 10.0, 95.0)
    elif sector.rs_composite < -2.0:
        base = max(base - 10.0, 5.0)

    return min(max(base, 0.0), 100.0)


def score_earnings_event(earnings: EarningsEvent) -> float:
    """Score earnings/binary event risk for premium selling (0-100).

    This is an INVERSE signal — high scores mean it's SAFE to sell.

    No event detected:
        Clear calendar — safe to sell premium. Score 80-90.
    Mild kink (1.4-1.7x):
        Some event risk — reduce size but premiums are elevated.
        Score 40-60.
    Strong kink (>1.7x):
        Major event imminent — AVOID selling premium pre-event.
        The IV crush post-event can be profitable, but the gap
        risk pre-event destroys defined-risk spreads. Score 5-30.
    """
    if not earnings.is_event_detected:
        return 85.0  # No event — safe to sell

    kink = earnings.iv_kink_ratio

    # How close is the event? Closer = more dangerous
    dte_penalty = max(0.0, 1.0 - earnings.days_to_nearest_exp / 14.0)

    if kink > 2.0:
        # Massive event — almost certainly earnings
        base = 10.0
    elif kink > 1.7:
        # Strong event signal
        base = 25.0
    elif kink > 1.5:
        # Moderate event
        base = 40.0
    else:
        # Mild kink — possible event but not certain
        base = 55.0

    # Penalize more as event gets closer
    score = base * (1.0 - 0.3 * dte_penalty)
    return min(max(score, 5.0), 100.0)


def score_yield_curve(yield_curve: YieldCurveData) -> float:
    """Score yield curve slope for premium selling environment (0-100).

    Steepening curve (positive slope):
        Risk-on macro — equity vol tends to compress → great for
        premium selling.  Score 65-90.
    Flat curve:
        Neutral macro.  Score 45-55.
    Inverting curve (negative slope, TLT outperforming):
        Risk-off macro — flight to quality, equity vol expands.
        Dangerous for naked selling but defined-risk can work
        due to elevated premiums.  Score 20-40.

    The direction of change matters as much as the level.
    """
    slope = yield_curve.slope_tlt_shy  # Positive = steepening
    change = yield_curve.slope_20d_change

    if slope > 3.0:
        # Strong steepening — very risk-on
        base = 85.0
    elif slope > 1.0:
        # Moderate steepening
        base = 70.0
    elif slope > -1.0:
        # Flat
        base = 50.0
    elif slope > -3.0:
        # Moderate inversion
        base = 35.0
    else:
        # Deep inversion — recession signal
        base = 20.0

    # Momentum bonus/penalty: improving slope is bullish
    if change > 1.0:
        base = min(base + 8.0, 95.0)
    elif change < -1.0:
        base = max(base - 8.0, 5.0)

    return min(max(base, 0.0), 100.0)


def score_market_vrp(mvrp: MarketVRP) -> float:
    """Score market-wide VRP as a tide indicator (0-100).

    This is the most important tier-2 signal.  When the market-wide
    VRP is rich (SPY IV >> SPY RV), ALL premium selling strategies
    benefit from a structural tailwind.

    Rich VRP (>5%):
        Strong premium — score 75-100.
    Normal VRP (2-5%):
        Adequate premium — score 50-70.
    Thin VRP (0-2%):
        Marginal — be very selective.  Score 25-45.
    Negative VRP (IV < RV):
        Premium is UNDERPRICED — do NOT sell.  Score 0-20.
    """
    vrp = mvrp.market_vrp

    if vrp < 0:
        # Negative VRP — selling premium is fighting the tape
        score = max(5.0, 20.0 + vrp * 200.0)  # -0.05 → 10, -0.10 → 0
    elif vrp < 0.02:
        # Very thin — marginal
        score = 25.0 + vrp / 0.02 * 20.0  # 0→25, 0.02→45
    elif vrp < 0.05:
        # Normal range
        score = 50.0 + (vrp - 0.02) / 0.03 * 25.0  # 0.02→50, 0.05→75
    elif vrp < 0.10:
        # Rich — strong tailwind
        score = 75.0 + (vrp - 0.05) / 0.05 * 20.0  # 0.05→75, 0.10→95
    else:
        # Extremely rich — rare, maximum conviction
        score = 95.0

    # Z-score bonus: unusually wide VRP gets extra credit
    if mvrp.vrp_zscore > 1.5:
        score = min(score + 5.0, 100.0)
    elif mvrp.vrp_zscore < -1.5:
        score = max(score - 5.0, 0.0)

    return min(max(score, 0.0), 100.0)
