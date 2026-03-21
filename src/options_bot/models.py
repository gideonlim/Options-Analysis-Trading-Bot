"""Domain models for options data, Greeks, and volatility metrics.

All structured data flows through these dataclasses rather than raw
dicts, ensuring type safety and self-documenting field names.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, datetime
from enum import Enum


class OptionType(str, Enum):
    CALL = "call"
    PUT = "put"


class Regime(str, Enum):
    BULL = "bull"
    CORRECTION = "correction"
    CRISIS = "crisis"


# ------------------------------------------------------------------
# Market Data
# ------------------------------------------------------------------
@dataclass(slots=True)
class OHLCV:
    """Single bar of price data."""

    timestamp: datetime
    open: float
    high: float
    low: float
    close: float
    volume: int

    @property
    def log_return(self) -> float:
        """Not meaningful standalone; use with a series."""
        return 0.0  # Placeholder; computed in pandas context


@dataclass(slots=True)
class PriceHistory:
    """Container for a symbol's historical price bars."""

    symbol: str
    bars: list[OHLCV]
    frequency: str = "1d"  # "1d", "1h", "5m", etc.

    @property
    def count(self) -> int:
        return len(self.bars)


# ------------------------------------------------------------------
# Options Data
# ------------------------------------------------------------------
@dataclass(slots=True)
class Greeks:
    """Option Greeks snapshot."""

    delta: float = 0.0
    gamma: float = 0.0
    theta: float = 0.0
    vega: float = 0.0
    rho: float = 0.0
    # Second-order
    vanna: float = 0.0
    charm: float = 0.0
    vomma: float = 0.0


@dataclass(slots=True)
class OptionContract:
    """Single options contract with market data and Greeks."""

    symbol: str  # OCC symbol, e.g., SPY240719C00450000
    underlying: str
    option_type: OptionType
    strike: float
    expiration: date
    bid: float = 0.0
    ask: float = 0.0
    last: float = 0.0
    volume: int = 0
    open_interest: int = 0
    implied_volatility: float = 0.0
    greeks: Greeks = field(default_factory=Greeks)

    @property
    def mid_price(self) -> float:
        if self.bid > 0 and self.ask > 0:
            return (self.bid + self.ask) / 2.0
        return self.last

    @property
    def spread(self) -> float:
        if self.bid > 0 and self.ask > 0:
            return self.ask - self.bid
        return 0.0

    @property
    def spread_pct(self) -> float:
        mid = self.mid_price
        if mid > 0:
            return self.spread / mid
        return float("inf")

    @property
    def dte(self) -> int:
        return (self.expiration - date.today()).days


@dataclass(slots=True)
class OptionsChain:
    """Full options chain for a single underlying."""

    underlying: str
    contracts: list[OptionContract]
    snapshot_time: datetime = field(default_factory=datetime.now)

    @property
    def calls(self) -> list[OptionContract]:
        return [c for c in self.contracts if c.option_type == OptionType.CALL]

    @property
    def puts(self) -> list[OptionContract]:
        return [c for c in self.contracts if c.option_type == OptionType.PUT]

    def by_expiration(self, exp: date) -> list[OptionContract]:
        return [c for c in self.contracts if c.expiration == exp]

    def by_dte_range(
        self, min_dte: int = 0, max_dte: int = 365
    ) -> list[OptionContract]:
        return [c for c in self.contracts if min_dte <= c.dte <= max_dte]

    @property
    def expirations(self) -> list[date]:
        return sorted({c.expiration for c in self.contracts})


# ------------------------------------------------------------------
# Volatility Metrics
# ------------------------------------------------------------------
@dataclass(slots=True)
class VolatilitySnapshot:
    """All volatility metrics for a single symbol at a point in time."""

    symbol: str
    timestamp: datetime

    # Realized volatility estimators (annualized)
    rv_close_to_close: float = 0.0
    rv_parkinson: float = 0.0
    rv_garman_klass: float = 0.0
    rv_yang_zhang: float = 0.0

    # Implied volatility metrics
    iv_atm: float = 0.0
    iv_rank: float = 0.0       # 0-100 scale
    iv_percentile: float = 0.0  # 0-100 scale

    # VRP (Volatility Risk Premium)
    vrp: float = 0.0  # iv_atm - rv_garman_klass

    # Lookback periods used
    rv_window: int = 20  # Trading days for RV calculation
    iv_rank_window: int = 252  # Trading days for IV rank

    @property
    def vrp_favorable(self) -> bool:
        """True when VRP is positive (IV > RV), favoring premium sellers."""
        return self.vrp > 0


@dataclass(slots=True)
class VolatilitySurface:
    """IV surface data across strikes and expirations."""

    symbol: str
    timestamp: datetime
    strikes: list[float] = field(default_factory=list)
    expirations: list[date] = field(default_factory=list)
    iv_matrix: list[list[float]] = field(default_factory=list)
    # iv_matrix[i][j] = IV for strike[i], expiration[j]
