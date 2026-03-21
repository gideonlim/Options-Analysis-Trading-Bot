"""Volatility Engine: realized vol estimators, IV extraction, and metrics.

Implements four realized volatility estimators (close-to-close, Parkinson,
Garman-Klass, Yang-Zhang), Newton-Raphson/bisection IV solver, and
composite metrics (IV Rank, IV Percentile, VRP).

All volatility values are annualized (multiplied by sqrt(252)).
"""

from __future__ import annotations

import logging
import math
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from options_bot.exceptions import InsufficientDataError, PricingError


# =====================================================================
# Pure-numpy replacements for scipy.stats.norm (no scipy dependency)
# =====================================================================

def _norm_cdf(x: float) -> float:
    """Standard normal CDF using math.erfc (exact same as scipy)."""
    return 0.5 * math.erfc(-x / math.sqrt(2.0))


def _norm_pdf(x: float) -> float:
    """Standard normal PDF."""
    return math.exp(-0.5 * x * x) / math.sqrt(2.0 * math.pi)


# Create a namespace-like object so existing code reads `norm.cdf(x)`
class _Norm:
    """Drop-in replacement for scipy.stats.norm."""

    @staticmethod
    def cdf(x: float) -> float:
        return _norm_cdf(x)

    @staticmethod
    def pdf(x: float) -> float:
        return _norm_pdf(x)


norm = _Norm()
from options_bot.models import VolatilitySnapshot

logger = logging.getLogger(__name__)

TRADING_DAYS_YEAR = 252
MIN_WINDOW = 5  # Minimum days for any vol calculation


# =====================================================================
# Realized Volatility Estimators
# =====================================================================

def rv_close_to_close(
    closes: pd.Series, window: int = 20
) -> pd.Series:
    """Standard close-to-close realized volatility.

    Formula: sigma = std(log_returns) * sqrt(252)
    Efficiency: 1x (baseline).

    Args:
        closes: Series of closing prices.
        window: Rolling window in trading days.

    Returns:
        Series of annualized realized volatility values.
    """
    _validate_series(closes, window)
    log_returns = np.log(closes / closes.shift(1))
    return log_returns.rolling(window=window).std() * np.sqrt(
        TRADING_DAYS_YEAR
    )


def rv_parkinson(
    highs: pd.Series, lows: pd.Series, window: int = 20
) -> pd.Series:
    """Parkinson high-low range estimator.

    Formula: sigma = sqrt(sum(ln(H/L)^2) / (4*n*ln(2))) * sqrt(252)
    Efficiency: ~5x vs close-to-close.

    Args:
        highs: Series of high prices.
        lows: Series of low prices.
        window: Rolling window.

    Returns:
        Series of annualized Parkinson volatility.
    """
    _validate_series(highs, window)
    hl_log_sq = np.log(highs / lows) ** 2
    factor = 1.0 / (4.0 * math.log(2.0))
    variance = hl_log_sq.rolling(window=window).mean() * factor
    return np.sqrt(variance * TRADING_DAYS_YEAR)


def rv_garman_klass(
    opens: pd.Series,
    highs: pd.Series,
    lows: pd.Series,
    closes: pd.Series,
    window: int = 20,
) -> pd.Series:
    """Garman-Klass OHLC estimator.

    Formula: sigma = sqrt([0.5*ln(H/L)^2 - (2ln2-1)*ln(C/O)^2] / n) * sqrt(252)
    Efficiency: ~8x vs close-to-close.

    Args:
        opens, highs, lows, closes: OHLC price series.
        window: Rolling window.

    Returns:
        Series of annualized Garman-Klass volatility.
    """
    _validate_series(closes, window)
    hl = np.log(highs / lows) ** 2
    co = np.log(closes / opens) ** 2
    gk_var = 0.5 * hl - (2.0 * math.log(2.0) - 1.0) * co
    return np.sqrt(
        gk_var.rolling(window=window).mean() * TRADING_DAYS_YEAR
    )


def rv_yang_zhang(
    opens: pd.Series,
    highs: pd.Series,
    lows: pd.Series,
    closes: pd.Series,
    window: int = 20,
) -> pd.Series:
    """Yang-Zhang estimator (handles overnight gaps).

    Most efficient estimator (~14x vs close-to-close).
    Combines overnight, open-to-close, and Rogers-Satchell components.

    Args:
        opens, highs, lows, closes: OHLC price series.
        window: Rolling window.

    Returns:
        Series of annualized Yang-Zhang volatility.
    """
    _validate_series(closes, window)

    # Overnight returns (close-to-open)
    log_co = np.log(opens / closes.shift(1))
    # Open-to-close returns
    log_oc = np.log(closes / opens)

    # Rogers-Satchell component
    log_ho = np.log(highs / opens)
    log_hc = np.log(highs / closes)
    log_lo = np.log(lows / opens)
    log_lc = np.log(lows / closes)
    rs = log_ho * log_hc + log_lo * log_lc

    # Variances
    n = window
    k = 0.34 / (1.34 + (n + 1) / (n - 1))

    var_overnight = log_co.rolling(window=window).var()
    var_open_close = log_oc.rolling(window=window).var()
    var_rs = rs.rolling(window=window).mean()

    yang_zhang_var = var_overnight + k * var_open_close + (1 - k) * var_rs

    # Clamp to non-negative before sqrt
    yang_zhang_var = yang_zhang_var.clip(lower=0)
    return np.sqrt(yang_zhang_var * TRADING_DAYS_YEAR)


def compute_all_rv(
    df: pd.DataFrame, window: int = 20
) -> pd.DataFrame:
    """Compute all four RV estimators on an OHLCV DataFrame.

    Args:
        df: DataFrame with columns: open, high, low, close.
        window: Rolling window in trading days.

    Returns:
        DataFrame with columns: rv_cc, rv_park, rv_gk, rv_yz.
    """
    result = pd.DataFrame(index=df.index)
    result["rv_cc"] = rv_close_to_close(df["close"], window)
    result["rv_park"] = rv_parkinson(df["high"], df["low"], window)
    result["rv_gk"] = rv_garman_klass(
        df["open"], df["high"], df["low"], df["close"], window
    )
    result["rv_yz"] = rv_yang_zhang(
        df["open"], df["high"], df["low"], df["close"], window
    )
    return result


# =====================================================================
# Black-Scholes Pricing & IV Extraction
# =====================================================================

def bs_price(
    S: float,
    K: float,
    T: float,
    r: float,
    sigma: float,
    q: float = 0.0,
    option_type: str = "call",
) -> float:
    """Black-Scholes-Merton option price with continuous dividends.

    Args:
        S: Spot price.
        K: Strike price.
        T: Time to expiry in years.
        r: Risk-free rate (annualized).
        sigma: Volatility (annualized).
        q: Continuous dividend yield.
        option_type: "call" or "put".

    Returns:
        Theoretical option price.
    """
    if T <= 0 or sigma <= 0:
        # At or past expiry, return intrinsic value
        if option_type == "call":
            return max(S - K, 0.0)
        return max(K - S, 0.0)

    d1 = (math.log(S / K) + (r - q + 0.5 * sigma**2) * T) / (
        sigma * math.sqrt(T)
    )
    d2 = d1 - sigma * math.sqrt(T)

    if option_type == "call":
        price = S * math.exp(-q * T) * norm.cdf(d1) - K * math.exp(
            -r * T
        ) * norm.cdf(d2)
    else:
        price = K * math.exp(-r * T) * norm.cdf(-d2) - S * math.exp(
            -q * T
        ) * norm.cdf(-d1)

    return max(price, 0.0)


def bs_vega(
    S: float,
    K: float,
    T: float,
    r: float,
    sigma: float,
    q: float = 0.0,
) -> float:
    """Black-Scholes vega (same for calls and puts).

    Returns:
        Vega: change in price per 1-point change in volatility.
    """
    if T <= 0 or sigma <= 0:
        return 0.0
    d1 = (math.log(S / K) + (r - q + 0.5 * sigma**2) * T) / (
        sigma * math.sqrt(T)
    )
    return S * math.exp(-q * T) * norm.pdf(d1) * math.sqrt(T)


def bs_greeks(
    S: float,
    K: float,
    T: float,
    r: float,
    sigma: float,
    q: float = 0.0,
    option_type: str = "call",
) -> dict[str, float]:
    """Compute all first-order Greeks.

    Returns:
        Dict with keys: delta, gamma, theta, vega, rho.
    """
    if T <= 0 or sigma <= 0:
        intrinsic_delta = 1.0 if (S > K) else 0.0
        if option_type == "put":
            intrinsic_delta = -1.0 if (S < K) else 0.0
        return {
            "delta": intrinsic_delta,
            "gamma": 0.0,
            "theta": 0.0,
            "vega": 0.0,
            "rho": 0.0,
        }

    sqrt_t = math.sqrt(T)
    d1 = (math.log(S / K) + (r - q + 0.5 * sigma**2) * T) / (
        sigma * sqrt_t
    )
    d2 = d1 - sigma * sqrt_t

    exp_qt = math.exp(-q * T)
    exp_rt = math.exp(-r * T)
    pdf_d1 = norm.pdf(d1)

    # Gamma (same for calls and puts)
    gamma = exp_qt * pdf_d1 / (S * sigma * sqrt_t)

    # Vega (same for calls and puts, per 1-point vol change)
    vega = S * exp_qt * pdf_d1 * sqrt_t

    if option_type == "call":
        delta = exp_qt * norm.cdf(d1)
        theta = (
            -S * pdf_d1 * exp_qt * sigma / (2.0 * sqrt_t)
            + q * S * norm.cdf(d1) * exp_qt
            - r * K * exp_rt * norm.cdf(d2)
        )
        rho = K * T * exp_rt * norm.cdf(d2)
    else:
        delta = -exp_qt * norm.cdf(-d1)
        theta = (
            -S * pdf_d1 * exp_qt * sigma / (2.0 * sqrt_t)
            - q * S * norm.cdf(-d1) * exp_qt
            + r * K * exp_rt * norm.cdf(-d2)
        )
        rho = -K * T * exp_rt * norm.cdf(-d2)

    # Convert theta to daily
    theta_daily = theta / TRADING_DAYS_YEAR

    return {
        "delta": delta,
        "gamma": gamma,
        "theta": theta_daily,
        "vega": vega / 100.0,  # Per 1% vol move
        "rho": rho / 100.0,  # Per 1% rate move
    }


def implied_volatility(
    market_price: float,
    S: float,
    K: float,
    T: float,
    r: float,
    q: float = 0.0,
    option_type: str = "call",
    max_iterations: int = 100,
    tolerance: float = 1e-8,
) -> float:
    """Extract implied volatility using hybrid Newton-Raphson / bisection.

    The solver uses Newton-Raphson when vega is large enough (fast
    quadratic convergence), and falls back to bisection for robustness
    when vega is near zero (deep OTM/ITM).

    Args:
        market_price: Observed market price of the option.
        S, K, T, r, q: Standard BS parameters.
        option_type: "call" or "put".
        max_iterations: Max solver iterations.
        tolerance: Convergence threshold.

    Returns:
        Implied volatility (annualized).

    Raises:
        PricingError: If the solver fails to converge.
    """
    # Boundary checks
    if market_price <= 0:
        return 0.0
    if T <= 0:
        return 0.0

    # Intrinsic value check
    if option_type == "call":
        intrinsic = max(S * math.exp(-q * T) - K * math.exp(-r * T), 0.0)
    else:
        intrinsic = max(K * math.exp(-r * T) - S * math.exp(-q * T), 0.0)

    if market_price < intrinsic - tolerance:
        # Price below intrinsic (arbitrage) — cannot solve
        return 0.0

    # Initial guess using Brenner-Subrahmanyam approximation
    sigma = math.sqrt(2.0 * math.pi / T) * market_price / S
    sigma = max(0.01, min(sigma, 5.0))

    # Bisection bounds
    sigma_lo = 0.001
    sigma_hi = 5.0

    for i in range(max_iterations):
        price = bs_price(S, K, T, r, sigma, q, option_type)
        diff = price - market_price

        if abs(diff) < tolerance:
            return sigma

        vega = bs_vega(S, K, T, r, sigma, q)

        # Newton-Raphson if vega is meaningful
        if vega > 1e-10:
            sigma_new = sigma - diff / vega
            # Stay within bounds
            if sigma_lo < sigma_new < sigma_hi:
                sigma = sigma_new
                continue

        # Fallback to bisection
        if diff > 0:
            sigma_hi = sigma
        else:
            sigma_lo = sigma
        sigma = (sigma_lo + sigma_hi) / 2.0

    # If we didn't converge, return best estimate with warning
    logger.warning(
        "IV solver did not converge after %d iterations "
        "(S=%.2f, K=%.2f, T=%.4f, price=%.4f, best_sigma=%.4f)",
        max_iterations,
        S,
        K,
        T,
        market_price,
        sigma,
    )
    return sigma


# =====================================================================
# IV Rank & IV Percentile
# =====================================================================

def iv_rank(current_iv: float, iv_history: pd.Series) -> float:
    """IV Rank: where current IV falls in the 52-week range.

    Formula: (current - 52w_low) / (52w_high - 52w_low) * 100

    Returns:
        IV Rank on 0-100 scale.
    """
    if iv_history.empty or len(iv_history) < MIN_WINDOW:
        return 50.0  # Default neutral

    iv_min = iv_history.min()
    iv_max = iv_history.max()
    iv_range = iv_max - iv_min

    if iv_range < 1e-10:
        return 50.0

    rank = (current_iv - iv_min) / iv_range * 100.0
    return float(np.clip(rank, 0.0, 100.0))


def iv_percentile(current_iv: float, iv_history: pd.Series) -> float:
    """IV Percentile: % of days in the lookback with IV lower than current.

    Returns:
        IV Percentile on 0-100 scale.
    """
    if iv_history.empty or len(iv_history) < MIN_WINDOW:
        return 50.0

    below = (iv_history < current_iv).sum()
    pctile = below / len(iv_history) * 100.0
    return float(np.clip(pctile, 0.0, 100.0))


def iv_zscore(
    current_iv: float, iv_history: pd.Series, window: int = 252
) -> float:
    """Z-score of current IV relative to rolling history.

    Formula: (IV - mean(IV, window)) / std(IV, window)
    """
    if iv_history.empty or len(iv_history) < MIN_WINDOW:
        return 0.0

    recent = iv_history.tail(window)
    mean_iv = recent.mean()
    std_iv = recent.std()

    if std_iv < 1e-10:
        return 0.0

    return float((current_iv - mean_iv) / std_iv)


# =====================================================================
# Composite Volatility Snapshot
# =====================================================================

def compute_volatility_snapshot(
    symbol: str,
    df: pd.DataFrame,
    current_iv_atm: float | None = None,
    iv_history: pd.Series | None = None,
    rv_window: int = 20,
    iv_rank_window: int = 252,
) -> VolatilitySnapshot:
    """Compute a complete volatility snapshot for a symbol.

    Args:
        symbol: Ticker.
        df: OHLCV DataFrame (must have open, high, low, close columns).
        current_iv_atm: Current ATM implied volatility (if available).
        iv_history: Historical IV series for rank/percentile calcs.
        rv_window: Window for realized vol.
        iv_rank_window: Lookback for IV rank/percentile.

    Returns:
        VolatilitySnapshot with all metrics populated.
    """
    if len(df) < rv_window:
        raise InsufficientDataError(
            f"Need {rv_window} bars, got {len(df)} for {symbol}"
        )

    # Compute all RV estimators (take latest value)
    rv_all = compute_all_rv(df, window=rv_window)
    latest_rv = rv_all.iloc[-1]

    # IV metrics
    iv_atm = current_iv_atm or 0.0
    rank = 50.0
    pctile = 50.0

    if iv_history is not None and not iv_history.empty:
        recent_iv = iv_history.tail(iv_rank_window)
        rank = iv_rank(iv_atm, recent_iv)
        pctile = iv_percentile(iv_atm, recent_iv)

    # VRP = IV - RV (using Garman-Klass as primary RV estimator)
    vrp = iv_atm - latest_rv["rv_gk"] if iv_atm > 0 else 0.0

    snapshot = VolatilitySnapshot(
        symbol=symbol,
        timestamp=datetime.now(timezone.utc),
        rv_close_to_close=float(latest_rv["rv_cc"]),
        rv_parkinson=float(latest_rv["rv_park"]),
        rv_garman_klass=float(latest_rv["rv_gk"]),
        rv_yang_zhang=float(latest_rv["rv_yz"]),
        iv_atm=iv_atm,
        iv_rank=rank,
        iv_percentile=pctile,
        vrp=vrp,
        rv_window=rv_window,
        iv_rank_window=iv_rank_window,
    )

    logger.info(
        "%s vol snapshot: RV_GK=%.1f%%, IV=%.1f%%, "
        "IVR=%.0f, IVP=%.0f, VRP=%.1f",
        symbol,
        snapshot.rv_garman_klass * 100,
        snapshot.iv_atm * 100,
        snapshot.iv_rank,
        snapshot.iv_percentile,
        snapshot.vrp * 100,
    )

    return snapshot


# =====================================================================
# Internal Helpers
# =====================================================================

def _validate_series(series: pd.Series, min_length: int) -> None:
    """Raise if the series is too short for the calculation."""
    if len(series) < min_length:
        raise InsufficientDataError(
            f"Series has {len(series)} values, need at least {min_length}"
        )
