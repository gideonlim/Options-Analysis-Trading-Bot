"""Shared test fixtures for all test modules."""

from __future__ import annotations

from datetime import date, datetime, timezone

import numpy as np
import pandas as pd
import pytest

from options_bot.models import (
    Greeks,
    OHLCV,
    OptionContract,
    OptionsChain,
    OptionType,
)


@pytest.fixture
def sample_ohlcv_df() -> pd.DataFrame:
    """Generate 300 days of synthetic OHLCV data with realistic properties.

    Uses geometric Brownian motion with vol clustering to simulate
    realistic equity price behavior for testing vol estimators.
    """
    np.random.seed(42)
    n = 300
    S0 = 450.0
    mu = 0.08 / 252  # ~8% annual drift
    sigma = 0.18 / np.sqrt(252)  # ~18% annual vol

    # Generate returns with mild vol clustering
    returns = np.random.normal(mu, sigma, n)

    # Build close prices
    closes = S0 * np.exp(np.cumsum(returns))

    # Generate realistic OHLC from closes
    daily_range = np.abs(np.random.normal(0, sigma * 0.7, n))
    highs = closes * (1 + daily_range)
    lows = closes * (1 - daily_range)
    opens = closes * (1 + np.random.normal(0, sigma * 0.3, n))

    # Ensure OHLC consistency: low <= open/close <= high
    lows = np.minimum(lows, np.minimum(opens, closes))
    highs = np.maximum(highs, np.maximum(opens, closes))

    # Volume with mean reversion
    volumes = np.random.lognormal(mean=17, sigma=0.5, size=n).astype(int)

    dates = pd.date_range(
        start="2025-01-01", periods=n, freq="B", tz=timezone.utc
    )

    df = pd.DataFrame(
        {
            "open": opens,
            "high": highs,
            "low": lows,
            "close": closes,
            "volume": volumes,
        },
        index=dates,
    )
    df["log_return"] = np.log(df["close"] / df["close"].shift(1))
    return df.dropna()


@pytest.fixture
def sample_options_chain() -> OptionsChain:
    """Synthetic options chain with known properties."""
    contracts = []
    exp = date(2026, 4, 17)  # ~30 DTE from March 2026

    for strike in [440, 445, 450, 455, 460]:
        for opt_type in [OptionType.CALL, OptionType.PUT]:
            iv = 0.20 + (abs(strike - 450) * 0.002)  # Simple smile
            contracts.append(
                OptionContract(
                    symbol=f"SPY260417{'C' if opt_type == OptionType.CALL else 'P'}{strike:08d}",
                    underlying="SPY",
                    option_type=opt_type,
                    strike=float(strike),
                    expiration=exp,
                    bid=2.50 if strike == 450 else 1.00,
                    ask=2.70 if strike == 450 else 1.20,
                    last=2.60 if strike == 450 else 1.10,
                    volume=5000 if strike == 450 else 1000,
                    open_interest=50000 if strike == 450 else 10000,
                    implied_volatility=iv,
                    greeks=Greeks(
                        delta=0.50 if opt_type == OptionType.CALL else -0.50,
                        gamma=0.05,
                        theta=-0.10,
                        vega=0.15,
                    ),
                )
            )

    return OptionsChain(
        underlying="SPY",
        contracts=contracts,
        snapshot_time=datetime.now(timezone.utc),
    )
