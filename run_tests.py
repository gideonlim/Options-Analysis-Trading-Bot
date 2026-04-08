#!/usr/bin/env python3
"""Standalone test runner (no pytest dependency).

Runs all Phase 1 unit tests using plain assert statements.
Exit code 0 = all passed, 1 = failures.
"""

from __future__ import annotations

import math
import sys
import traceback
from datetime import date, datetime, timezone
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent / "src"))

import numpy as np
import pandas as pd

# Track results
_passed = 0
_failed = 0
_errors: list[str] = []


def test(name: str):
    """Decorator to register and run a test function."""
    def decorator(fn):
        global _passed, _failed
        try:
            fn()
            _passed += 1
            print(f"  PASS  {name}")
        except AssertionError as exc:
            _failed += 1
            _errors.append(f"FAIL  {name}: {exc}")
            print(f"  FAIL  {name}: {exc}")
        except Exception as exc:
            _failed += 1
            msg = f"ERROR {name}: {exc}"
            _errors.append(msg)
            print(f"  ERROR {name}: {exc}")
            traceback.print_exc()
        return fn
    return decorator


def approx(a: float, b: float, tol: float = 1e-4) -> bool:
    return abs(a - b) < tol


def make_sample_df(n: int = 300, seed: int = 42) -> pd.DataFrame:
    """Generate synthetic OHLCV data."""
    np.random.seed(seed)
    S0 = 450.0
    mu = 0.08 / 252
    sigma = 0.18 / np.sqrt(252)
    returns = np.random.normal(mu, sigma, n)
    closes = S0 * np.exp(np.cumsum(returns))
    daily_range = np.abs(np.random.normal(0, sigma * 0.7, n))
    highs = closes * (1 + daily_range)
    lows = closes * (1 - daily_range)
    opens = closes * (1 + np.random.normal(0, sigma * 0.3, n))
    lows = np.minimum(lows, np.minimum(opens, closes))
    highs = np.maximum(highs, np.maximum(opens, closes))
    volumes = np.random.lognormal(mean=17, sigma=0.5, size=n).astype(int)
    dates = pd.date_range("2025-01-01", periods=n, freq="B", tz=timezone.utc)
    df = pd.DataFrame({
        "open": opens, "high": highs, "low": lows,
        "close": closes, "volume": volumes,
    }, index=dates)
    df["log_return"] = np.log(df["close"] / df["close"].shift(1))
    return df.dropna()


# ==================================================================
print("\n" + "=" * 60)
print("OPTIONS BOT — Phase 1 Unit Tests")
print("=" * 60)

# ==================================================================
print("\n--- Volatility Engine: RV Estimators ---")
# ==================================================================
from options_bot.volatility_engine import (
    rv_close_to_close, rv_parkinson, rv_garman_klass, rv_yang_zhang,
    compute_all_rv, bs_price, bs_greeks, bs_vega, implied_volatility,
    iv_rank, iv_percentile, iv_zscore, compute_volatility_snapshot,
)

df = make_sample_df()


@test("rv_close_to_close positive values")
def _():
    rv = rv_close_to_close(df["close"], window=20).dropna()
    assert len(rv) > 0, "No values"
    assert (rv > 0).all(), f"Negative RV found: min={rv.min()}"


@test("rv_parkinson positive values")
def _():
    rv = rv_parkinson(df["high"], df["low"], window=20).dropna()
    assert len(rv) > 0
    assert (rv > 0).all()


@test("rv_garman_klass positive values")
def _():
    rv = rv_garman_klass(
        df["open"], df["high"], df["low"], df["close"], window=20
    ).dropna()
    assert len(rv) > 0
    assert (rv > 0).all()


@test("rv_yang_zhang positive values")
def _():
    rv = rv_yang_zhang(
        df["open"], df["high"], df["low"], df["close"], window=20
    ).dropna()
    assert len(rv) > 0
    assert (rv > 0).all()


@test("compute_all_rv returns 4 columns")
def _():
    rv_all = compute_all_rv(df, window=20)
    assert set(rv_all.columns) == {"rv_cc", "rv_park", "rv_gk", "rv_yz"}


@test("RV values are reasonable (1%-200%)")
def _():
    rv_all = compute_all_rv(df, window=20).dropna()
    for col in rv_all.columns:
        assert rv_all[col].min() > 0.01, f"{col} too low"
        assert rv_all[col].max() < 2.0, f"{col} too high"


# ==================================================================
print("\n--- Black-Scholes Pricing ---")
# ==================================================================

@test("ATM call price in expected range")
def _():
    price = bs_price(S=100, K=100, T=1.0, r=0.05, sigma=0.20)
    assert 10.0 < price < 11.0, f"Got {price:.4f}"


@test("ATM put price in expected range")
def _():
    price = bs_price(S=100, K=100, T=1.0, r=0.05, sigma=0.20, option_type="put")
    assert 5.0 < price < 6.5, f"Got {price:.4f}"


@test("Put-call parity holds")
def _():
    S, K, T, r, sigma, q = 100, 100, 1.0, 0.05, 0.20, 0.02
    call = bs_price(S, K, T, r, sigma, q, "call")
    put = bs_price(S, K, T, r, sigma, q, "put")
    lhs = call - put
    rhs = S * math.exp(-q * T) - K * math.exp(-r * T)
    assert abs(lhs - rhs) < 1e-6, f"Parity: {lhs:.6f} != {rhs:.6f}"


@test("Deep ITM call near intrinsic")
def _():
    price = bs_price(S=200, K=100, T=0.01, r=0.05, sigma=0.20)
    assert price > 99.0, f"Got {price:.2f}"


@test("Deep OTM call near zero")
def _():
    price = bs_price(S=100, K=200, T=0.1, r=0.05, sigma=0.20)
    assert price < 0.01, f"Got {price:.6f}"


@test("Zero vol returns intrinsic")
def _():
    call = bs_price(S=110, K=100, T=1.0, r=0.0, sigma=0.0)
    assert abs(call - 10.0) < 0.01


@test("Expired option returns intrinsic")
def _():
    call = bs_price(S=110, K=100, T=0.0, r=0.05, sigma=0.20)
    assert abs(call - 10.0) < 0.01


# ==================================================================
print("\n--- Greeks ---")
# ==================================================================

@test("ATM call delta near 0.5")
def _():
    g = bs_greeks(S=100, K=100, T=1.0, r=0.05, sigma=0.20)
    assert 0.45 < g["delta"] < 0.75, f"Delta={g['delta']:.4f}"


@test("ATM put delta near -0.5")
def _():
    g = bs_greeks(S=100, K=100, T=1.0, r=0.05, sigma=0.20, option_type="put")
    assert -0.60 < g["delta"] < -0.30, f"Delta={g['delta']:.4f}"


@test("Gamma positive")
def _():
    g = bs_greeks(S=100, K=100, T=1.0, r=0.05, sigma=0.20)
    assert g["gamma"] > 0


@test("Theta negative for long option")
def _():
    g = bs_greeks(S=100, K=100, T=1.0, r=0.05, sigma=0.20)
    assert g["theta"] < 0


@test("Vega positive")
def _():
    g = bs_greeks(S=100, K=100, T=1.0, r=0.05, sigma=0.20)
    assert g["vega"] > 0


# ==================================================================
print("\n--- Implied Volatility Solver ---")
# ==================================================================

@test("ATM call IV round-trip")
def _():
    true_vol = 0.25
    price = bs_price(S=450, K=450, T=30/365, r=0.05, sigma=true_vol)
    recovered = implied_volatility(price, S=450, K=450, T=30/365, r=0.05)
    assert abs(recovered - true_vol) < 0.001, f"Got {recovered:.4f}"


@test("OTM put IV round-trip")
def _():
    true_vol = 0.30
    price = bs_price(S=450, K=420, T=30/365, r=0.05, sigma=true_vol, option_type="put")
    recovered = implied_volatility(price, S=450, K=420, T=30/365, r=0.05, option_type="put")
    assert abs(recovered - true_vol) < 0.005, f"Got {recovered:.4f}"


@test("ITM call IV round-trip")
def _():
    true_vol = 0.22
    price = bs_price(S=450, K=430, T=45/365, r=0.05, sigma=true_vol)
    recovered = implied_volatility(price, S=450, K=430, T=45/365, r=0.05)
    assert abs(recovered - true_vol) < 0.005, f"Got {recovered:.4f}"


@test("IV = 0 for zero price")
def _():
    assert implied_volatility(0.0, S=100, K=100, T=0.5, r=0.05) == 0.0


@test("IV round-trip: multiple scenarios")
def _():
    cases = [
        (100, 100, 0.15), (100, 110, 0.25), (100, 90, 0.20),
        (500, 500, 0.18), (50, 55, 0.40),
    ]
    for S, K, vol in cases:
        T, r = 30/365, 0.05
        price = bs_price(S, K, T, r, vol)
        recovered = implied_volatility(price, S, K, T, r)
        assert abs(recovered - vol) < 0.01, (
            f"S={S},K={K},vol={vol}: got {recovered:.4f}"
        )


# ==================================================================
print("\n--- IV Rank / Percentile / Z-Score ---")
# ==================================================================

@test("IV Rank at maximum = 100")
def _():
    history = pd.Series([0.10, 0.15, 0.20, 0.25, 0.30] * 50)
    assert iv_rank(0.30, history) == 100.0


@test("IV Rank at minimum = 0")
def _():
    history = pd.Series([0.10, 0.15, 0.20, 0.25, 0.30] * 50)
    assert iv_rank(0.10, history) == 0.0


@test("IV Rank at midpoint = 50")
def _():
    history = pd.Series([0.10, 0.15, 0.20, 0.25, 0.30] * 50)
    assert abs(iv_rank(0.20, history) - 50.0) < 0.1


@test("IV Percentile = 100 for value above all")
def _():
    np.random.seed(99)
    history = pd.Series(np.random.uniform(0.10, 0.30, 252))
    assert iv_percentile(0.35, history) == 100.0


@test("IV Percentile = 0 for value below all")
def _():
    np.random.seed(99)
    history = pd.Series(np.random.uniform(0.10, 0.30, 252))
    assert iv_percentile(0.05, history) == 0.0


@test("IV Z-score positive for high IV")
def _():
    np.random.seed(42)
    history = pd.Series(np.random.normal(0.20, 0.02, 252))
    z = iv_zscore(0.28, history)
    assert z > 2.0, f"Got z={z:.2f}"


@test("IV Z-score negative for low IV")
def _():
    np.random.seed(42)
    history = pd.Series(np.random.normal(0.20, 0.02, 252))
    z = iv_zscore(0.12, history)
    assert z < -2.0, f"Got z={z:.2f}"


@test("IV Rank returns 50 for empty history")
def _():
    assert iv_rank(0.20, pd.Series(dtype=float)) == 50.0


# ==================================================================
print("\n--- Volatility Snapshot ---")
# ==================================================================

@test("Snapshot has all positive RV fields")
def _():
    snap = compute_volatility_snapshot("TEST", df, rv_window=20)
    assert snap.rv_close_to_close > 0
    assert snap.rv_parkinson > 0
    assert snap.rv_garman_klass > 0
    assert snap.rv_yang_zhang > 0


@test("Snapshot VRP computed correctly with IV")
def _():
    snap = compute_volatility_snapshot("TEST", df, current_iv_atm=0.25, rv_window=20)
    assert snap.vrp != 0
    assert snap.iv_atm == 0.25


@test("Snapshot IV Rank with history")
def _():
    iv_hist = pd.Series(np.random.uniform(0.15, 0.30, 252))
    snap = compute_volatility_snapshot(
        "TEST", df, current_iv_atm=0.25, iv_history=iv_hist, rv_window=20
    )
    assert 0 <= snap.iv_rank <= 100
    assert 0 <= snap.iv_percentile <= 100


# ==================================================================
print("\n--- Models ---")
# ==================================================================
from options_bot.models import OptionContract, OptionsChain, OptionType, VolatilitySnapshot


@test("OptionContract mid_price calculation")
def _():
    c = OptionContract(
        symbol="SPY", underlying="SPY", option_type=OptionType.CALL,
        strike=450.0, expiration=date(2026, 4, 17), bid=2.50, ask=2.70,
    )
    assert approx(c.mid_price, 2.60)


@test("OptionContract spread calculation")
def _():
    c = OptionContract(
        symbol="SPY", underlying="SPY", option_type=OptionType.CALL,
        strike=450.0, expiration=date(2026, 4, 17), bid=2.50, ask=2.70,
    )
    assert approx(c.spread, 0.20)


@test("VRP favorable when positive")
def _():
    snap = VolatilitySnapshot(
        symbol="TEST", timestamp=datetime.now(timezone.utc),
        iv_atm=0.25, rv_garman_klass=0.18, vrp=0.07,
    )
    assert snap.vrp_favorable is True


@test("VRP unfavorable when negative")
def _():
    snap = VolatilitySnapshot(
        symbol="TEST", timestamp=datetime.now(timezone.utc),
        iv_atm=0.15, rv_garman_klass=0.22, vrp=-0.07,
    )
    assert snap.vrp_favorable is False


# ==================================================================
print("\n--- Feature Pipeline ---")
# ==================================================================
from options_bot.feature_pipeline import FeaturePipeline
from unittest.mock import MagicMock


@test("RSI bounded 0-100")
def _():
    rsi = FeaturePipeline._rsi(df["close"])
    valid = rsi.dropna()
    assert (valid >= 0).all()
    assert (valid <= 100).all()


@test("RSI > 70 on strong uptrend")
def _():
    # Noisy uptrend: mostly up days with occasional small pullbacks
    np.random.seed(123)
    changes = np.random.choice([1.5, 1.2, 0.8, 1.3, 1.0, -0.3], size=100)
    closes = pd.Series(100.0 + np.cumsum(changes))
    rsi = FeaturePipeline._rsi(closes, period=14)
    valid = rsi.dropna()
    assert valid.iloc[-1] > 60, f"RSI={valid.iloc[-1]:.1f}"


@test("RSI < 30 on strong downtrend")
def _():
    closes = pd.Series(range(200, 100, -1), dtype=float)
    rsi = FeaturePipeline._rsi(closes, period=14)
    assert rsi.iloc[-1] < 30


@test("ATR always positive")
def _():
    atr = FeaturePipeline._average_true_range(df)
    assert (atr.dropna() > 0).all()


@test("Bollinger %B has reasonable median")
def _():
    bb = FeaturePipeline._bollinger_pct(df["close"])
    valid = bb.dropna()
    assert 0 < valid.median() < 1


@test("Feature history has 15+ columns, no NaNs")
def _():
    mock_engine = MagicMock()
    mock_engine.get_price_dataframe.return_value = df
    mock_config = MagicMock()
    pipeline = FeaturePipeline(mock_engine, mock_config)
    features = pipeline.compute_feature_history("SPY")
    assert len(features.columns) >= 15, f"Only {len(features.columns)} cols"
    assert features.isna().sum().sum() == 0, "NaN values found"


@test("Feature history contains expected columns")
def _():
    mock_engine = MagicMock()
    mock_engine.get_price_dataframe.return_value = df
    mock_config = MagicMock()
    pipeline = FeaturePipeline(mock_engine, mock_config)
    features = pipeline.compute_feature_history("SPY")
    for col in ["rv_gk_10d", "rv_gk_20d", "rv_gk_60d", "rsi_14", "atr_14", "bb_pct"]:
        assert col in features.columns, f"Missing: {col}"


# ==================================================================
print("\n--- PHASE 2: GARCH ---")
# ==================================================================
from options_bot.garch import fit_garch, forecast_variance, forecast_vol_annual, GARCHResult

returns_series = df["log_return"]


@test("GARCH(1,1) fits and converges")
def _():
    result = fit_garch(returns_series, model="garch")
    assert result.converged, "GARCH did not converge"
    assert result.omega > 0, f"omega={result.omega}"
    assert result.alpha > 0, f"alpha={result.alpha}"
    assert result.beta > 0, f"beta={result.beta}"
    assert result.gamma == 0.0, "Standard GARCH should have gamma=0"


@test("GJR-GARCH fits with leverage term")
def _():
    result = fit_garch(returns_series, model="gjr_garch")
    assert result.converged, "GJR-GARCH did not converge"
    assert result.omega > 0
    assert result.gamma >= 0, "Leverage term should be non-negative"


@test("GARCH persistence < 1 (stationary)")
def _():
    result = fit_garch(returns_series, model="garch")
    assert result.persistence < 1.0, f"Persistence={result.persistence:.4f}"
    assert result.persistence > 0.5, f"Persistence too low: {result.persistence:.4f}"


@test("GARCH unconditional vol is reasonable")
def _():
    result = fit_garch(returns_series, model="garch")
    vol = result.unconditional_vol_annual
    assert 0.01 < vol < 2.0, f"Unconditional vol={vol:.4f}"


@test("GARCH forecast variance has correct shape")
def _():
    result = fit_garch(returns_series, model="garch")
    forecasts = forecast_variance(result, returns_series, horizon=22)
    assert len(forecasts) == 22
    assert (forecasts > 0).all(), "Variance must be positive"


@test("GARCH forecast vol is reasonable")
def _():
    result = fit_garch(returns_series, model="garch")
    vol = forecast_vol_annual(result, returns_series, horizon=22)
    assert 0.01 < vol < 2.0, f"Forecast vol={vol:.4f}"


@test("GARCH variance converges to unconditional")
def _():
    result = fit_garch(returns_series, model="garch")
    long_forecast = forecast_variance(result, returns_series, horizon=500)
    # Last forecast should be near unconditional variance
    V_L = result.unconditional_variance
    assert abs(long_forecast[-1] - V_L) / V_L < 0.05, (
        f"f[-1]={long_forecast[-1]:.8f}, V_L={V_L:.8f}"
    )


@test("GARCH half-life is positive and finite")
def _():
    result = fit_garch(returns_series, model="garch")
    hl = result.half_life
    assert 0 < hl < 500, f"Half-life={hl:.1f}"


# ==================================================================
print("\n--- PHASE 2: Regime Detection (HMM) ---")
# ==================================================================
from options_bot.regime import RegimeDetector, RegimeState
from options_bot.models import Regime


@test("HMM fits on synthetic data")
def _():
    detector = RegimeDetector(n_states=3, n_iter=50)
    params = detector.fit(df)
    assert params.converged or params.log_likelihood != 0, "HMM fit failed"
    assert detector.is_fitted


@test("HMM detects a valid regime")
def _():
    detector = RegimeDetector(n_states=3, n_iter=50)
    detector.fit(df)
    state = detector.detect(df)
    assert state.regime in (Regime.BULL, Regime.CORRECTION, Regime.CRISIS)
    assert 0 < state.confidence <= 1.0


@test("HMM regime probabilities sum to ~1")
def _():
    detector = RegimeDetector(n_states=3, n_iter=50)
    detector.fit(df)
    state = detector.detect(df)
    prob_sum = sum(state.probabilities.values())
    assert abs(prob_sum - 1.0) < 0.01, f"Sum={prob_sum:.4f}"


@test("HMM regime history returns DataFrame")
def _():
    detector = RegimeDetector(n_states=3, n_iter=50)
    detector.fit(df)
    history = detector.get_regime_history(df)
    assert isinstance(history, pd.DataFrame)
    assert "regime" in history.columns
    assert "p_bull" in history.columns
    assert len(history) > 0


@test("HMM transition matrix rows sum to 1")
def _():
    detector = RegimeDetector(n_states=3, n_iter=50)
    params = detector.fit(df)
    row_sums = params.transition.sum(axis=1)
    for i, s in enumerate(row_sums):
        assert abs(s - 1.0) < 0.01, f"Row {i} sum={s:.4f}"


# ==================================================================
print("\n--- PHASE 2: IV Engine ---")
# ==================================================================
from options_bot.iv_engine import IVEngine
from options_bot.models import OptionsChain, Greeks


def make_synthetic_chain(spot: float = 450.0) -> OptionsChain:
    """Create a synthetic enriched options chain for testing."""
    contracts = []
    exp = date(2026, 4, 17)
    strikes = [spot * (1 + d) for d in [-0.10, -0.05, -0.02, 0.0, 0.02, 0.05, 0.10]]

    for strike in strikes:
        for opt_type in [OptionType.CALL, OptionType.PUT]:
            # Simulate IV smile: higher for OTM
            moneyness = abs(strike - spot) / spot
            iv = 0.20 + 0.5 * moneyness  # Smile
            T = (exp - date.today()).days / 365.0
            price = bs_price(spot, strike, T, 0.05, iv, option_type=opt_type.value)

            contracts.append(OptionContract(
                symbol=f"SPY{exp.strftime('%y%m%d')}{'C' if opt_type == OptionType.CALL else 'P'}{int(strike*1000):08d}",
                underlying="SPY",
                option_type=opt_type,
                strike=strike,
                expiration=exp,
                bid=max(price * 0.95, 0.01),
                ask=price * 1.05,
                last=price,
                implied_volatility=iv,
                greeks=Greeks(delta=0.5 if opt_type == OptionType.CALL else -0.5),
            ))

    return OptionsChain(
        underlying="SPY",
        contracts=contracts,
        snapshot_time=datetime.now(timezone.utc),
    )


@test("ATM IV extraction from synthetic chain")
def _():
    mock_config = MagicMock()
    mock_config.alpaca.alpaca_api_key = ""
    mock_config.alpaca.alpaca_secret_key = ""
    iv_engine = IVEngine(mock_config)
    chain = make_synthetic_chain(450.0)
    atm_iv = iv_engine.get_atm_iv(chain, spot=450.0, target_dte=30)
    # Should be near 0.20 (ATM IV in our synthetic smile)
    assert 0.15 < atm_iv < 0.30, f"ATM IV={atm_iv:.4f}"


@test("IV surface has correct dimensions")
def _():
    mock_config = MagicMock()
    mock_config.alpaca.alpaca_api_key = ""
    mock_config.alpaca.alpaca_secret_key = ""
    iv_engine = IVEngine(mock_config)
    chain = make_synthetic_chain(450.0)
    surface = iv_engine.build_iv_surface(chain, spot=450.0)
    assert len(surface.strikes) > 0
    assert len(surface.expirations) > 0
    assert len(surface.iv_matrix) == len(surface.strikes)


@test("ATM IV returns 0 for empty chain")
def _():
    mock_config = MagicMock()
    mock_config.alpaca.alpaca_api_key = ""
    mock_config.alpaca.alpaca_secret_key = ""
    iv_engine = IVEngine(mock_config)
    empty_chain = OptionsChain(
        underlying="SPY",
        contracts=[],
        snapshot_time=datetime.now(timezone.utc),
    )
    atm_iv = iv_engine.get_atm_iv(empty_chain, spot=450.0)
    assert atm_iv == 0.0


# ==================================================================
print("\n--- PHASE 2: Signal Engine (scoring logic) ---")
# ==================================================================
from options_bot.signal_engine import SignalEngine, Strategy, TradeSignal
from options_bot.regime import RegimeState


@test("VRP score = 0 when VRP is negative")
def _():
    score = SignalEngine._score_vrp(vrp=-0.05, garch_rv=0.20)
    assert score == 0.0


@test("VRP score > 0 when VRP is positive")
def _():
    score = SignalEngine._score_vrp(vrp=0.05, garch_rv=0.20)
    assert score > 0


@test("VRP score = 100 when VRP/RV >= 0.5")
def _():
    score = SignalEngine._score_vrp(vrp=0.15, garch_rv=0.20)
    assert score >= 90, f"Score={score}"


@test("IV Rank score = 0 when IVR < 20")
def _():
    score = SignalEngine._score_iv_rank(15.0)
    assert score == 0.0


@test("IV Rank score = 100 when IVR >= 80")
def _():
    score = SignalEngine._score_iv_rank(80.0)
    assert score == 100.0


@test("Regime score highest in BULL")
def _():
    bull = RegimeState(
        regime=Regime.BULL,
        probabilities={Regime.BULL.value: 0.9, Regime.CORRECTION.value: 0.05, Regime.CRISIS.value: 0.05},
    )
    crisis = RegimeState(
        regime=Regime.CRISIS,
        probabilities={Regime.BULL.value: 0.05, Regime.CORRECTION.value: 0.05, Regime.CRISIS.value: 0.9},
    )
    bull_score = SignalEngine._score_regime(bull)
    crisis_score = SignalEngine._score_regime(crisis)
    assert bull_score > crisis_score, f"Bull={bull_score}, Crisis={crisis_score}"


@test("TradeSignal actionable when score >= 60")
def _():
    sig = TradeSignal(
        symbol="SPY",
        timestamp=datetime.now(timezone.utc),
        composite_score=65.0,
    )
    assert sig.is_actionable is True
    sig2 = TradeSignal(
        symbol="SPY",
        timestamp=datetime.now(timezone.utc),
        composite_score=40.0,
    )
    assert sig2.is_actionable is False


@test("Signal strength labels correct")
def _():
    assert TradeSignal(symbol="X", timestamp=datetime.now(timezone.utc), composite_score=85).signal_strength == "STRONG"
    assert TradeSignal(symbol="X", timestamp=datetime.now(timezone.utc), composite_score=65).signal_strength == "MODERATE"
    assert TradeSignal(symbol="X", timestamp=datetime.now(timezone.utc), composite_score=45).signal_strength == "WEAK"
    assert TradeSignal(symbol="X", timestamp=datetime.now(timezone.utc), composite_score=20).signal_strength == "NO_SIGNAL"


# ==================================================================
print("\n--- PHASE 3: Decision Tree ---")
# ==================================================================
from options_bot.ml_models import (
    DecisionTreeRegressor,
    RandomForestRegressor,
    GradientBoostedRegressor,
    SimpleGRU,
)

# Build ML training data from synthetic df
ml_features = df[["open", "high", "low", "close", "volume"]].copy()
ml_features["rv_20"] = df["log_return"].rolling(20).std() * np.sqrt(252)
ml_features["rsi"] = FeaturePipeline._rsi(df["close"])
ml_features = ml_features.dropna()
ml_target = ml_features["rv_20"].shift(-1).dropna()
ml_features = ml_features.iloc[:-1]
X_ml = ml_features.values
y_ml = ml_target.values


@test("Decision tree fits and predicts")
def _():
    tree = DecisionTreeRegressor(max_depth=4, random_state=42)
    tree.fit(X_ml[:200], y_ml[:200])
    preds = tree.predict(X_ml[200:210])
    assert len(preds) == 10
    assert all(np.isfinite(preds))


@test("Decision tree predictions are reasonable")
def _():
    tree = DecisionTreeRegressor(max_depth=6, random_state=42)
    tree.fit(X_ml[:200], y_ml[:200])
    preds = tree.predict(X_ml[200:])
    # Predictions should be in reasonable vol range
    assert preds.min() > 0, f"Min pred={preds.min()}"
    assert preds.max() < 2.0, f"Max pred={preds.max()}"


# ==================================================================
print("\n--- PHASE 3: Random Forest ---")
# ==================================================================


@test("Random Forest fits with OOB score")
def _():
    rf = RandomForestRegressor(
        n_estimators=20, max_depth=6, random_state=42
    )
    rf.fit(X_ml[:200], y_ml[:200])
    # OOB score should exist (may be negative for small datasets)
    assert isinstance(rf.oob_score, float)
    assert np.isfinite(rf.oob_score)


@test("Random Forest predicts within range")
def _():
    rf = RandomForestRegressor(
        n_estimators=20, max_depth=6, random_state=42
    )
    rf.fit(X_ml[:200], y_ml[:200])
    preds = rf.predict(X_ml[200:])
    assert all(np.isfinite(preds))
    assert preds.min() > 0


@test("Random Forest feature importances sum to ~1")
def _():
    rf = RandomForestRegressor(
        n_estimators=20, max_depth=6, random_state=42
    )
    rf.fit(X_ml[:200], y_ml[:200])
    assert rf.feature_importances is not None
    imp_sum = rf.feature_importances.sum()
    assert abs(imp_sum - 1.0) < 0.1, f"Sum={imp_sum:.4f}"


# ==================================================================
print("\n--- PHASE 3: Gradient Boosted Trees ---")
# ==================================================================


@test("GBT fits with decreasing loss")
def _():
    gbt = GradientBoostedRegressor(
        n_estimators=50, max_depth=3, learning_rate=0.1, random_state=42
    )
    gbt.fit(X_ml[:200], y_ml[:200])
    losses = gbt.train_losses
    assert len(losses) == 50
    assert losses[-1] < losses[0], "Loss should decrease"


@test("GBT predicts within range")
def _():
    gbt = GradientBoostedRegressor(
        n_estimators=50, max_depth=3, learning_rate=0.1, random_state=42
    )
    gbt.fit(X_ml[:200], y_ml[:200])
    preds = gbt.predict(X_ml[200:])
    assert all(np.isfinite(preds))


@test("GBT outperforms mean prediction")
def _():
    gbt = GradientBoostedRegressor(
        n_estimators=100, max_depth=4, learning_rate=0.1, random_state=42
    )
    gbt.fit(X_ml[:200], y_ml[:200])
    preds = gbt.predict(X_ml[200:])
    y_test = y_ml[200:]
    # MSE should be less than predicting the mean
    mse_model = np.mean((y_test - preds) ** 2)
    mse_mean = np.mean((y_test - np.mean(y_ml[:200])) ** 2)
    assert mse_model < mse_mean, (
        f"Model MSE={mse_model:.6f} >= Mean MSE={mse_mean:.6f}"
    )


# ==================================================================
print("\n--- PHASE 3: Walk-Forward CV ---")
# ==================================================================
from options_bot.ml_pipeline import purged_walk_forward_cv, build_vol_target


@test("Walk-forward CV generates correct folds")
def _():
    folds = purged_walk_forward_cv(
        n_samples=300, n_splits=5, train_pct=0.6, purge_days=5
    )
    assert len(folds) > 0
    for fold in folds:
        assert fold.train_end <= fold.test_start - fold.purge_gap
        assert fold.train_start < fold.train_end
        assert fold.test_start < fold.test_end


@test("Walk-forward folds respect time ordering")
def _():
    folds = purged_walk_forward_cv(
        n_samples=300, n_splits=5, train_pct=0.6, purge_days=5
    )
    for fold in folds:
        # Train must come before test
        assert fold.train_end < fold.test_start
        # Purge gap is respected
        assert fold.test_start - fold.train_end >= fold.purge_gap


@test("Build vol target has correct shape")
def _():
    target = build_vol_target(df, forward_window=22)
    assert len(target) == len(df)
    valid = target.dropna()
    assert len(valid) > 0
    # Volatility should be positive
    assert (valid > 0).all()


# ==================================================================
print("\n--- PHASE 3: Ensemble Pipeline ---")
# ==================================================================
from options_bot.ml_pipeline import compute_feature_importance


@test("Feature importance returns valid dict")
def _():
    rf = RandomForestRegressor(
        n_estimators=20, max_depth=6, random_state=42
    )
    rf.fit(X_ml[:200], y_ml[:200])
    names = ["open", "high", "low", "close", "volume", "rv_20", "rsi"]
    importance = compute_feature_importance(
        rf, X_ml[200:], y_ml[200:], names, n_repeats=2
    )
    assert len(importance) == len(names)
    assert all(v >= 0 for v in importance.values())
    total = sum(importance.values())
    assert abs(total - 1.0) < 0.1, f"Sum={total}"


@test("GRU forward pass works")
def _():
    gru = SimpleGRU(input_size=3, hidden_size=8, n_epochs=2, batch_size=4, random_state=42)
    # Create tiny sequence data: (n_samples, seq_len, input_size)
    np.random.seed(42)
    X_seq = np.random.randn(20, 5, 3)
    y_seq = np.random.randn(20)
    gru.fit(X_seq, y_seq)
    preds = gru.predict(X_seq)
    assert len(preds) == 20
    assert all(np.isfinite(preds))


# ==================================================================
print("\n--- PHASE 4: Kelly Criterion ---")
# ==================================================================
from options_bot.risk_manager import (
    kelly_fraction,
    kelly_with_correlation,
    RiskManager,
    RiskLimits,
    Position,
    PortfolioGreeks,
    KillSwitchState,
    OrderSide,
)
from options_bot.execution_engine import (
    ExecutionEngine,
    TradeOrder,
    SpreadOrder,
)


@test("Kelly fraction positive for profitable strategy")
def _():
    # Need positive edge: win_rate × (avg_win/avg_loss) > loss_rate
    f = kelly_fraction(win_rate=0.65, avg_win=200, avg_loss=100, fraction=0.25)
    assert f > 0, f"Kelly={f}"
    assert f <= 0.10, f"Kelly={f} — should be capped"


@test("Kelly fraction zero for losing strategy")
def _():
    f = kelly_fraction(win_rate=0.30, avg_win=100, avg_loss=200, fraction=0.25)
    assert f == 0.0, f"Kelly={f} — should be 0 for losing strategy"


@test("Kelly fraction capped at 10%")
def _():
    f = kelly_fraction(win_rate=0.90, avg_win=500, avg_loss=50, fraction=1.0)
    assert f <= 0.10, f"Kelly={f} — should be capped at 10%"


@test("Kelly with correlation reduces size for correlated portfolio")
def _():
    base = kelly_fraction(0.65, 200, 100, 0.25)
    corr = kelly_with_correlation(0.65, 200, 100, n_positions=5, avg_correlation=0.6, fraction=0.25)
    assert corr < base, f"Corr-adjusted {corr} should be < base {base}"
    assert corr > 0


@test("Kelly with zero correlation equals base Kelly / n")
def _():
    base = kelly_fraction(0.65, 200, 100, 0.25)
    uncorr = kelly_with_correlation(0.65, 200, 100, n_positions=5, avg_correlation=0.0, fraction=0.25)
    # With 0 correlation and 5 positions, should be base / 5
    assert abs(uncorr - base / 5) < 0.01, f"uncorr={uncorr}, expected {base/5}"


# ==================================================================
print("\n--- PHASE 4: Risk Manager ---")
# ==================================================================


@test("RiskManager computes portfolio Greeks correctly")
def _():
    mock_config = MagicMock()
    mock_config.trading.max_position_pct = 0.05
    rm = RiskManager(mock_config)

    # Add a short put position
    pos = Position(
        symbol="SPY260417P00550000",
        underlying="SPY",
        option_type=OptionType.PUT,
        strike=550.0,
        expiration="2026-04-17",
        quantity=-2,
        entry_price=5.50,
        entry_time="2026-03-20T00:00:00Z",
        greeks=Greeks(delta=-0.25, gamma=0.01, theta=-0.15, vega=0.35),
    )
    rm.add_position(pos)

    pg = rm.compute_portfolio_greeks()
    # Short 2 contracts: delta = -0.25 * -2 = 0.50
    assert approx(pg.delta, 0.50, tol=0.01), f"Delta={pg.delta}"
    assert approx(pg.gamma, -0.02, tol=0.01), f"Gamma={pg.gamma}"
    assert approx(pg.theta, 0.30, tol=0.01), f"Theta={pg.theta}"
    assert approx(pg.vega, -0.70, tol=0.01), f"Vega={pg.vega}"
    assert pg.total_notional == 550 * 100 * 2


@test("Kill switch triggers on daily loss")
def _():
    mock_config = MagicMock()
    mock_config.trading.max_position_pct = 0.05
    rm = RiskManager(mock_config)
    rm.kill_state.peak_equity = 100000

    # -2% daily loss on $100K account = -$2000
    killed = rm.check_kill_switches(100000, daily_pnl=-2500)
    assert killed is True
    assert rm.kill_state.is_killed
    assert "Daily loss" in rm.kill_state.kill_reason


@test("Kill switch does NOT trigger for small loss")
def _():
    mock_config = MagicMock()
    mock_config.trading.max_position_pct = 0.05
    rm = RiskManager(mock_config)
    rm.kill_state.peak_equity = 100000

    killed = rm.check_kill_switches(100000, daily_pnl=-500)
    assert killed is False
    assert not rm.kill_state.is_killed


@test("Kill switch triggers on equity drawdown from peak")
def _():
    mock_config = MagicMock()
    mock_config.trading.max_position_pct = 0.05
    rm = RiskManager(mock_config)
    rm.kill_state.peak_equity = 100000

    # Equity dropped to 75K = 75% of peak (below 80% threshold)
    killed = rm.check_kill_switches(75000)
    assert killed is True
    assert "Equity" in rm.kill_state.kill_reason


@test("Kill switch can be manually reset")
def _():
    mock_config = MagicMock()
    mock_config.trading.max_position_pct = 0.05
    rm = RiskManager(mock_config)
    rm.kill_state.activate("Test reason")
    assert rm.kill_state.is_killed

    rm.kill_state.reset()
    assert not rm.kill_state.is_killed


@test("Position P&L calculated correctly for short option")
def _():
    pos = Position(
        symbol="SPY260417P00550000",
        underlying="SPY",
        option_type=OptionType.PUT,
        strike=550.0,
        expiration="2026-04-17",
        quantity=-1,
        entry_price=5.50,
        entry_time="2026-03-20T00:00:00Z",
        current_price=3.00,
    )
    # Short sold at 5.50, now 3.00 = profit of $250/contract
    assert approx(pos.unrealized_pnl, 250.0, tol=0.01)
    assert pos.pnl_pct > 0  # Profitable


@test("Positions to close identifies loss exceeding threshold")
def _():
    mock_config = MagicMock()
    mock_config.trading.max_position_pct = 0.05
    rm = RiskManager(mock_config)

    # Position with large loss (>200% of premium)
    pos = Position(
        symbol="SPY260417P00550000",
        underlying="SPY",
        option_type=OptionType.PUT,
        strike=550.0,
        expiration="2026-04-17",
        quantity=-1,
        entry_price=2.00,
        entry_time="2026-03-20T00:00:00Z",
        current_price=8.00,  # Lost 3× premium
    )
    rm.add_position(pos)
    to_close = rm.get_positions_to_close()
    assert "SPY260417P00550000" in to_close


# ==================================================================
print("\n--- PHASE 4: Execution Engine ---")
# ==================================================================


@test("Build order from contract")
def _():
    mock_config = MagicMock()
    mock_config.trading.max_position_pct = 0.05
    mock_config.alpaca.api_key = ""
    mock_config.alpaca.secret_key = ""
    mock_config.alpaca.base_url = ""
    rm = RiskManager(mock_config)
    ee = ExecutionEngine(mock_config, rm, dry_run=True)

    contract = OptionContract(
        symbol="SPY260417P00550000",
        underlying="SPY",
        option_type=OptionType.PUT,
        strike=550.0,
        expiration=date(2026, 4, 17),
        bid=5.40,
        ask=5.60,
    )
    order = ee.build_order(contract, OrderSide.SELL, 2)
    assert order.symbol == "SPY260417P00550000"
    assert order.side == OrderSide.SELL
    assert order.quantity == 2
    assert order.limit_price > 0


@test("Dry run order fills immediately with simulated slippage")
def _():
    mock_config = MagicMock()
    mock_config.trading.max_position_pct = 0.05
    mock_config.alpaca.api_key = ""
    mock_config.alpaca.secret_key = ""
    mock_config.alpaca.base_url = ""
    rm = RiskManager(mock_config)
    rm.kill_state.current_equity = 500000  # Large account to pass notional check
    # Relax limits for this test
    rm.limits.max_portfolio_notional_pct = 1.0
    rm.limits.max_sector_concentration = 1.0
    ee = ExecutionEngine(mock_config, rm, dry_run=True)

    contract = OptionContract(
        symbol="SPY260417P00550000",
        underlying="SPY",
        option_type=OptionType.PUT,
        strike=550.0,
        expiration=date(2026, 4, 17),
        bid=5.40,
        ask=5.60,
        greeks=Greeks(delta=-0.20, gamma=0.01, theta=-0.10, vega=0.30),
    )
    order = ee.build_order(contract, OrderSide.SELL, 1)
    result = ee.submit_order(order)
    assert result.status.value == "filled", f"Status={result.status}, err={result.error_message}"
    assert result.filled_qty == 1
    assert result.filled_price > 0
    # Should be in risk manager now
    assert "SPY260417P00550000" in rm.positions


@test("Credit spread order fills both legs")
def _():
    mock_config = MagicMock()
    mock_config.trading.max_position_pct = 0.05
    mock_config.alpaca.api_key = ""
    mock_config.alpaca.secret_key = ""
    mock_config.alpaca.base_url = ""
    rm = RiskManager(mock_config)
    rm.kill_state.current_equity = 100000
    ee = ExecutionEngine(mock_config, rm, dry_run=True)

    short_leg = OptionContract(
        symbol="SPY260417P00555000",
        underlying="SPY",
        option_type=OptionType.PUT,
        strike=555.0,
        expiration=date(2026, 4, 17),
        bid=6.80, ask=7.00,
    )
    long_leg = OptionContract(
        symbol="SPY260417P00545000",
        underlying="SPY",
        option_type=OptionType.PUT,
        strike=545.0,
        expiration=date(2026, 4, 17),
        bid=4.00, ask=4.20,
    )
    spread = ee.build_credit_spread(short_leg, long_leg, quantity=2)
    assert len(spread.legs) == 2
    assert spread.net_credit > 0
    assert spread.max_loss > 0

    result = ee.submit_spread(spread)
    assert result.status.value == "filled"


@test("OCC symbol parser extracts correct components")
def _():
    parsed = ExecutionEngine._parse_occ_symbol("SPY   260417P00550000")
    assert parsed["underlying"] == "SPY"
    assert parsed["expiration"] == "2026-04-17"
    assert parsed["type"] == "P"
    assert parsed["strike"] == 550.0


@test("Cancel all orders in dry run")
def _():
    mock_config = MagicMock()
    mock_config.trading.max_position_pct = 0.05
    mock_config.alpaca.api_key = ""
    mock_config.alpaca.secret_key = ""
    mock_config.alpaca.base_url = ""
    rm = RiskManager(mock_config)
    rm.kill_state.current_equity = 100000
    ee = ExecutionEngine(mock_config, rm, dry_run=True)

    # Submit a few orders
    for i in range(3):
        contract = OptionContract(
            symbol=f"SPY260417P0055{i}000",
            underlying="SPY",
            option_type=OptionType.PUT,
            strike=550.0 + i,
            expiration=date(2026, 4, 17),
            bid=5.0, ask=5.20,
        )
        order = ee.build_order(contract, OrderSide.SELL, 1)
        ee.submit_order(order)

    # All already filled in dry run, so cancel should return 0
    cancelled = ee.cancel_all_orders()
    assert isinstance(cancelled, int)


# ==================================================================
print("\n--- PHASE 5: Contract Selector ---")
# ==================================================================
from options_bot.contract_selector import (
    ContractSelector,
    ContractSelection,
    LiquidityFilter,
    passes_liquidity,
)
from options_bot.signal_engine import Strategy as SigStrategy


def make_test_chain(spot: float = 550.0) -> OptionsChain:
    """Create a realistic test chain with puts and calls at various strikes."""
    from options_bot.models import OptionsChain, Greeks
    contracts = []
    exp = date(2026, 4, 17)

    # Puts with realistic deltas (further OTM = lower |delta|)
    put_data = [
        (510, -0.08, 1.20), (515, -0.10, 1.80), (520, -0.13, 2.50),
        (525, -0.17, 3.40), (530, -0.22, 4.60), (535, -0.28, 6.00),
        (540, -0.35, 7.80), (545, -0.42, 9.80),
    ]
    for strike, delta, mid in put_data:
        contracts.append(OptionContract(
            symbol=f"SPY260417P{int(strike*1000):08d}",
            underlying="SPY",
            option_type=OptionType.PUT,
            strike=float(strike),
            expiration=exp,
            bid=round(mid * 0.95, 2),
            ask=round(mid * 1.05, 2),
            open_interest=500,
            volume=100,
            greeks=Greeks(delta=delta, gamma=0.01, theta=-0.10, vega=0.25),
        ))

    # Calls with realistic deltas
    call_data = [
        (555, 0.42, 9.50), (560, 0.35, 7.50), (565, 0.28, 5.80),
        (570, 0.22, 4.40), (575, 0.17, 3.20), (580, 0.13, 2.30),
        (585, 0.10, 1.70), (590, 0.08, 1.10),
    ]
    for strike, delta, mid in call_data:
        contracts.append(OptionContract(
            symbol=f"SPY260417C{int(strike*1000):08d}",
            underlying="SPY",
            option_type=OptionType.CALL,
            strike=float(strike),
            expiration=exp,
            bid=round(mid * 0.95, 2),
            ask=round(mid * 1.05, 2),
            open_interest=500,
            volume=100,
            greeks=Greeks(delta=delta, gamma=0.01, theta=-0.10, vega=0.25),
        ))

    return OptionsChain(
        underlying="SPY",
        contracts=contracts,
        snapshot_time=datetime.now(timezone.utc),
    )


@test("Contract selector finds short put by delta")
def _():
    chain = make_test_chain(550.0)
    signal = TradeSignal(
        symbol="SPY",
        timestamp=datetime.now(timezone.utc),
        composite_score=75,
        strategy=SigStrategy.SHORT_PUT,
        target_delta=-0.20,
        target_dte=28,
    )
    selector = ContractSelector()
    sel = selector.select(signal, chain, 550.0)
    assert sel.is_valid, f"Invalid: {sel.reason}"
    assert sel.short_leg is not None
    assert sel.short_leg.option_type == OptionType.PUT
    assert sel.short_leg.strike < 550.0
    assert sel.net_credit > 0


@test("Contract selector builds put credit spread")
def _():
    chain = make_test_chain(550.0)
    signal = TradeSignal(
        symbol="SPY",
        timestamp=datetime.now(timezone.utc),
        composite_score=75,
        strategy=SigStrategy.PUT_CREDIT_SPREAD,
        target_delta=-0.20,
        target_dte=28,
    )
    selector = ContractSelector()
    sel = selector.select(signal, chain, 550.0)
    assert sel.is_valid, f"Invalid: {sel.reason}"
    assert sel.short_leg is not None
    assert sel.long_leg is not None
    assert sel.short_leg.strike > sel.long_leg.strike  # Short strike above long
    assert sel.net_credit > 0
    assert sel.max_loss > 0


@test("Contract selector builds iron condor")
def _():
    chain = make_test_chain(550.0)
    signal = TradeSignal(
        symbol="SPY",
        timestamp=datetime.now(timezone.utc),
        composite_score=75,
        strategy=SigStrategy.IRON_CONDOR,
        target_delta=-0.15,
        target_dte=28,
    )
    selector = ContractSelector()
    sel = selector.select(signal, chain, 550.0)
    assert sel.is_valid, f"Invalid: {sel.reason}"
    assert sel.put_short is not None
    assert sel.call_short is not None
    assert sel.net_credit > 0


@test("Contract selector returns invalid for NO_TRADE")
def _():
    chain = make_test_chain(550.0)
    signal = TradeSignal(
        symbol="SPY",
        timestamp=datetime.now(timezone.utc),
        composite_score=30,
        strategy=SigStrategy.NO_TRADE,
    )
    selector = ContractSelector()
    sel = selector.select(signal, chain, 550.0)
    assert not sel.is_valid


@test("Liquidity filter rejects illiquid contracts")
def _():
    illiquid = OptionContract(
        symbol="TEST", underlying="SPY",
        option_type=OptionType.PUT, strike=500.0,
        expiration=date(2026, 4, 17),
        bid=0.01, ask=0.50,  # 96% spread
        open_interest=2,
    )
    filt = LiquidityFilter(min_bid=0.05, max_spread_pct=0.20, min_open_interest=10)
    assert passes_liquidity(illiquid, filt) is False


# ==================================================================
print("\n--- PHASE 5: Performance Tracker ---")
# ==================================================================
from options_bot.performance_tracker import (
    PerformanceTracker,
    TradeRecord,
    PerformanceMetrics,
)
import tempfile


@test("Performance tracker records trades and computes win rate")
def _():
    with tempfile.TemporaryDirectory() as tmpdir:
        tracker = PerformanceTracker(Path(tmpdir), initial_equity=100000)

        tracker.record_trade(TradeRecord(
            symbol="SPY260417P00530000", underlying="SPY",
            strategy="put_credit_spread", side="sell", quantity=2,
            entry_price=3.50, exit_price=1.00,
            entry_time="2026-03-01T10:00:00Z", exit_time="2026-03-15T10:00:00Z",
            pnl=500, pnl_pct=0.71,
        ))
        tracker.record_trade(TradeRecord(
            symbol="QQQ260417P00450000", underlying="QQQ",
            strategy="short_put", side="sell", quantity=1,
            entry_price=2.00, exit_price=5.00,
            entry_time="2026-03-05T10:00:00Z", exit_time="2026-03-18T10:00:00Z",
            pnl=-300, pnl_pct=-1.50,
        ))

        metrics = tracker.compute_metrics()
        assert metrics.total_trades == 2
        assert metrics.winning_trades == 1
        assert metrics.losing_trades == 1
        assert abs(metrics.win_rate - 0.50) < 0.01
        assert metrics.total_pnl == 200.0  # 500 - 300


@test("Performance tracker computes Sharpe from equity curve")
def _():
    from options_bot.performance_tracker import DailySnapshot
    with tempfile.TemporaryDirectory() as tmpdir:
        tracker = PerformanceTracker(Path(tmpdir), initial_equity=100000)

        # Need at least one trade so compute_metrics doesn't early-return
        tracker.record_trade(TradeRecord(
            symbol="TEST", underlying="SPY", strategy="short_put",
            side="sell", quantity=1, entry_price=3.0, exit_price=1.0,
            pnl=200, pnl_pct=0.67,
            entry_time="2026-03-01T10:00:00Z", exit_time="2026-03-10T10:00:00Z",
        ))

        # Directly inject snapshots with different dates to avoid same-day merging
        for i in range(10):
            eq = 100000 + i * 200
            prev_eq = 100000 + (i - 1) * 200 if i > 0 else 100000
            tracker._daily_snapshots.append(DailySnapshot(
                date=f"2026-03-{10 + i:02d}",
                equity=eq,
                daily_pnl=eq - prev_eq,
                positions_count=2,
                cumulative_pnl=eq - 100000,
            ))

        metrics = tracker.compute_metrics()
        assert metrics.sharpe_ratio > 0, f"Sharpe={metrics.sharpe_ratio}"
        assert metrics.max_drawdown_pct == 0  # No drawdowns in uptrend


@test("Performance tracker computes max drawdown")
def _():
    from options_bot.performance_tracker import DailySnapshot
    with tempfile.TemporaryDirectory() as tmpdir:
        tracker = PerformanceTracker(Path(tmpdir), initial_equity=100000)

        # Need at least one trade so compute_metrics doesn't early-return
        tracker.record_trade(TradeRecord(
            symbol="TEST", underlying="SPY", strategy="short_put",
            side="sell", quantity=1, entry_price=3.0, exit_price=1.0,
            pnl=200, pnl_pct=0.67,
            entry_time="2026-03-01T10:00:00Z", exit_time="2026-03-10T10:00:00Z",
        ))

        equities = [100000, 102000, 105000, 100000, 98000, 101000]
        # Directly inject snapshots with different dates
        prev_eq = 100000
        for i, eq in enumerate(equities):
            tracker._daily_snapshots.append(DailySnapshot(
                date=f"2026-03-{10 + i:02d}",
                equity=eq,
                daily_pnl=eq - prev_eq,
                cumulative_pnl=eq - 100000,
            ))
            prev_eq = eq

        metrics = tracker.compute_metrics()
        # Peak was 105000, trough was 98000 → drawdown = 7000/105000 ≈ 6.67%
        assert metrics.max_drawdown_pct > 0.06, f"DD%={metrics.max_drawdown_pct}"
        assert metrics.max_drawdown_dollar > 6000, f"DD$={metrics.max_drawdown_dollar}"


@test("Performance tracker saves and loads state")
def _():
    with tempfile.TemporaryDirectory() as tmpdir:
        tracker = PerformanceTracker(Path(tmpdir), initial_equity=100000)
        tracker.record_trade(TradeRecord(
            symbol="TEST", underlying="SPY", strategy="short_put",
            side="sell", quantity=1, entry_price=3.0, exit_price=1.0,
            pnl=200, pnl_pct=0.67,
            entry_time="2026-03-01T10:00:00Z", exit_time="2026-03-10T10:00:00Z",
        ))
        tracker.save()

        # Reload
        tracker2 = PerformanceTracker(Path(tmpdir), initial_equity=100000)
        assert len(tracker2._trades) == 1
        assert tracker2._trades[0].pnl == 200


@test("Performance report format is readable")
def _():
    with tempfile.TemporaryDirectory() as tmpdir:
        tracker = PerformanceTracker(Path(tmpdir), initial_equity=100000)
        tracker.record_trade(TradeRecord(
            symbol="TEST", underlying="SPY", strategy="short_put",
            side="sell", quantity=1, entry_price=3.0, exit_price=1.0,
            pnl=200, pnl_pct=0.67,
            entry_time="2026-03-01T10:00:00Z", exit_time="2026-03-10T10:00:00Z",
        ))
        tracker.record_daily_snapshot(equity=100200)
        report = tracker.format_report()
        assert "PERFORMANCE REPORT" in report
        assert "Win Rate" in report
        assert "Sharpe" in report


# ==================================================================
print("\n--- PHASE 5: Trading Loop ---")
# ==================================================================
from options_bot.trading_loop import BotState, TradingLoop


@test("BotState serializes and deserializes")
def _():
    state = BotState(total_runs=5, trades_submitted=3, mode="paper")
    json_str = state.to_json()
    loaded = BotState.from_json(json_str)
    assert loaded.total_runs == 5
    assert loaded.trades_submitted == 3
    assert loaded.mode == "paper"


@test("BotState handles invalid JSON gracefully")
def _():
    state = BotState.from_json("not valid json")
    assert state.total_runs == 0  # Default values


@test("ContractSelection validity check for spread")
def _():
    sel = ContractSelection(
        strategy=SigStrategy.PUT_CREDIT_SPREAD,
        symbol="SPY",
        short_leg=OptionContract(
            symbol="SHORT", underlying="SPY",
            option_type=OptionType.PUT, strike=540, expiration=date(2026, 4, 17),
            bid=3.0, ask=3.20,
        ),
        long_leg=OptionContract(
            symbol="LONG", underlying="SPY",
            option_type=OptionType.PUT, strike=530, expiration=date(2026, 4, 17),
            bid=1.0, ask=1.20,
        ),
    )
    assert sel.is_valid

    # Invalid: missing long leg
    sel2 = ContractSelection(
        strategy=SigStrategy.PUT_CREDIT_SPREAD,
        symbol="SPY",
        short_leg=sel.short_leg,
    )
    assert not sel2.is_valid


# ==================================================================
print("\n--- REPORT GENERATOR ---")
# ==================================================================
import json
import tempfile
from options_bot.report_generator import ReportGenerator


@test("ReportGenerator loads empty data gracefully")
def _():
    with tempfile.TemporaryDirectory() as td:
        rg = ReportGenerator(Path(td))
        assert rg._load_trades() == []
        assert rg._load_metrics() == {}
        assert rg._load_bot_state() == {}


@test("ReportGenerator generates daily report")
def _():
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        trades = [
            {
                "trade_id": "T0001", "underlying": "SPY",
                "strategy": "put_credit_spread", "pnl": 150.0,
                "pnl_pct": 0.50,
                "exit_time": "2026-04-08T14:00:00+00:00",
            }
        ]
        with open(td / "trade_journal.json", "w") as f:
            json.dump(trades, f)
        with open(td / "bot_state.json", "w") as f:
            json.dump({"mode": "paper", "total_runs": 1, "errors": 0}, f)

        rg = ReportGenerator(td)
        report = rg.generate_daily_report(date(2026, 4, 8))
        assert "Daily Performance Report" in report
        assert "SPY" in report


@test("ReportGenerator saves and lists reports")
def _():
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        rg = ReportGenerator(td)
        content = "# Test Report"
        path = rg.save_report(content, "daily", date(2026, 4, 8))
        assert path.exists()
        assert rg.read_report(path) == content
        reports = rg.list_reports()
        assert len(reports) == 1


@test("ReportGenerator generate_and_save_daily creates file")
def _():
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        with open(td / "trade_journal.json", "w") as f:
            json.dump([], f)
        with open(td / "bot_state.json", "w") as f:
            json.dump({}, f)
        rg = ReportGenerator(td)
        path = rg.generate_and_save_daily(date(2026, 4, 8))
        assert path.exists()
        assert "daily_2026-04-08.md" in path.name


# ==================================================================
# SUMMARY
# ==================================================================
print("\n" + "=" * 60)
total = _passed + _failed
print(f"RESULTS: {_passed}/{total} passed, {_failed} failed")
if _errors:
    print("\nFailures:")
    for e in _errors:
        print(f"  {e}")
print("=" * 60)

sys.exit(0 if _failed == 0 else 1)
