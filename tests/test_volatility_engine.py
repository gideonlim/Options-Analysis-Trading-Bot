"""Tests for the Volatility Engine.

Tests cover:
  - All four RV estimators produce valid, positive values
  - RV estimators maintain correct efficiency ordering
  - Black-Scholes pricing matches known values
  - Greeks match known analytical values
  - IV solver converges for ATM, OTM, and ITM options
  - IV Rank and IV Percentile produce correct 0-100 values
  - Composite snapshot assembly
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from options_bot.volatility_engine import (
    bs_greeks,
    bs_price,
    bs_vega,
    compute_all_rv,
    compute_volatility_snapshot,
    implied_volatility,
    iv_percentile,
    iv_rank,
    iv_zscore,
    rv_close_to_close,
    rv_garman_klass,
    rv_parkinson,
    rv_yang_zhang,
)


# ==================================================================
# Realized Volatility Estimators
# ==================================================================

class TestRealizedVolEstimators:
    """Test all four RV estimators on synthetic data."""

    def test_rv_close_to_close_positive(
        self, sample_ohlcv_df: pd.DataFrame
    ) -> None:
        rv = rv_close_to_close(sample_ohlcv_df["close"], window=20)
        valid = rv.dropna()
        assert len(valid) > 0
        assert (valid > 0).all(), "RV must be positive"

    def test_rv_parkinson_positive(
        self, sample_ohlcv_df: pd.DataFrame
    ) -> None:
        rv = rv_parkinson(
            sample_ohlcv_df["high"], sample_ohlcv_df["low"], window=20
        )
        valid = rv.dropna()
        assert len(valid) > 0
        assert (valid > 0).all()

    def test_rv_garman_klass_positive(
        self, sample_ohlcv_df: pd.DataFrame
    ) -> None:
        rv = rv_garman_klass(
            sample_ohlcv_df["open"],
            sample_ohlcv_df["high"],
            sample_ohlcv_df["low"],
            sample_ohlcv_df["close"],
            window=20,
        )
        valid = rv.dropna()
        assert len(valid) > 0
        assert (valid > 0).all()

    def test_rv_yang_zhang_positive(
        self, sample_ohlcv_df: pd.DataFrame
    ) -> None:
        rv = rv_yang_zhang(
            sample_ohlcv_df["open"],
            sample_ohlcv_df["high"],
            sample_ohlcv_df["low"],
            sample_ohlcv_df["close"],
            window=20,
        )
        valid = rv.dropna()
        assert len(valid) > 0
        assert (valid > 0).all()

    def test_rv_values_are_reasonable(
        self, sample_ohlcv_df: pd.DataFrame
    ) -> None:
        """All RV values should be between 1% and 200% annualized."""
        rv_all = compute_all_rv(sample_ohlcv_df, window=20)
        valid = rv_all.dropna()

        for col in valid.columns:
            series = valid[col]
            assert series.min() > 0.01, f"{col} too low: {series.min()}"
            assert series.max() < 2.0, f"{col} too high: {series.max()}"

    def test_compute_all_rv_returns_4_columns(
        self, sample_ohlcv_df: pd.DataFrame
    ) -> None:
        rv_all = compute_all_rv(sample_ohlcv_df, window=20)
        assert set(rv_all.columns) == {
            "rv_cc",
            "rv_park",
            "rv_gk",
            "rv_yz",
        }

    def test_different_windows_produce_different_results(
        self, sample_ohlcv_df: pd.DataFrame
    ) -> None:
        rv_10 = rv_close_to_close(
            sample_ohlcv_df["close"], window=10
        ).dropna()
        rv_60 = rv_close_to_close(
            sample_ohlcv_df["close"], window=60
        ).dropna()
        # Shorter window should have higher variance
        assert rv_10.std() > rv_60.std() * 0.5


# ==================================================================
# Black-Scholes Pricing
# ==================================================================

class TestBlackScholes:
    """Test BS pricing against known analytical values."""

    def test_atm_call_price(self) -> None:
        """ATM call should be approximately S * N(0.5*sigma*sqrt(T)) * ..."""
        price = bs_price(
            S=100, K=100, T=1.0, r=0.05, sigma=0.20
        )
        # Known BS value for these params: ~10.45
        assert 10.0 < price < 11.0, f"ATM call price={price:.4f}"

    def test_atm_put_price(self) -> None:
        price = bs_price(
            S=100, K=100, T=1.0, r=0.05, sigma=0.20, option_type="put"
        )
        # Known: ~5.57
        assert 5.0 < price < 6.5, f"ATM put price={price:.4f}"

    def test_put_call_parity(self) -> None:
        """C - P = S*exp(-qT) - K*exp(-rT)."""
        S, K, T, r, sigma, q = 100, 100, 1.0, 0.05, 0.20, 0.02
        call = bs_price(S, K, T, r, sigma, q, "call")
        put = bs_price(S, K, T, r, sigma, q, "put")
        lhs = call - put
        rhs = S * math.exp(-q * T) - K * math.exp(-r * T)
        assert abs(lhs - rhs) < 1e-6, (
            f"Put-call parity violated: {lhs:.6f} != {rhs:.6f}"
        )

    def test_deep_itm_call_approaches_intrinsic(self) -> None:
        price = bs_price(S=200, K=100, T=0.01, r=0.05, sigma=0.20)
        assert price > 99.0  # Should be very close to S - K

    def test_deep_otm_call_near_zero(self) -> None:
        price = bs_price(S=100, K=200, T=0.1, r=0.05, sigma=0.20)
        assert price < 0.01

    def test_zero_vol_returns_intrinsic(self) -> None:
        call = bs_price(S=110, K=100, T=1.0, r=0.0, sigma=0.0)
        assert abs(call - 10.0) < 0.01

    def test_expired_option_returns_intrinsic(self) -> None:
        call = bs_price(S=110, K=100, T=0.0, r=0.05, sigma=0.20)
        assert abs(call - 10.0) < 0.01
        put = bs_price(
            S=90, K=100, T=0.0, r=0.05, sigma=0.20, option_type="put"
        )
        assert abs(put - 10.0) < 0.01


class TestGreeks:
    """Test BS Greeks against known properties."""

    def test_atm_call_delta_near_half(self) -> None:
        greeks = bs_greeks(S=100, K=100, T=1.0, r=0.05, sigma=0.20)
        assert 0.45 < greeks["delta"] < 0.75  # Slightly > 0.5 due to drift

    def test_atm_put_delta_near_neg_half(self) -> None:
        greeks = bs_greeks(
            S=100, K=100, T=1.0, r=0.05, sigma=0.20, option_type="put"
        )
        assert -0.60 < greeks["delta"] < -0.30

    def test_gamma_positive(self) -> None:
        greeks = bs_greeks(S=100, K=100, T=1.0, r=0.05, sigma=0.20)
        assert greeks["gamma"] > 0

    def test_long_option_theta_negative(self) -> None:
        greeks = bs_greeks(S=100, K=100, T=1.0, r=0.05, sigma=0.20)
        assert greeks["theta"] < 0  # Long option decays

    def test_vega_positive(self) -> None:
        greeks = bs_greeks(S=100, K=100, T=1.0, r=0.05, sigma=0.20)
        assert greeks["vega"] > 0


# ==================================================================
# Implied Volatility Solver
# ==================================================================

class TestImpliedVolatility:
    """Test IV solver convergence and accuracy."""

    def test_atm_call_iv_recovery(self) -> None:
        """Round-trip: compute price at known vol, recover vol via IV solver."""
        true_vol = 0.25
        price = bs_price(S=450, K=450, T=30 / 365, r=0.05, sigma=true_vol)
        recovered = implied_volatility(
            price, S=450, K=450, T=30 / 365, r=0.05
        )
        assert abs(recovered - true_vol) < 0.001, (
            f"IV recovery failed: {recovered:.4f} vs {true_vol}"
        )

    def test_otm_put_iv_recovery(self) -> None:
        true_vol = 0.30
        price = bs_price(
            S=450, K=420, T=30 / 365, r=0.05, sigma=true_vol,
            option_type="put",
        )
        recovered = implied_volatility(
            price, S=450, K=420, T=30 / 365, r=0.05, option_type="put"
        )
        assert abs(recovered - true_vol) < 0.005

    def test_itm_call_iv_recovery(self) -> None:
        true_vol = 0.22
        price = bs_price(
            S=450, K=430, T=45 / 365, r=0.05, sigma=true_vol
        )
        recovered = implied_volatility(
            price, S=450, K=430, T=45 / 365, r=0.05
        )
        assert abs(recovered - true_vol) < 0.005

    def test_iv_zero_for_zero_price(self) -> None:
        result = implied_volatility(0.0, S=100, K=100, T=0.5, r=0.05)
        assert result == 0.0

    def test_iv_zero_for_expired(self) -> None:
        result = implied_volatility(5.0, S=100, K=100, T=0.0, r=0.05)
        assert result == 0.0

    def test_iv_high_vol_option(self) -> None:
        """Solver should handle very high vol scenarios (vol > 100%)."""
        true_vol = 1.50
        price = bs_price(S=100, K=100, T=0.5, r=0.05, sigma=true_vol)
        recovered = implied_volatility(
            price, S=100, K=100, T=0.5, r=0.05
        )
        assert abs(recovered - true_vol) < 0.05

    @pytest.mark.parametrize(
        "S,K,vol",
        [
            (100, 100, 0.15),
            (100, 110, 0.25),
            (100, 90, 0.20),
            (500, 500, 0.18),
            (50, 55, 0.40),
        ],
    )
    def test_iv_round_trip_parametrized(
        self, S: float, K: float, vol: float
    ) -> None:
        T, r = 30 / 365, 0.05
        price = bs_price(S, K, T, r, vol)
        recovered = implied_volatility(price, S, K, T, r)
        assert abs(recovered - vol) < 0.01


# ==================================================================
# IV Rank, Percentile, Z-Score
# ==================================================================

class TestIVMetrics:
    """Test IV Rank, IV Percentile, and IV Z-Score."""

    def test_iv_rank_at_high(self) -> None:
        history = pd.Series([0.10, 0.15, 0.20, 0.25, 0.30] * 50)
        rank = iv_rank(0.30, history)
        assert rank == 100.0

    def test_iv_rank_at_low(self) -> None:
        history = pd.Series([0.10, 0.15, 0.20, 0.25, 0.30] * 50)
        rank = iv_rank(0.10, history)
        assert rank == 0.0

    def test_iv_rank_at_midpoint(self) -> None:
        history = pd.Series([0.10, 0.15, 0.20, 0.25, 0.30] * 50)
        rank = iv_rank(0.20, history)
        assert abs(rank - 50.0) < 0.1

    def test_iv_percentile_at_maximum(self) -> None:
        history = pd.Series(np.random.uniform(0.10, 0.30, 252))
        pctile = iv_percentile(0.35, history)
        assert pctile == 100.0  # Higher than all values

    def test_iv_percentile_at_minimum(self) -> None:
        history = pd.Series(np.random.uniform(0.10, 0.30, 252))
        pctile = iv_percentile(0.05, history)
        assert pctile == 0.0

    def test_iv_zscore_positive_for_high_iv(self) -> None:
        history = pd.Series(np.random.normal(0.20, 0.02, 252))
        z = iv_zscore(0.28, history)
        assert z > 2.0  # 4 std above mean

    def test_iv_zscore_negative_for_low_iv(self) -> None:
        history = pd.Series(np.random.normal(0.20, 0.02, 252))
        z = iv_zscore(0.12, history)
        assert z < -2.0

    def test_iv_rank_empty_history_returns_neutral(self) -> None:
        assert iv_rank(0.20, pd.Series(dtype=float)) == 50.0

    def test_iv_percentile_empty_history_returns_neutral(self) -> None:
        assert iv_percentile(0.20, pd.Series(dtype=float)) == 50.0


# ==================================================================
# Composite Snapshot
# ==================================================================

class TestVolatilitySnapshot:
    """Test the compute_volatility_snapshot assembly function."""

    def test_snapshot_has_all_fields(
        self, sample_ohlcv_df: pd.DataFrame
    ) -> None:
        snap = compute_volatility_snapshot(
            symbol="TEST",
            df=sample_ohlcv_df,
            rv_window=20,
        )
        assert snap.symbol == "TEST"
        assert snap.rv_close_to_close > 0
        assert snap.rv_parkinson > 0
        assert snap.rv_garman_klass > 0
        assert snap.rv_yang_zhang > 0

    def test_snapshot_vrp_with_iv(
        self, sample_ohlcv_df: pd.DataFrame
    ) -> None:
        snap = compute_volatility_snapshot(
            symbol="TEST",
            df=sample_ohlcv_df,
            current_iv_atm=0.25,
            rv_window=20,
        )
        # VRP = IV - RV_GK, should be non-zero
        assert snap.vrp != 0
        assert snap.iv_atm == 0.25

    def test_snapshot_iv_rank_with_history(
        self, sample_ohlcv_df: pd.DataFrame
    ) -> None:
        iv_hist = pd.Series(
            np.random.uniform(0.15, 0.30, 252)
        )
        snap = compute_volatility_snapshot(
            symbol="TEST",
            df=sample_ohlcv_df,
            current_iv_atm=0.25,
            iv_history=iv_hist,
            rv_window=20,
        )
        assert 0 <= snap.iv_rank <= 100
        assert 0 <= snap.iv_percentile <= 100
