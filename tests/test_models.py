"""Tests for domain models."""

from __future__ import annotations

from datetime import date, datetime, timezone

import pytest

from options_bot.models import (
    Greeks,
    OptionContract,
    OptionsChain,
    OptionType,
    VolatilitySnapshot,
)


class TestOptionContract:

    def test_mid_price(self) -> None:
        c = OptionContract(
            symbol="SPY", underlying="SPY",
            option_type=OptionType.CALL, strike=450.0,
            expiration=date(2026, 4, 17),
            bid=2.50, ask=2.70,
        )
        assert c.mid_price == pytest.approx(2.60)

    def test_spread(self) -> None:
        c = OptionContract(
            symbol="SPY", underlying="SPY",
            option_type=OptionType.CALL, strike=450.0,
            expiration=date(2026, 4, 17),
            bid=2.50, ask=2.70,
        )
        assert c.spread == pytest.approx(0.20)

    def test_spread_pct(self) -> None:
        c = OptionContract(
            symbol="SPY", underlying="SPY",
            option_type=OptionType.CALL, strike=450.0,
            expiration=date(2026, 4, 17),
            bid=2.50, ask=2.70,
        )
        assert c.spread_pct == pytest.approx(0.20 / 2.60, rel=1e-3)

    def test_dte(self) -> None:
        exp = date(2026, 12, 31)
        c = OptionContract(
            symbol="SPY", underlying="SPY",
            option_type=OptionType.CALL, strike=450.0,
            expiration=exp,
        )
        assert c.dte > 0


class TestOptionsChain:

    def test_calls_filter(self, sample_options_chain: OptionsChain) -> None:
        calls = sample_options_chain.calls
        assert all(c.option_type == OptionType.CALL for c in calls)

    def test_puts_filter(self, sample_options_chain: OptionsChain) -> None:
        puts = sample_options_chain.puts
        assert all(c.option_type == OptionType.PUT for c in puts)

    def test_expirations(self, sample_options_chain: OptionsChain) -> None:
        exps = sample_options_chain.expirations
        assert len(exps) >= 1
        assert all(isinstance(d, date) for d in exps)

    def test_by_dte_range(self, sample_options_chain: OptionsChain) -> None:
        filtered = sample_options_chain.by_dte_range(0, 365)
        assert len(filtered) == len(sample_options_chain.contracts)


class TestVolatilitySnapshot:

    def test_vrp_favorable(self) -> None:
        snap = VolatilitySnapshot(
            symbol="TEST",
            timestamp=datetime.now(timezone.utc),
            iv_atm=0.25,
            rv_garman_klass=0.18,
            vrp=0.07,
        )
        assert snap.vrp_favorable is True

    def test_vrp_unfavorable(self) -> None:
        snap = VolatilitySnapshot(
            symbol="TEST",
            timestamp=datetime.now(timezone.utc),
            iv_atm=0.15,
            rv_garman_klass=0.22,
            vrp=-0.07,
        )
        assert snap.vrp_favorable is False
