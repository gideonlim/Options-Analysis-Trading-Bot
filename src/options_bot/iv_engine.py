"""IV Engine: extract ATM implied volatility from live options data.

Fetches option snapshots from Alpaca's OptionHistoricalDataClient,
identifies ATM strikes, and computes a clean ATM IV reading using
interpolation between nearest strikes.
"""

from __future__ import annotations

import logging
import math
from datetime import date, datetime, timedelta, timezone
from typing import Any

import numpy as np
import pandas as pd

from options_bot.config import AppConfig
from options_bot.exceptions import DataFetchError, PricingError
from options_bot.models import (
    Greeks,
    OptionContract,
    OptionsChain,
    OptionType,
    VolatilitySurface,
)
from options_bot.volatility_engine import bs_greeks, implied_volatility

logger = logging.getLogger(__name__)

# Lazy imports for Alpaca options data SDK
try:
    from alpaca.data.historical.option import OptionHistoricalDataClient
    from alpaca.data.requests import OptionSnapshotRequest

    _OPTION_DATA_AVAILABLE = True
except (ImportError, Exception) as exc:  # noqa: BLE001
    import traceback as _tb

    _OPTION_IMPORT_ERROR = exc
    _OPTION_IMPORT_TB = _tb.format_exc()
    _OPTION_DATA_AVAILABLE = False
    OptionHistoricalDataClient = None  # type: ignore[assignment,misc]
    OptionSnapshotRequest = None  # type: ignore[assignment,misc]


class IVEngine:
    """Extract implied volatility from live options market data.

    Uses Alpaca's OptionHistoricalDataClient to fetch real-time snapshots
    (bid/ask/IV/Greeks) for option contracts, then computes ATM IV via
    weighted interpolation of nearest strikes.

    Usage:
        iv_engine = IVEngine(config, data_engine)
        atm_iv = iv_engine.get_atm_iv("SPY", spot=560.0)
        surface = iv_engine.build_iv_surface("SPY", spot=560.0, chain=chain)
    """

    def __init__(self, config: AppConfig) -> None:
        self._config = config

        if not _OPTION_DATA_AVAILABLE:
            logger.warning(
                "alpaca-py option data client not available. "
                "IV extraction will use BSM solver on contract metadata."
            )
            self._option_client = None
        else:
            self._option_client = OptionHistoricalDataClient(
                api_key=config.alpaca.alpaca_api_key,
                secret_key=config.alpaca.alpaca_secret_key,
            )

    def get_option_snapshots(
        self, symbols: list[str]
    ) -> dict[str, Any]:
        """Fetch raw option snapshots for a list of OCC symbols.

        Used for updating prices on held positions without needing
        a full chain fetch.

        Args:
            symbols: List of OCC option symbols (e.g., SPY260417P00550000).

        Returns:
            Dict mapping OCC symbol → snapshot object with latest_quote,
            latest_trade, implied_volatility, greeks attributes.
        """
        if not self._option_client or not symbols:
            return {}

        all_snapshots: dict[str, Any] = {}
        batch_size = 100

        for i in range(0, len(symbols), batch_size):
            batch = symbols[i : i + batch_size]
            try:
                request = OptionSnapshotRequest(
                    symbol_or_symbols=batch,
                    feed="indicative",
                )
                snapshots = self._option_client.get_option_snapshot(request)
                all_snapshots.update(snapshots)
            except Exception as exc:
                logger.warning(
                    "Failed to fetch snapshots for batch %d-%d: %s",
                    i, i + len(batch), exc,
                )

        return all_snapshots

    def enrich_chain_with_snapshots(
        self, chain: OptionsChain
    ) -> OptionsChain:
        """Fetch live snapshots and populate bid/ask/IV/Greeks on contracts.

        Args:
            chain: OptionsChain with contract metadata (from TradingClient).

        Returns:
            Same chain with bid, ask, implied_volatility, greeks populated.
        """
        if self._option_client is None:
            logger.warning("No option data client — skipping enrichment")
            return chain

        # Batch symbols (Alpaca allows up to ~100 per request)
        symbols = [c.symbol for c in chain.contracts]
        if not symbols:
            return chain

        symbol_map: dict[str, OptionContract] = {
            c.symbol: c for c in chain.contracts
        }

        # Fetch in batches of 100
        batch_size = 100
        for i in range(0, len(symbols), batch_size):
            batch = symbols[i : i + batch_size]
            try:
                request = OptionSnapshotRequest(
                    symbol_or_symbols=batch,
                    feed="indicative",
                )
                snapshots = self._option_client.get_option_snapshot(request)

                for occ_symbol, snap in snapshots.items():
                    if occ_symbol not in symbol_map:
                        continue

                    contract = symbol_map[occ_symbol]

                    # Latest quote (bid/ask)
                    if snap.latest_quote is not None:
                        contract.bid = float(
                            getattr(snap.latest_quote, "bid_price", 0) or 0
                        )
                        contract.ask = float(
                            getattr(snap.latest_quote, "ask_price", 0) or 0
                        )

                    # Latest trade
                    if snap.latest_trade is not None:
                        contract.last = float(
                            getattr(snap.latest_trade, "price", 0) or 0
                        )

                    # Implied volatility from Alpaca
                    if snap.implied_volatility is not None:
                        contract.implied_volatility = float(
                            snap.implied_volatility
                        )

                    # Greeks from Alpaca
                    if snap.greeks is not None:
                        contract.greeks = Greeks(
                            delta=float(
                                getattr(snap.greeks, "delta", 0) or 0
                            ),
                            gamma=float(
                                getattr(snap.greeks, "gamma", 0) or 0
                            ),
                            theta=float(
                                getattr(snap.greeks, "theta", 0) or 0
                            ),
                            vega=float(
                                getattr(snap.greeks, "vega", 0) or 0
                            ),
                            rho=float(
                                getattr(snap.greeks, "rho", 0) or 0
                            ),
                        )

            except Exception as exc:
                logger.warning(
                    "Failed to fetch snapshots for batch %d-%d: %s",
                    i,
                    i + len(batch),
                    exc,
                )

        enriched = sum(
            1
            for c in chain.contracts
            if c.bid > 0 or c.ask > 0 or c.implied_volatility > 0
        )
        logger.info(
            "Enriched %d/%d contracts with live data for %s",
            enriched,
            len(chain.contracts),
            chain.underlying,
        )
        return chain

    def get_atm_iv(
        self,
        chain: OptionsChain,
        spot: float,
        target_dte: int = 30,
        risk_free_rate: float = 0.05,
    ) -> float:
        """Extract ATM implied volatility from an enriched chain.

        Uses weighted interpolation between the two nearest-to-ATM strikes
        on the expiration closest to target_dte. Prefers put IV for
        below-spot strikes and call IV for above (to avoid deep-ITM
        liquidity issues).

        Args:
            chain: OptionsChain (ideally enriched with snapshots).
            spot: Current underlying price.
            target_dte: Target days to expiration for ATM IV.
            risk_free_rate: For BSM solver fallback.

        Returns:
            ATM implied volatility (annualized, e.g. 0.20 = 20%).
        """
        # Find the expiration closest to target_dte
        best_exp = self._closest_expiration(chain, target_dte)
        if best_exp is None:
            logger.warning("No valid expiration found for %s", chain.underlying)
            return 0.0

        # Get contracts for this expiration
        exp_contracts = chain.by_expiration(best_exp)
        if not exp_contracts:
            return 0.0

        T = max((best_exp - date.today()).days / 365.0, 1 / 365.0)

        # Strategy: use OTM options (more liquid near ATM)
        # Calls above spot, puts below spot
        call_ivs: list[tuple[float, float]] = []  # (strike, iv)
        put_ivs: list[tuple[float, float]] = []

        for c in exp_contracts:
            iv = self._get_contract_iv(c, spot, T, risk_free_rate)
            if iv <= 0.001 or iv > 3.0:
                continue

            if c.option_type == OptionType.CALL and c.strike >= spot:
                call_ivs.append((c.strike, iv))
            elif c.option_type == OptionType.PUT and c.strike <= spot:
                put_ivs.append((c.strike, iv))

        # Find nearest strikes on each side
        atm_iv_estimates: list[tuple[float, float]] = []  # (distance, iv)

        if call_ivs:
            call_ivs.sort(key=lambda x: x[0])
            nearest_call = call_ivs[0]
            atm_iv_estimates.append(
                (abs(nearest_call[0] - spot), nearest_call[1])
            )

        if put_ivs:
            put_ivs.sort(key=lambda x: -x[0])
            nearest_put = put_ivs[0]
            atm_iv_estimates.append(
                (abs(nearest_put[0] - spot), nearest_put[1])
            )

        if not atm_iv_estimates:
            logger.warning(
                "No valid IV data for ATM extraction on %s", chain.underlying
            )
            return 0.0

        # Weighted average by inverse distance to spot
        if len(atm_iv_estimates) == 1:
            atm_iv = atm_iv_estimates[0][1]
        else:
            d1, iv1 = atm_iv_estimates[0]
            d2, iv2 = atm_iv_estimates[1]
            total_d = d1 + d2
            if total_d < 1e-10:
                atm_iv = (iv1 + iv2) / 2.0
            else:
                # Inverse-distance weighting
                w1 = d2 / total_d
                w2 = d1 / total_d
                atm_iv = w1 * iv1 + w2 * iv2

        logger.info(
            "%s ATM IV (exp=%s, dte=%d): %.2f%%",
            chain.underlying,
            best_exp.isoformat(),
            (best_exp - date.today()).days,
            atm_iv * 100,
        )
        return atm_iv

    def build_iv_surface(
        self,
        chain: OptionsChain,
        spot: float,
        risk_free_rate: float = 0.05,
    ) -> VolatilitySurface:
        """Build a full IV surface from the options chain.

        Creates a grid of IV values across strikes and expirations.

        Args:
            chain: Enriched OptionsChain.
            spot: Current underlying price.
            risk_free_rate: For BSM solver fallback.

        Returns:
            VolatilitySurface with strikes, expirations, and iv_matrix.
        """
        expirations = chain.expirations
        if not expirations:
            return VolatilitySurface(
                symbol=chain.underlying,
                timestamp=datetime.now(timezone.utc),
            )

        # Collect all unique strikes (filter to reasonable range)
        all_strikes = sorted(
            {
                c.strike
                for c in chain.contracts
                if 0.7 * spot <= c.strike <= 1.3 * spot
            }
        )

        iv_matrix: list[list[float]] = []

        for strike in all_strikes:
            row: list[float] = []
            for exp in expirations:
                iv = self._iv_at_strike_exp(
                    chain, strike, exp, spot, risk_free_rate
                )
                row.append(iv)
            iv_matrix.append(row)

        surface = VolatilitySurface(
            symbol=chain.underlying,
            timestamp=datetime.now(timezone.utc),
            strikes=all_strikes,
            expirations=expirations,
            iv_matrix=iv_matrix,
        )

        logger.info(
            "Built IV surface for %s: %d strikes x %d expirations",
            chain.underlying,
            len(all_strikes),
            len(expirations),
        )
        return surface

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _closest_expiration(
        self, chain: OptionsChain, target_dte: int
    ) -> date | None:
        """Find the expiration closest to target DTE."""
        exps = chain.expirations
        if not exps:
            return None

        today = date.today()
        best = min(
            exps,
            key=lambda e: abs((e - today).days - target_dte),
        )
        return best

    def _get_contract_iv(
        self,
        contract: OptionContract,
        spot: float,
        T: float,
        r: float,
    ) -> float:
        """Get IV for a contract — prefer Alpaca's, fallback to BSM solver."""
        # 1. Use Alpaca-provided IV if available
        if contract.implied_volatility > 0.001:
            return contract.implied_volatility

        # 2. Fallback: solve IV from mid-price using our BSM solver
        price = contract.mid_price
        if price <= 0:
            return 0.0

        try:
            return implied_volatility(
                market_price=price,
                S=spot,
                K=contract.strike,
                T=T,
                r=r,
                option_type=contract.option_type.value,
            )
        except Exception:
            return 0.0

    def _iv_at_strike_exp(
        self,
        chain: OptionsChain,
        strike: float,
        exp: date,
        spot: float,
        r: float,
    ) -> float:
        """Get IV at a specific strike and expiration."""
        T = max((exp - date.today()).days / 365.0, 1 / 365.0)

        # Prefer OTM option (more liquid)
        if strike >= spot:
            candidates = [
                c
                for c in chain.contracts
                if c.strike == strike
                and c.expiration == exp
                and c.option_type == OptionType.CALL
            ]
        else:
            candidates = [
                c
                for c in chain.contracts
                if c.strike == strike
                and c.expiration == exp
                and c.option_type == OptionType.PUT
            ]

        # Fallback to any type at this strike/exp
        if not candidates:
            candidates = [
                c
                for c in chain.contracts
                if c.strike == strike and c.expiration == exp
            ]

        if not candidates:
            return 0.0

        return self._get_contract_iv(candidates[0], spot, T, r)
