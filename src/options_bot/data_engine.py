"""Data Engine: market data ingestion via Alpaca API.

Responsibilities:
  - Historical OHLCV bars for underlying equities
  - Options chain snapshots with Greeks and IV
  - Caching to avoid redundant API calls within the same session
"""

from __future__ import annotations

import logging
from datetime import date, datetime, timedelta, timezone
from typing import Any

import numpy as np
import pandas as pd

# Lazy imports for Alpaca SDK — allows testing without the library
try:
    from alpaca.data.historical import StockHistoricalDataClient
    from alpaca.data.requests import StockBarsRequest
    from alpaca.data.timeframe import TimeFrame
    from alpaca.trading.client import TradingClient
    from alpaca.trading.requests import GetOptionContractsRequest
    from alpaca.data.enums import DataFeed

    _ALPACA_AVAILABLE = True
except (ImportError, Exception) as exc:  # noqa: BLE001
    import traceback as _tb

    _ALPACA_IMPORT_ERROR = exc
    _ALPACA_IMPORT_TB = _tb.format_exc()
    _ALPACA_AVAILABLE = False
    StockHistoricalDataClient = None  # type: ignore[assignment,misc]
    StockBarsRequest = None  # type: ignore[assignment,misc]
    TimeFrame = None  # type: ignore[assignment,misc]
    TradingClient = None  # type: ignore[assignment,misc]
    GetOptionContractsRequest = None  # type: ignore[assignment,misc]
    DataFeed = None  # type: ignore[assignment,misc]

from options_bot.config import AppConfig
from options_bot.exceptions import DataFetchError, InsufficientDataError
from options_bot.models import (
    Greeks,
    OHLCV,
    OptionContract,
    OptionsChain,
    OptionType,
    PriceHistory,
)

logger = logging.getLogger(__name__)

# Minimum bars required for vol calculations
MIN_BARS_FOR_VOL = 22
TRADING_DAYS_PER_YEAR = 252


class DataEngine:
    """Fetches and caches market data from Alpaca.

    Usage:
        config = AppConfig()
        engine = DataEngine(config)
        history = engine.get_price_history("SPY", lookback_days=365)
        chain = engine.get_options_chain("SPY", min_dte=25, max_dte=50)
    """

    def __init__(self, config: AppConfig) -> None:
        self._config = config

        if not _ALPACA_AVAILABLE:
            logger.error(
                "alpaca-py import failed:\n%s",
                _ALPACA_IMPORT_TB,  # type: ignore[name-defined]
            )
            raise ImportError(
                f"alpaca-py failed to import: {_ALPACA_IMPORT_ERROR!r}"  # type: ignore[name-defined]
            )

        self._trading_client = TradingClient(
            api_key=config.alpaca.alpaca_api_key,
            secret_key=config.alpaca.alpaca_secret_key,
            paper=config.alpaca.is_paper,
        )
        self._data_client = StockHistoricalDataClient(
            api_key=config.alpaca.alpaca_api_key,
            secret_key=config.alpaca.alpaca_secret_key,
        )
        # Session-level cache: symbol -> (timestamp, data)
        self._price_cache: dict[str, tuple[datetime, pd.DataFrame]] = {}
        self._chain_cache: dict[str, tuple[datetime, OptionsChain]] = {}
        self._cache_ttl = timedelta(minutes=5)

    # ------------------------------------------------------------------
    # Account Info
    # ------------------------------------------------------------------
    def get_account(self) -> dict[str, Any]:
        """Return account info as a dict."""
        try:
            account = self._trading_client.get_account()
            return {
                "equity": float(account.equity),
                "buying_power": float(account.buying_power),
                "cash": float(account.cash),
                "portfolio_value": float(account.portfolio_value),
                "status": account.status,
            }
        except Exception as exc:
            raise DataFetchError(f"Failed to fetch account info: {exc}") from exc

    # ------------------------------------------------------------------
    # Price History
    # ------------------------------------------------------------------
    def get_price_history(
        self,
        symbol: str,
        lookback_days: int = 365,
        timeframe: Any = None,
    ) -> PriceHistory:
        """Fetch historical OHLCV bars for a symbol.

        Args:
            symbol: Ticker symbol (e.g., "SPY").
            lookback_days: Number of calendar days to look back.
            timeframe: Bar frequency (Day, Hour, Minute).

        Returns:
            PriceHistory containing OHLCV bars.

        Raises:
            DataFetchError: If the API call fails.
            InsufficientDataError: If fewer than MIN_BARS_FOR_VOL bars returned.
        """
        if timeframe is None:
            timeframe = TimeFrame.Day

        symbol = symbol.upper()
        logger.info(
            "Fetching %d-day price history for %s", lookback_days, symbol
        )

        try:
            end = datetime.now(timezone.utc)
            start = end - timedelta(days=lookback_days)

            # Use configured feed: "iex" (free) or "sip" (paid)
            feed_enum = (
                DataFeed.IEX
                if self._config.trading.data_feed == "iex"
                else DataFeed.SIP
            )

            request = StockBarsRequest(
                symbol_or_symbols=symbol,
                timeframe=timeframe,
                start=start,
                end=end,
                feed=feed_enum,
            )
            bars_response = self._data_client.get_stock_bars(request)

            raw_bars = bars_response[symbol]
            if len(raw_bars) < MIN_BARS_FOR_VOL:
                raise InsufficientDataError(
                    f"Got {len(raw_bars)} bars for {symbol}, "
                    f"need at least {MIN_BARS_FOR_VOL}"
                )

            ohlcv_bars = [
                OHLCV(
                    timestamp=bar.timestamp,
                    open=float(bar.open),
                    high=float(bar.high),
                    low=float(bar.low),
                    close=float(bar.close),
                    volume=int(bar.volume),
                )
                for bar in raw_bars
            ]

            logger.info(
                "Fetched %d bars for %s (%s to %s)",
                len(ohlcv_bars),
                symbol,
                ohlcv_bars[0].timestamp.date(),
                ohlcv_bars[-1].timestamp.date(),
            )
            return PriceHistory(
                symbol=symbol, bars=ohlcv_bars, frequency=str(timeframe)
            )

        except InsufficientDataError:
            raise
        except Exception as exc:
            raise DataFetchError(
                f"Failed to fetch price history for {symbol}: {exc}"
            ) from exc

    def get_price_dataframe(
        self,
        symbol: str,
        lookback_days: int = 365,
    ) -> pd.DataFrame:
        """Fetch history and return as a pandas DataFrame.

        Returns DataFrame with columns:
            open, high, low, close, volume, log_return
        Indexed by datetime.
        """
        symbol = symbol.upper()

        # Check cache
        if symbol in self._price_cache:
            cached_time, cached_df = self._price_cache[symbol]
            age = datetime.now(timezone.utc) - cached_time
            if age < self._cache_ttl and len(cached_df) > 0:
                logger.debug("Using cached price data for %s", symbol)
                return cached_df

        history = self.get_price_history(symbol, lookback_days)

        records = [
            {
                "timestamp": bar.timestamp,
                "open": bar.open,
                "high": bar.high,
                "low": bar.low,
                "close": bar.close,
                "volume": bar.volume,
            }
            for bar in history.bars
        ]
        df = pd.DataFrame(records).set_index("timestamp").sort_index()
        df["log_return"] = np.log(df["close"] / df["close"].shift(1))
        df = df.dropna(subset=["log_return"])

        self._price_cache[symbol] = (datetime.now(timezone.utc), df)
        return df

    # ------------------------------------------------------------------
    # Options Chain
    # ------------------------------------------------------------------
    def get_options_chain(
        self,
        symbol: str,
        min_dte: int = 7,
        max_dte: int = 60,
        option_type: OptionType | None = None,
    ) -> OptionsChain:
        """Fetch live options chain for a symbol.

        Args:
            symbol: Underlying ticker.
            min_dte: Minimum days to expiration.
            max_dte: Maximum days to expiration.
            option_type: Filter to calls or puts only (None = both).

        Returns:
            OptionsChain with all matching contracts.
        """
        symbol = symbol.upper()

        # Check cache
        cache_key = f"{symbol}_{min_dte}_{max_dte}_{option_type}"
        if cache_key in self._chain_cache:
            cached_time, cached_chain = self._chain_cache[cache_key]
            age = datetime.now(timezone.utc) - cached_time
            if age < self._cache_ttl:
                logger.debug("Using cached chain for %s", symbol)
                return cached_chain

        logger.info(
            "Fetching options chain for %s (DTE %d-%d)",
            symbol,
            min_dte,
            max_dte,
        )

        try:
            today = date.today()
            exp_start = today + timedelta(days=min_dte)
            exp_end = today + timedelta(days=max_dte)

            # Determine which types to fetch
            if option_type is not None:
                types_to_fetch = [option_type.value]
            else:
                # Fetch calls and puts separately to avoid the 100-contract
                # API limit cutting off one side entirely
                types_to_fetch = ["call", "put"]

            contracts: list[OptionContract] = []

            for opt_type in types_to_fetch:
                page_token = None
                while True:
                    request_params: dict[str, Any] = {
                        "underlying_symbols": [symbol],
                        "expiration_date_gte": exp_start.isoformat(),
                        "expiration_date_lte": exp_end.isoformat(),
                        "status": "active",
                        "type": opt_type,
                        "limit": 100,
                    }
                    if page_token is not None:
                        request_params["page_token"] = page_token

                    request = GetOptionContractsRequest(**request_params)
                    response = self._trading_client.get_option_contracts(
                        request
                    )

                    if response and response.option_contracts:
                        for c in response.option_contracts:
                            contract = OptionContract(
                                symbol=c.symbol,
                                underlying=symbol,
                                option_type=(
                                    OptionType.CALL
                                    if c.type == "call"
                                    else OptionType.PUT
                                ),
                                strike=float(c.strike_price),
                                expiration=(
                                    c.expiration_date
                                    if isinstance(c.expiration_date, date)
                                    else date.fromisoformat(
                                        str(c.expiration_date)
                                    )
                                ),
                                open_interest=(
                                    int(c.open_interest)
                                    if c.open_interest
                                    else 0
                                ),
                            )
                            contracts.append(contract)

                    # Check for next page
                    next_token = getattr(response, "next_page_token", None)
                    if (
                        next_token
                        and response.option_contracts
                        and len(response.option_contracts) == 100
                    ):
                        page_token = next_token
                    else:
                        break

            chain = OptionsChain(
                underlying=symbol,
                contracts=contracts,
                snapshot_time=datetime.now(timezone.utc),
            )

            logger.info(
                "Fetched %d contracts for %s (%d calls, %d puts, "
                "%d expirations)",
                len(contracts),
                symbol,
                len(chain.calls),
                len(chain.puts),
                len(chain.expirations),
            )

            self._chain_cache[cache_key] = (
                datetime.now(timezone.utc),
                chain,
            )
            return chain

        except Exception as exc:
            raise DataFetchError(
                f"Failed to fetch options chain for {symbol}: {exc}"
            ) from exc

    # ------------------------------------------------------------------
    # Convenience
    # ------------------------------------------------------------------
    def get_current_price(self, symbol: str) -> float:
        """Get the most recent closing price for a symbol."""
        df = self.get_price_dataframe(symbol, lookback_days=5)
        if df.empty:
            raise DataFetchError(f"No price data for {symbol}")
        return float(df["close"].iloc[-1])

    def clear_cache(self) -> None:
        """Clear all cached data."""
        self._price_cache.clear()
        self._chain_cache.clear()
        logger.debug("Data cache cleared")
