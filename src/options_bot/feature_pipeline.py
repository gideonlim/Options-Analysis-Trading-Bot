"""Feature Pipeline: orchestrates data + vol into a unified feature set.

Pulls price data from DataEngine, computes volatility metrics via
VolatilityEngine, and assembles a feature DataFrame ready for
signal generation (Phase 2) and ML models (Phase 3).
"""

from __future__ import annotations

import logging
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from options_bot.config import AppConfig
from options_bot.data_engine import DataEngine
from options_bot.exceptions import DataFetchError
from options_bot.models import VolatilitySnapshot
from options_bot.volatility_engine import (
    compute_all_rv,
    compute_volatility_snapshot,
    iv_percentile,
    iv_rank,
    iv_zscore,
    rv_close_to_close,
)

logger = logging.getLogger(__name__)


class FeaturePipeline:
    """Assembles feature sets for each symbol in the watchlist.

    Usage:
        config = AppConfig()
        engine = DataEngine(config)
        pipeline = FeaturePipeline(engine, config)

        # Get latest features for all watchlist symbols
        features = pipeline.compute_features()

        # Get full feature history for backtesting
        history = pipeline.compute_feature_history("SPY")
    """

    def __init__(
        self,
        data_engine: DataEngine,
        config: AppConfig,
    ) -> None:
        self._data = data_engine
        self._config = config

    def compute_features(
        self,
        symbols: list[str] | None = None,
        lookback_days: int = 400,
    ) -> dict[str, VolatilitySnapshot]:
        """Compute latest volatility snapshot for each symbol.

        Args:
            symbols: Override symbols (default: config watchlist).
            lookback_days: Calendar days of history to fetch.

        Returns:
            Dict mapping symbol -> VolatilitySnapshot.
        """
        symbols = symbols or self._config.trading.symbols
        results: dict[str, VolatilitySnapshot] = {}

        for symbol in symbols:
            try:
                snapshot = self._compute_single(symbol, lookback_days)
                results[symbol] = snapshot
            except (DataFetchError, Exception) as exc:
                logger.error(
                    "Failed to compute features for %s: %s",
                    symbol,
                    exc,
                )

        logger.info(
            "Computed features for %d/%d symbols",
            len(results),
            len(symbols),
        )
        return results

    def compute_feature_history(
        self,
        symbol: str,
        lookback_days: int = 500,
        rv_windows: list[int] | None = None,
    ) -> pd.DataFrame:
        """Compute rolling feature history for a symbol.

        Returns a DataFrame with columns for each feature at each
        historical date. Used for backtesting and ML training.

        Args:
            symbol: Ticker symbol.
            lookback_days: Calendar days of price history.
            rv_windows: Multiple RV windows (default: [10, 20, 60]).

        Returns:
            DataFrame indexed by date with feature columns.
        """
        rv_windows = rv_windows or [10, 20, 60]
        df = self._data.get_price_dataframe(symbol, lookback_days)

        features = pd.DataFrame(index=df.index)

        # --- Price-based features ---
        features["close"] = df["close"]
        features["log_return"] = df["log_return"]
        features["return_5d"] = df["log_return"].rolling(5).sum()
        features["return_22d"] = df["log_return"].rolling(22).sum()

        # --- Realized volatility at multiple windows ---
        for w in rv_windows:
            rv_all = compute_all_rv(df, window=w)
            features[f"rv_cc_{w}d"] = rv_all["rv_cc"]
            features[f"rv_park_{w}d"] = rv_all["rv_park"]
            features[f"rv_gk_{w}d"] = rv_all["rv_gk"]
            features[f"rv_yz_{w}d"] = rv_all["rv_yz"]

        # --- RV ratios (short/long term) ---
        if 10 in rv_windows and 60 in rv_windows:
            features["rv_ratio_10_60"] = (
                features["rv_gk_10d"] / features["rv_gk_60d"]
            )

        # --- RV Z-score (is current vol high or low vs history?) ---
        rv_20 = features.get("rv_gk_20d")
        if rv_20 is not None:
            rv_mean = rv_20.rolling(252, min_periods=60).mean()
            rv_std = rv_20.rolling(252, min_periods=60).std()
            features["rv_zscore"] = (rv_20 - rv_mean) / rv_std.replace(
                0, np.nan
            )

        # --- Technical context ---
        features["atr_14"] = self._average_true_range(df, period=14)
        features["rsi_14"] = self._rsi(df["close"], period=14)
        features["bb_pct"] = self._bollinger_pct(df["close"], period=20)

        # --- Volume features ---
        features["volume"] = df["volume"]
        features["volume_sma_20"] = df["volume"].rolling(20).mean()
        features["volume_ratio"] = (
            df["volume"] / features["volume_sma_20"]
        )

        logger.info(
            "Computed %d features over %d days for %s",
            len(features.columns),
            len(features),
            symbol,
        )
        return features.dropna()

    # ------------------------------------------------------------------
    # Private methods
    # ------------------------------------------------------------------

    def _compute_single(
        self, symbol: str, lookback_days: int
    ) -> VolatilitySnapshot:
        """Compute vol snapshot for a single symbol."""
        df = self._data.get_price_dataframe(symbol, lookback_days)
        # IV data will come from options chain in later phases;
        # for now, use None (snapshot will report 0 for IV metrics)
        return compute_volatility_snapshot(
            symbol=symbol,
            df=df,
            current_iv_atm=None,
            iv_history=None,
            rv_window=20,
        )

    @staticmethod
    def _average_true_range(
        df: pd.DataFrame, period: int = 14
    ) -> pd.Series:
        """Average True Range (ATR)."""
        high = df["high"]
        low = df["low"]
        prev_close = df["close"].shift(1)

        tr1 = high - low
        tr2 = (high - prev_close).abs()
        tr3 = (low - prev_close).abs()
        true_range = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)

        return true_range.rolling(window=period).mean()

    @staticmethod
    def _rsi(closes: pd.Series, period: int = 14) -> pd.Series:
        """Relative Strength Index."""
        delta = closes.diff()
        gain = delta.clip(lower=0)
        loss = (-delta).clip(lower=0)

        avg_gain = gain.rolling(window=period, min_periods=period).mean()
        avg_loss = loss.rolling(window=period, min_periods=period).mean()

        rs = avg_gain / avg_loss.replace(0, np.nan)
        return 100.0 - (100.0 / (1.0 + rs))

    @staticmethod
    def _bollinger_pct(
        closes: pd.Series, period: int = 20, num_std: float = 2.0
    ) -> pd.Series:
        """Bollinger Band %B (where price sits within the bands)."""
        sma = closes.rolling(window=period).mean()
        std = closes.rolling(window=period).std()
        upper = sma + num_std * std
        lower = sma - num_std * std
        band_width = upper - lower
        return (closes - lower) / band_width.replace(0, np.nan)
