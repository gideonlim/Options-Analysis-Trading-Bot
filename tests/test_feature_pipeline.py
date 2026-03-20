"""Tests for the Feature Pipeline (offline, no API calls)."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest

from options_bot.feature_pipeline import FeaturePipeline


class TestFeaturePipelineHelpers:
    """Test the static helper methods (RSI, ATR, Bollinger %B)."""

    def test_rsi_bounded(self, sample_ohlcv_df: pd.DataFrame) -> None:
        rsi = FeaturePipeline._rsi(sample_ohlcv_df["close"])
        valid = rsi.dropna()
        assert (valid >= 0).all()
        assert (valid <= 100).all()

    def test_rsi_overbought_on_uptrend(self) -> None:
        """Strong uptrend should produce RSI > 70."""
        closes = pd.Series(range(100, 200))  # Pure uptrend
        rsi = FeaturePipeline._rsi(closes.astype(float), period=14)
        assert rsi.iloc[-1] > 70

    def test_rsi_oversold_on_downtrend(self) -> None:
        closes = pd.Series(range(200, 100, -1))  # Pure downtrend
        rsi = FeaturePipeline._rsi(closes.astype(float), period=14)
        assert rsi.iloc[-1] < 30

    def test_atr_positive(self, sample_ohlcv_df: pd.DataFrame) -> None:
        atr = FeaturePipeline._average_true_range(sample_ohlcv_df)
        valid = atr.dropna()
        assert (valid > 0).all()

    def test_bollinger_pct_bounded(
        self, sample_ohlcv_df: pd.DataFrame
    ) -> None:
        bb = FeaturePipeline._bollinger_pct(sample_ohlcv_df["close"])
        valid = bb.dropna()
        # Most values should be between -0.5 and 1.5
        assert valid.median() > 0
        assert valid.median() < 1


class TestFeatureHistory:
    """Test feature history computation with mocked DataEngine."""

    def test_feature_history_shape(
        self, sample_ohlcv_df: pd.DataFrame
    ) -> None:
        mock_engine = MagicMock()
        mock_engine.get_price_dataframe.return_value = sample_ohlcv_df

        mock_config = MagicMock()
        mock_config.trading.symbols = ["SPY"]

        pipeline = FeaturePipeline(mock_engine, mock_config)
        features = pipeline.compute_feature_history("SPY")

        # Should have many columns
        assert len(features.columns) >= 15
        # Should have rows (after dropna)
        assert len(features) > 100

    def test_feature_history_no_nans(
        self, sample_ohlcv_df: pd.DataFrame
    ) -> None:
        mock_engine = MagicMock()
        mock_engine.get_price_dataframe.return_value = sample_ohlcv_df

        mock_config = MagicMock()
        pipeline = FeaturePipeline(mock_engine, mock_config)
        features = pipeline.compute_feature_history("SPY")

        # After dropna, should have zero NaN values
        assert features.isna().sum().sum() == 0

    def test_feature_history_contains_rv_columns(
        self, sample_ohlcv_df: pd.DataFrame
    ) -> None:
        mock_engine = MagicMock()
        mock_engine.get_price_dataframe.return_value = sample_ohlcv_df

        mock_config = MagicMock()
        pipeline = FeaturePipeline(mock_engine, mock_config)
        features = pipeline.compute_feature_history("SPY")

        expected_cols = [
            "rv_gk_10d", "rv_gk_20d", "rv_gk_60d",
            "rv_cc_20d", "rv_park_20d", "rv_yz_20d",
            "rsi_14", "atr_14", "bb_pct",
        ]
        for col in expected_cols:
            assert col in features.columns, f"Missing column: {col}"
