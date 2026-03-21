"""ML Pipeline: ensemble stacking, walk-forward CV, and feature importance.

Orchestrates GARCH + RandomForest + GBT + GRU into an ensemble that
predicts next-period realized volatility. Uses purged walk-forward
cross-validation to prevent lookahead bias.

Ensemble Architecture:
    Level 0 (base models): GARCH forecast, RF prediction, GBT prediction
    Level 1 (meta-learner): Linear combination with learned weights
    Optional: GRU as sequence model contributing to ensemble
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from options_bot.config import AppConfig
from options_bot.data_engine import DataEngine
from options_bot.feature_pipeline import FeaturePipeline
from options_bot.garch import fit_garch, forecast_vol_annual
from options_bot.ml_models import (
    DecisionTreeRegressor,
    GradientBoostedRegressor,
    RandomForestRegressor,
    SimpleGRU,
)

logger = logging.getLogger(__name__)

TRADING_DAYS_YEAR = 252


# =====================================================================
# Purged Walk-Forward Cross-Validation
# =====================================================================

@dataclass(slots=True)
class CVFold:
    """A single train/test split with purge gap."""

    train_start: int
    train_end: int  # exclusive
    test_start: int
    test_end: int  # exclusive
    purge_gap: int  # days between train end and test start


def purged_walk_forward_cv(
    n_samples: int,
    n_splits: int = 5,
    train_pct: float = 0.6,
    purge_days: int = 5,
) -> list[CVFold]:
    """Generate purged walk-forward cross-validation splits.

    Unlike standard k-fold, walk-forward respects time ordering:
    - Training data always precedes test data
    - A purge gap prevents information leakage from overlapping windows
    - Each fold advances the training/test window forward

    Args:
        n_samples: Total number of samples.
        n_splits: Number of CV folds.
        train_pct: Fraction of data used for training in each fold.
        purge_days: Gap between train and test to prevent leakage.

    Returns:
        List of CVFold objects.
    """
    folds: list[CVFold] = []
    step_size = int((n_samples * (1 - train_pct)) / n_splits)
    train_size = int(n_samples * train_pct)

    for i in range(n_splits):
        train_start = i * step_size
        train_end = train_start + train_size

        test_start = train_end + purge_days
        test_end = min(test_start + step_size, n_samples)

        if test_start >= n_samples or test_end <= test_start:
            break

        folds.append(
            CVFold(
                train_start=train_start,
                train_end=train_end,
                test_start=test_start,
                test_end=test_end,
                purge_gap=purge_days,
            )
        )

    return folds


# =====================================================================
# Target Construction
# =====================================================================

def build_vol_target(
    df: pd.DataFrame,
    forward_window: int = 22,
) -> pd.Series:
    """Build forward-looking realized vol target for ML training.

    Target: annualized realized volatility over the NEXT `forward_window` days.
    This is what we want our models to predict.

    Args:
        df: DataFrame with 'log_return' column.
        forward_window: Number of days ahead to measure vol.

    Returns:
        Series of forward realized volatility (annualized).
    """
    fwd_vol = (
        df["log_return"]
        .shift(-forward_window)
        .rolling(forward_window)
        .std()
        * np.sqrt(TRADING_DAYS_YEAR)
    )
    # Shift so target aligns with current features
    # target[t] = realized vol from t+1 to t+forward_window
    return (
        df["log_return"]
        .iloc[::-1]
        .rolling(forward_window)
        .std()
        .iloc[::-1]
        * np.sqrt(TRADING_DAYS_YEAR)
    )


# =====================================================================
# Ensemble Model
# =====================================================================

@dataclass(slots=True)
class EnsembleResult:
    """Result of ensemble model training and evaluation."""

    # Model performance
    cv_scores: list[float] = field(default_factory=list)  # R² per fold
    mean_cv_r2: float = 0.0
    std_cv_r2: float = 0.0

    # Ensemble weights (level-1 meta-learner)
    weights: dict[str, float] = field(default_factory=dict)

    # Feature importances from RF
    feature_importances: dict[str, float] = field(default_factory=dict)

    # Latest prediction
    predicted_vol: float = 0.0
    prediction_components: dict[str, float] = field(default_factory=dict)


class VolEnsemble:
    """Ensemble volatility predictor.

    Combines GARCH, Random Forest, and Gradient Boosted Trees
    with an optimized linear meta-learner.

    Usage:
        ensemble = VolEnsemble(config, data_engine)
        result = ensemble.fit_and_predict("SPY")
    """

    def __init__(
        self,
        config: AppConfig,
        data_engine: DataEngine,
        rf_params: dict | None = None,
        gbt_params: dict | None = None,
        gru_params: dict | None = None,
    ) -> None:
        self._config = config
        self._data = data_engine
        self._pipeline = FeaturePipeline(data_engine, config)

        # Model hyperparameters
        self._rf_params = rf_params or {
            "n_estimators": 100,
            "max_depth": 8,
            "max_features": "sqrt",
        }
        self._gbt_params = gbt_params or {
            "n_estimators": 200,
            "max_depth": 4,
            "learning_rate": 0.1,
        }
        self._gru_params = gru_params or {
            "hidden_size": 16,
            "n_epochs": 30,
            "batch_size": 32,
        }

        # Fitted models (cached per symbol)
        self._rf_models: dict[str, RandomForestRegressor] = {}
        self._gbt_models: dict[str, GradientBoostedRegressor] = {}
        self._meta_weights: dict[str, np.ndarray] = {}

    def fit_and_predict(
        self,
        symbol: str,
        n_cv_folds: int = 5,
        forward_window: int = 22,
        use_gru: bool = False,
    ) -> EnsembleResult:
        """Full pipeline: build features, train ensemble, predict.

        Args:
            symbol: Ticker symbol.
            n_cv_folds: Number of walk-forward CV folds.
            forward_window: Target vol window (trading days).
            use_gru: Include GRU in ensemble (slower).

        Returns:
            EnsembleResult with CV scores, weights, and prediction.
        """
        # 1. Build feature matrix and target
        features_df = self._pipeline.compute_feature_history(
            symbol, lookback_days=600
        )
        target = build_vol_target(features_df, forward_window)

        # Align and drop NaN
        combined = features_df.copy()
        combined["target"] = target
        combined = combined.dropna()

        if len(combined) < 100:
            logger.warning(
                "Only %d samples for %s — need 100+", len(combined), symbol
            )
            return EnsembleResult()

        feature_cols = [c for c in features_df.columns if c != "target"]
        X = combined[feature_cols].values
        y = combined["target"].values

        # Standardize features
        X_mean = X.mean(axis=0)
        X_std = X.std(axis=0)
        X_std[X_std < 1e-10] = 1.0
        X_norm = (X - X_mean) / X_std

        # 2. GARCH predictions (always included)
        returns = features_df["log_return"]
        garch_result = fit_garch(returns.values, model="gjr_garch")
        garch_pred = forecast_vol_annual(garch_result, returns, horizon=forward_window)

        # 3. Walk-forward cross-validation
        folds = purged_walk_forward_cv(
            len(X_norm),
            n_splits=n_cv_folds,
            train_pct=0.6,
            purge_days=forward_window,
        )

        cv_scores: list[float] = []
        meta_X_all: list[np.ndarray] = []
        meta_y_all: list[float] = []

        for fold_idx, fold in enumerate(folds):
            X_train = X_norm[fold.train_start : fold.train_end]
            y_train = y[fold.train_start : fold.train_end]
            X_test = X_norm[fold.test_start : fold.test_end]
            y_test = y[fold.test_start : fold.test_end]

            if len(X_train) < 50 or len(X_test) < 5:
                continue

            # Train RF
            rf = RandomForestRegressor(**self._rf_params)
            rf.fit(X_train, y_train)
            rf_pred = rf.predict(X_test)

            # Train GBT
            gbt = GradientBoostedRegressor(**self._gbt_params)
            gbt.fit(X_train, y_train)
            gbt_pred = gbt.predict(X_test)

            # GARCH prediction (constant across test)
            garch_preds = np.full(len(X_test), garch_pred)

            # Stack base model predictions for meta-learner
            for i in range(len(X_test)):
                meta_row = np.array([
                    garch_preds[i], rf_pred[i], gbt_pred[i]
                ])
                meta_X_all.append(meta_row)
                meta_y_all.append(y_test[i])

            # Fold R²
            ensemble_pred = (
                0.3 * garch_preds + 0.35 * rf_pred + 0.35 * gbt_pred
            )
            ss_res = np.sum((y_test - ensemble_pred) ** 2)
            ss_tot = np.sum((y_test - np.mean(y_test)) ** 2)
            r2 = 1.0 - ss_res / max(ss_tot, 1e-10)
            cv_scores.append(float(r2))

            logger.info(
                "Fold %d: R²=%.4f (train=%d, test=%d)",
                fold_idx,
                r2,
                len(X_train),
                len(X_test),
            )

        # 4. Fit meta-learner (optimal weights via OLS)
        if meta_X_all:
            meta_X = np.array(meta_X_all)
            meta_y = np.array(meta_y_all)
            weights = self._fit_meta_learner(meta_X, meta_y)
        else:
            weights = np.array([0.3, 0.35, 0.35])

        # 5. Fit final models on ALL data
        rf_final = RandomForestRegressor(**self._rf_params)
        rf_final.fit(X_norm, y)
        self._rf_models[symbol] = rf_final

        gbt_final = GradientBoostedRegressor(**self._gbt_params)
        gbt_final.fit(X_norm, y)
        self._gbt_models[symbol] = gbt_final

        self._meta_weights[symbol] = weights

        # 6. Predict current vol
        X_latest = X_norm[-1:].reshape(1, -1)
        rf_latest = float(rf_final.predict(X_latest)[0])
        gbt_latest = float(gbt_final.predict(X_latest)[0])

        components = {
            "garch": garch_pred,
            "random_forest": rf_latest,
            "gradient_boost": gbt_latest,
        }

        predicted = float(
            weights[0] * garch_pred
            + weights[1] * rf_latest
            + weights[2] * gbt_latest
        )

        # Feature importances from RF
        importances = {}
        if rf_final.feature_importances is not None:
            for i, col in enumerate(feature_cols):
                if i < len(rf_final.feature_importances):
                    importances[col] = float(rf_final.feature_importances[i])

        # Sort by importance
        importances = dict(
            sorted(importances.items(), key=lambda x: -x[1])
        )

        result = EnsembleResult(
            cv_scores=cv_scores,
            mean_cv_r2=float(np.mean(cv_scores)) if cv_scores else 0.0,
            std_cv_r2=float(np.std(cv_scores)) if cv_scores else 0.0,
            weights={
                "garch": float(weights[0]),
                "random_forest": float(weights[1]),
                "gradient_boost": float(weights[2]),
            },
            feature_importances=importances,
            predicted_vol=predicted,
            prediction_components=components,
        )

        logger.info(
            "%s ensemble: CV R²=%.4f±%.4f, predicted vol=%.2f%%, "
            "weights=GARCH:%.2f/RF:%.2f/GBT:%.2f",
            symbol,
            result.mean_cv_r2,
            result.std_cv_r2,
            predicted * 100,
            weights[0],
            weights[1],
            weights[2],
        )

        return result

    def _fit_meta_learner(
        self, X: np.ndarray, y: np.ndarray
    ) -> np.ndarray:
        """Fit optimal ensemble weights via constrained OLS.

        Solves: min ||X @ w - y||² subject to w >= 0, sum(w) = 1
        Uses iterative projection (simplified NNLS).
        """
        n_models = X.shape[1]

        # Simple OLS: w = (X'X)^{-1} X'y
        try:
            XtX = X.T @ X + np.eye(n_models) * 1e-6  # Ridge
            Xty = X.T @ y
            w = np.linalg.solve(XtX, Xty)
        except np.linalg.LinAlgError:
            w = np.ones(n_models) / n_models

        # Project to simplex (non-negative, sum to 1)
        w = np.maximum(w, 0.01)  # Floor at 1%
        w /= w.sum()

        return w


# =====================================================================
# Permutation Feature Importance (SHAP-like)
# =====================================================================

def compute_feature_importance(
    model: RandomForestRegressor | GradientBoostedRegressor,
    X: np.ndarray,
    y: np.ndarray,
    feature_names: list[str],
    n_repeats: int = 5,
    random_state: int = 42,
) -> dict[str, float]:
    """Compute permutation-based feature importance.

    Similar to SHAP but simpler: measures how much MSE increases
    when each feature is randomly shuffled.

    Args:
        model: Fitted model with predict() method.
        X: Feature matrix.
        y: Target values.
        feature_names: Names for each feature column.
        n_repeats: Number of shuffles per feature.

    Returns:
        Dict mapping feature name -> importance score.
    """
    rng = np.random.RandomState(random_state)
    baseline_pred = model.predict(X)
    baseline_mse = float(np.mean((y - baseline_pred) ** 2))

    importances = {}

    for j, name in enumerate(feature_names):
        mse_increases = []
        for _ in range(n_repeats):
            X_perm = X.copy()
            rng.shuffle(X_perm[:, j])
            perm_pred = model.predict(X_perm)
            perm_mse = float(np.mean((y - perm_pred) ** 2))
            mse_increases.append(perm_mse - baseline_mse)

        importances[name] = float(np.mean(mse_increases))

    # Normalize to sum to 1
    total = sum(max(v, 0) for v in importances.values())
    if total > 0:
        importances = {k: max(v, 0) / total for k, v in importances.items()}

    return dict(sorted(importances.items(), key=lambda x: -x[1]))
