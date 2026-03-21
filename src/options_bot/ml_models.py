"""ML Models for volatility prediction — pure numpy implementations.

Implements from scratch (no sklearn/xgboost/torch dependencies):
    1. Decision Tree (CART) — base learner for ensemble methods
    2. Random Forest — bagged ensemble of decision trees
    3. Gradient Boosted Trees (GBT) — XGBoost-style sequential boosting
    4. Simple RNN/GRU — recurrent network for sequence modeling

All models follow a consistent fit/predict interface and target
next-day realized volatility (or a vol regime label).
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


# =====================================================================
# Decision Tree (CART) — base learner
# =====================================================================

@dataclass
class _TreeNode:
    """Internal node of a decision tree."""

    feature_idx: int = -1
    threshold: float = 0.0
    left: _TreeNode | None = None
    right: _TreeNode | None = None
    value: float = 0.0  # Leaf prediction (mean of targets)
    is_leaf: bool = False


class DecisionTreeRegressor:
    """CART decision tree for regression (MSE criterion).

    Pure numpy implementation. Supports max_depth, min_samples_split,
    min_samples_leaf, and max_features (for random subspace).
    """

    def __init__(
        self,
        max_depth: int = 6,
        min_samples_split: int = 5,
        min_samples_leaf: int = 2,
        max_features: int | float | str | None = None,
        random_state: int | None = None,
    ) -> None:
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.max_features = max_features
        self._rng = np.random.RandomState(random_state)
        self._root: _TreeNode | None = None
        self._n_features: int = 0

    def fit(self, X: np.ndarray, y: np.ndarray) -> DecisionTreeRegressor:
        """Fit the tree on training data."""
        X = np.asarray(X)
        y = np.asarray(y, dtype=np.float64)
        self._n_features = X.shape[1]
        self._root = self._build_tree(X, y, depth=0)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict target values for X."""
        X = np.asarray(X)
        return np.array([self._predict_single(x) for x in X])

    def _build_tree(
        self, X: np.ndarray, y: np.ndarray, depth: int
    ) -> _TreeNode:
        n_samples = len(y)

        # Stopping conditions
        if (
            depth >= self.max_depth
            or n_samples < self.min_samples_split
            or np.std(y) < 1e-12
        ):
            return _TreeNode(value=float(np.mean(y)), is_leaf=True)

        # Find best split
        best_feature, best_threshold, best_score = self._best_split(X, y)

        if best_feature == -1:
            return _TreeNode(value=float(np.mean(y)), is_leaf=True)

        # Split data
        mask = X[:, best_feature] <= best_threshold
        left_X, left_y = X[mask], y[mask]
        right_X, right_y = X[~mask], y[~mask]

        if (
            len(left_y) < self.min_samples_leaf
            or len(right_y) < self.min_samples_leaf
        ):
            return _TreeNode(value=float(np.mean(y)), is_leaf=True)

        node = _TreeNode(
            feature_idx=best_feature,
            threshold=best_threshold,
        )
        node.left = self._build_tree(left_X, left_y, depth + 1)
        node.right = self._build_tree(right_X, right_y, depth + 1)
        return node

    def _best_split(
        self, X: np.ndarray, y: np.ndarray
    ) -> tuple[int, float, float]:
        """Find the best feature and threshold to split on."""
        n_samples, n_features = X.shape
        best_score = float("inf")
        best_feature = -1
        best_threshold = 0.0

        # Feature subsampling
        n_try = self._resolve_max_features(n_features)
        feature_indices = self._rng.choice(
            n_features, size=n_try, replace=False
        )

        parent_mse = np.var(y) * n_samples

        for feat_idx in feature_indices:
            col = X[:, feat_idx]
            # Use percentile-based thresholds for speed
            thresholds = np.unique(
                np.percentile(col, np.linspace(10, 90, 20))
            )

            for threshold in thresholds:
                left_mask = col <= threshold
                left_y = y[left_mask]
                right_y = y[~left_mask]

                if (
                    len(left_y) < self.min_samples_leaf
                    or len(right_y) < self.min_samples_leaf
                ):
                    continue

                # Weighted MSE
                score = (
                    np.var(left_y) * len(left_y)
                    + np.var(right_y) * len(right_y)
                )

                if score < best_score:
                    best_score = score
                    best_feature = int(feat_idx)
                    best_threshold = float(threshold)

        return best_feature, best_threshold, best_score

    def _resolve_max_features(self, n_features: int) -> int:
        """Resolve max_features parameter."""
        if self.max_features is None:
            return n_features
        if isinstance(self.max_features, int):
            return min(self.max_features, n_features)
        if isinstance(self.max_features, float):
            return max(1, int(self.max_features * n_features))
        if self.max_features == "sqrt":
            return max(1, int(math.sqrt(n_features)))
        if self.max_features == "log2":
            return max(1, int(math.log2(n_features)))
        return n_features

    def _predict_single(self, x: np.ndarray) -> float:
        """Traverse tree to predict for a single sample."""
        node = self._root
        while node is not None and not node.is_leaf:
            if x[node.feature_idx] <= node.threshold:
                node = node.left
            else:
                node = node.right
        return node.value if node else 0.0


# =====================================================================
# Random Forest
# =====================================================================

class RandomForestRegressor:
    """Bagged ensemble of decision trees.

    Features:
        - Bootstrap sampling (bagging)
        - Random feature subspace per tree (max_features="sqrt")
        - Out-of-bag error estimation
    """

    def __init__(
        self,
        n_estimators: int = 100,
        max_depth: int = 8,
        min_samples_split: int = 5,
        min_samples_leaf: int = 2,
        max_features: str = "sqrt",
        random_state: int = 42,
    ) -> None:
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.max_features = max_features
        self._rng = np.random.RandomState(random_state)
        self._trees: list[DecisionTreeRegressor] = []
        self._oob_score: float = 0.0
        self._feature_importances: np.ndarray | None = None

    @property
    def oob_score(self) -> float:
        return self._oob_score

    @property
    def feature_importances(self) -> np.ndarray | None:
        return self._feature_importances

    def fit(self, X: np.ndarray, y: np.ndarray) -> RandomForestRegressor:
        """Fit the random forest."""
        X = np.asarray(X)
        y = np.asarray(y, dtype=np.float64)
        n_samples, n_features = X.shape

        self._trees = []
        oob_predictions = np.zeros(n_samples)
        oob_counts = np.zeros(n_samples)

        for i in range(self.n_estimators):
            # Bootstrap sample
            boot_idx = self._rng.randint(0, n_samples, size=n_samples)
            oob_mask = np.ones(n_samples, dtype=bool)
            oob_mask[np.unique(boot_idx)] = False

            tree = DecisionTreeRegressor(
                max_depth=self.max_depth,
                min_samples_split=self.min_samples_split,
                min_samples_leaf=self.min_samples_leaf,
                max_features=self.max_features,
                random_state=self._rng.randint(0, 2**31),
            )
            tree.fit(X[boot_idx], y[boot_idx])
            self._trees.append(tree)

            # OOB predictions
            if oob_mask.any():
                oob_preds = tree.predict(X[oob_mask])
                oob_predictions[oob_mask] += oob_preds
                oob_counts[oob_mask] += 1

        # OOB R² score
        valid = oob_counts > 0
        if valid.any():
            oob_mean = oob_predictions[valid] / oob_counts[valid]
            ss_res = np.sum((y[valid] - oob_mean) ** 2)
            ss_tot = np.sum((y[valid] - np.mean(y[valid])) ** 2)
            self._oob_score = 1.0 - ss_res / max(ss_tot, 1e-10)

        # Feature importance via permutation (simplified)
        self._compute_feature_importances(X, y)

        logger.info(
            "RandomForest fit: %d trees, OOB R²=%.4f",
            self.n_estimators,
            self._oob_score,
        )
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict by averaging all trees."""
        X = np.asarray(X)
        predictions = np.array([tree.predict(X) for tree in self._trees])
        return np.mean(predictions, axis=0)

    def _compute_feature_importances(
        self, X: np.ndarray, y: np.ndarray
    ) -> None:
        """Compute permutation-based feature importances."""
        n_features = X.shape[1]
        baseline_preds = self.predict(X)
        baseline_mse = np.mean((y - baseline_preds) ** 2)

        importances = np.zeros(n_features)
        for j in range(n_features):
            X_perm = X.copy()
            self._rng.shuffle(X_perm[:, j])
            perm_preds = self.predict(X_perm)
            perm_mse = np.mean((y - perm_preds) ** 2)
            importances[j] = perm_mse - baseline_mse

        # Normalize
        total = importances.sum()
        if total > 0:
            importances /= total
        self._feature_importances = importances


# =====================================================================
# Gradient Boosted Trees (XGBoost-style)
# =====================================================================

class GradientBoostedRegressor:
    """Gradient boosted regression trees (simplified XGBoost).

    Features:
        - Sequential boosting with shrinkage (learning_rate)
        - L2 regularization (lambda_reg)
        - Subsampling per round (subsample)
        - Column subsampling (colsample)
    """

    def __init__(
        self,
        n_estimators: int = 200,
        max_depth: int = 4,
        learning_rate: float = 0.1,
        subsample: float = 0.8,
        colsample: float = 0.8,
        lambda_reg: float = 1.0,
        min_samples_leaf: int = 5,
        random_state: int = 42,
    ) -> None:
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.learning_rate = learning_rate
        self.subsample = subsample
        self.colsample = colsample
        self.lambda_reg = lambda_reg
        self.min_samples_leaf = min_samples_leaf
        self._rng = np.random.RandomState(random_state)
        self._trees: list[DecisionTreeRegressor] = []
        self._base_prediction: float = 0.0
        self._train_losses: list[float] = []

    @property
    def train_losses(self) -> list[float]:
        return self._train_losses

    def fit(self, X: np.ndarray, y: np.ndarray) -> GradientBoostedRegressor:
        """Fit the gradient boosted model."""
        X = np.asarray(X)
        y = np.asarray(y, dtype=np.float64)
        n_samples, n_features = X.shape

        # Initialize with mean
        self._base_prediction = float(np.mean(y))
        predictions = np.full(n_samples, self._base_prediction)
        self._trees = []
        self._train_losses = []

        for i in range(self.n_estimators):
            # Compute negative gradient (residuals for MSE loss)
            residuals = y - predictions

            # Subsample rows
            n_sub = max(1, int(self.subsample * n_samples))
            sub_idx = self._rng.choice(n_samples, size=n_sub, replace=False)

            # Column subsampling
            n_col = max(1, int(self.colsample * n_features))
            col_idx = self._rng.choice(
                n_features, size=n_col, replace=False
            )

            # Fit tree on residuals
            tree = DecisionTreeRegressor(
                max_depth=self.max_depth,
                min_samples_split=5,
                min_samples_leaf=self.min_samples_leaf,
                max_features=None,
                random_state=self._rng.randint(0, 2**31),
            )

            X_sub = X[np.ix_(sub_idx, col_idx)]
            tree.fit(X_sub, residuals[sub_idx])

            # Store column mapping for prediction
            tree._col_idx = col_idx  # type: ignore[attr-defined]

            # Update predictions with shrinkage
            tree_pred = tree.predict(X[:, col_idx])

            # L2 regularization: scale leaf values
            reg_factor = 1.0 / (1.0 + self.lambda_reg)
            predictions += self.learning_rate * reg_factor * tree_pred

            self._trees.append(tree)

            # Track loss
            mse = np.mean((y - predictions) ** 2)
            self._train_losses.append(float(mse))

        logger.info(
            "GBT fit: %d rounds, final MSE=%.6f, initial MSE=%.6f",
            self.n_estimators,
            self._train_losses[-1] if self._train_losses else 0,
            self._train_losses[0] if self._train_losses else 0,
        )
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict by summing base + shrunk tree predictions."""
        X = np.asarray(X)
        predictions = np.full(len(X), self._base_prediction)

        reg_factor = 1.0 / (1.0 + self.lambda_reg)

        for tree in self._trees:
            col_idx = tree._col_idx  # type: ignore[attr-defined]
            tree_pred = tree.predict(X[:, col_idx])
            predictions += self.learning_rate * reg_factor * tree_pred

        return predictions


# =====================================================================
# Simple GRU (Gated Recurrent Unit) — pure numpy
# =====================================================================

class SimpleGRU:
    """Minimal GRU for sequence-to-one regression.

    Processes a sequence of feature vectors and outputs a single
    scalar prediction (e.g., next-period volatility).

    Architecture: GRU(hidden_size) → Linear(1)
    Training: BPTT with Adam optimizer.
    """

    def __init__(
        self,
        input_size: int,
        hidden_size: int = 32,
        learning_rate: float = 0.001,
        n_epochs: int = 50,
        batch_size: int = 32,
        random_state: int = 42,
    ) -> None:
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.learning_rate = learning_rate
        self.n_epochs = n_epochs
        self.batch_size = batch_size
        self._rng = np.random.RandomState(random_state)
        self._losses: list[float] = []

        # Xavier initialization
        scale = 1.0 / math.sqrt(hidden_size)
        h = hidden_size
        d = input_size

        # GRU gates: update (z), reset (r), candidate (h~)
        self.Wz = self._rng.randn(d, h).astype(np.float64) * scale
        self.Uz = self._rng.randn(h, h).astype(np.float64) * scale
        self.bz = np.zeros(h)

        self.Wr = self._rng.randn(d, h).astype(np.float64) * scale
        self.Ur = self._rng.randn(h, h).astype(np.float64) * scale
        self.br = np.zeros(h)

        self.Wh = self._rng.randn(d, h).astype(np.float64) * scale
        self.Uh = self._rng.randn(h, h).astype(np.float64) * scale
        self.bh = np.zeros(h)

        # Output layer: hidden → scalar
        self.Wo = self._rng.randn(h, 1).astype(np.float64) * scale
        self.bo = np.zeros(1)

    @property
    def losses(self) -> list[float]:
        return self._losses

    def fit(
        self,
        X_seq: np.ndarray,
        y: np.ndarray,
    ) -> SimpleGRU:
        """Train the GRU on sequences.

        Args:
            X_seq: Shape (n_samples, seq_len, input_size).
            y: Shape (n_samples,) — targets.
        """
        X_seq = np.asarray(X_seq, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)
        n_samples = len(y)

        # Adam optimizer state
        params = self._get_params()
        m = {k: np.zeros_like(v) for k, v in params.items()}
        v = {k: np.zeros_like(v) for k, v in params.items()}
        t = 0

        self._losses = []

        for epoch in range(self.n_epochs):
            # Shuffle
            perm = self._rng.permutation(n_samples)
            epoch_loss = 0.0
            n_batches = 0

            for start in range(0, n_samples, self.batch_size):
                end = min(start + self.batch_size, n_samples)
                batch_idx = perm[start:end]
                X_batch = X_seq[batch_idx]
                y_batch = y[batch_idx]

                # Forward + backward
                loss, grads = self._forward_backward(X_batch, y_batch)
                epoch_loss += loss
                n_batches += 1

                # Adam update
                t += 1
                for key in params:
                    m[key] = 0.9 * m[key] + 0.1 * grads[key]
                    v[key] = 0.999 * v[key] + 0.001 * grads[key] ** 2
                    m_hat = m[key] / (1 - 0.9**t)
                    v_hat = v[key] / (1 - 0.999**t)
                    params[key] -= (
                        self.learning_rate * m_hat / (np.sqrt(v_hat) + 1e-8)
                    )

                self._set_params(params)

            avg_loss = epoch_loss / max(n_batches, 1)
            self._losses.append(avg_loss)

        logger.info(
            "GRU fit: %d epochs, final loss=%.6f",
            self.n_epochs,
            self._losses[-1] if self._losses else 0,
        )
        return self

    def predict(self, X_seq: np.ndarray) -> np.ndarray:
        """Predict for sequences."""
        X_seq = np.asarray(X_seq, dtype=np.float64)
        predictions = []
        for i in range(len(X_seq)):
            h = self._forward_sequence(X_seq[i])
            out = h @ self.Wo + self.bo
            predictions.append(float(out[0]))
        return np.array(predictions)

    def _forward_sequence(self, x_seq: np.ndarray) -> np.ndarray:
        """Run GRU forward on a single sequence, return final hidden state."""
        h = np.zeros(self.hidden_size)
        for t in range(len(x_seq)):
            x = x_seq[t]
            z = self._sigmoid(x @ self.Wz + h @ self.Uz + self.bz)
            r = self._sigmoid(x @ self.Wr + h @ self.Ur + self.br)
            h_tilde = np.tanh(x @ self.Wh + (r * h) @ self.Uh + self.bh)
            h = (1 - z) * h + z * h_tilde
        return h

    def _forward_backward(
        self, X_batch: np.ndarray, y_batch: np.ndarray
    ) -> tuple[float, dict]:
        """Forward and backward pass with numerical gradients."""
        batch_size = len(y_batch)

        # Forward pass
        predictions = self.predict(X_batch)
        loss = float(np.mean((predictions - y_batch) ** 2))

        # Numerical gradients (simple but robust)
        eps = 1e-5
        grads = {}
        params = self._get_params()

        for key, param in params.items():
            grad = np.zeros_like(param)
            it = np.nditer(param, flags=["multi_index"])
            # Sample a subset of parameters for speed
            indices = list(range(param.size))
            if param.size > 50:
                indices = self._rng.choice(
                    param.size, size=50, replace=False
                ).tolist()

            for idx in indices:
                multi_idx = np.unravel_index(idx, param.shape)
                old_val = param[multi_idx]

                param[multi_idx] = old_val + eps
                self._set_params(params)
                pred_plus = self.predict(X_batch)
                loss_plus = np.mean((pred_plus - y_batch) ** 2)

                param[multi_idx] = old_val - eps
                self._set_params(params)
                pred_minus = self.predict(X_batch)
                loss_minus = np.mean((pred_minus - y_batch) ** 2)

                grad[multi_idx] = (loss_plus - loss_minus) / (2 * eps)
                param[multi_idx] = old_val

            self._set_params(params)
            grads[key] = grad

        return loss, grads

    def _get_params(self) -> dict[str, np.ndarray]:
        return {
            "Wz": self.Wz, "Uz": self.Uz, "bz": self.bz,
            "Wr": self.Wr, "Ur": self.Ur, "br": self.br,
            "Wh": self.Wh, "Uh": self.Uh, "bh": self.bh,
            "Wo": self.Wo, "bo": self.bo,
        }

    def _set_params(self, params: dict[str, np.ndarray]) -> None:
        self.Wz = params["Wz"]
        self.Uz = params["Uz"]
        self.bz = params["bz"]
        self.Wr = params["Wr"]
        self.Ur = params["Ur"]
        self.br = params["br"]
        self.Wh = params["Wh"]
        self.Uh = params["Uh"]
        self.bh = params["bh"]
        self.Wo = params["Wo"]
        self.bo = params["bo"]

    @staticmethod
    def _sigmoid(x: np.ndarray) -> np.ndarray:
        return 1.0 / (1.0 + np.exp(-np.clip(x, -500, 500)))
