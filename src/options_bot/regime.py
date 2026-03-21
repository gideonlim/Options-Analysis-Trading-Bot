"""Regime Detection: Hidden Markov Model for market state identification.

Implements a 3-state Gaussian HMM using the Baum-Welch (EM) algorithm
in pure numpy (no hmmlearn dependency). The three regimes are:

    BULL:       Low volatility, positive drift
    CORRECTION: Medium volatility, flat/negative drift
    CRISIS:     High volatility, large negative drift

The model is trained on a 2D observation vector:
    [log_return, realized_volatility_change]

This gives the HMM both return-level and vol-regime information.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from options_bot.models import Regime

logger = logging.getLogger(__name__)


@dataclass(slots=True)
class RegimeState:
    """Current regime detection output."""

    regime: Regime
    probabilities: dict[str, float]  # {regime_name: probability}
    timestamp: datetime = field(
        default_factory=lambda: datetime.now(timezone.utc)
    )

    @property
    def confidence(self) -> float:
        """Confidence in the detected regime (max probability)."""
        return max(self.probabilities.values()) if self.probabilities else 0.0


@dataclass(slots=True)
class HMMParams:
    """Fitted HMM parameters."""

    n_states: int = 3
    # Transition matrix A[i,j] = P(state_j | state_i)
    transition: np.ndarray = field(
        default_factory=lambda: np.array([])
    )
    # Initial state distribution
    initial: np.ndarray = field(
        default_factory=lambda: np.array([])
    )
    # Gaussian emission parameters per state
    means: np.ndarray = field(
        default_factory=lambda: np.array([])
    )
    # Covariance matrices per state
    covariances: np.ndarray = field(
        default_factory=lambda: np.array([])
    )
    # Log-likelihood of the fit
    log_likelihood: float = 0.0
    converged: bool = False


class RegimeDetector:
    """3-state HMM regime detector.

    Identifies Bull, Correction, and Crisis market regimes using
    a Hidden Markov Model trained on returns and volatility changes.

    Usage:
        detector = RegimeDetector()
        detector.fit(returns_df)
        state = detector.detect(returns_df)
    """

    def __init__(
        self,
        n_states: int = 3,
        n_iter: int = 100,
        tol: float = 1e-4,
        random_seed: int = 42,
    ) -> None:
        self._n_states = n_states
        self._n_iter = n_iter
        self._tol = tol
        self._rng = np.random.RandomState(random_seed)
        self._params: HMMParams | None = None

    @property
    def is_fitted(self) -> bool:
        return self._params is not None and self._params.converged

    def fit(self, df: pd.DataFrame, rv_window: int = 20) -> HMMParams:
        """Fit the HMM on historical data.

        Args:
            df: DataFrame with 'close' and 'log_return' columns.
            rv_window: Window for computing RV used in observations.

        Returns:
            Fitted HMMParams.
        """
        obs = self._prepare_observations(df, rv_window)
        if len(obs) < 50:
            logger.warning(
                "HMM needs 50+ observations, got %d", len(obs)
            )
            return HMMParams()

        self._params = self._baum_welch(obs)

        # Label states by mean return (ascending: crisis, correction, bull)
        self._label_states()

        logger.info(
            "HMM fit: %d observations, LL=%.2f, converged=%s",
            len(obs),
            self._params.log_likelihood,
            self._params.converged,
        )
        for i, regime in enumerate(
            [Regime.CRISIS, Regime.CORRECTION, Regime.BULL]
        ):
            if i < len(self._params.means):
                logger.info(
                    "  %s: mean_return=%.4f, mean_vol_chg=%.4f",
                    regime.value,
                    self._params.means[i, 0],
                    self._params.means[i, 1] if self._params.means.shape[1] > 1 else 0,
                )

        return self._params

    def detect(self, df: pd.DataFrame, rv_window: int = 20) -> RegimeState:
        """Detect the current market regime.

        Uses the forward algorithm to compute filtered state probabilities
        at the latest time step.

        Args:
            df: DataFrame with 'close' and 'log_return' columns.
            rv_window: Must match the window used in fit().

        Returns:
            RegimeState with current regime and probabilities.
        """
        if not self.is_fitted:
            logger.warning("HMM not fitted — returning BULL default")
            return RegimeState(
                regime=Regime.BULL,
                probabilities={
                    Regime.BULL.value: 0.34,
                    Regime.CORRECTION.value: 0.33,
                    Regime.CRISIS.value: 0.33,
                },
            )

        obs = self._prepare_observations(df, rv_window)
        if len(obs) == 0:
            return RegimeState(
                regime=Regime.BULL,
                probabilities={
                    Regime.BULL.value: 0.34,
                    Regime.CORRECTION.value: 0.33,
                    Regime.CRISIS.value: 0.33,
                },
            )

        # Forward algorithm to get filtered probabilities
        alpha = self._forward(obs)

        # Normalize last row to get state probabilities
        last_alpha = alpha[-1]
        total = np.sum(last_alpha)
        if total > 0:
            probs = last_alpha / total
        else:
            probs = np.ones(self._n_states) / self._n_states

        # Map to regime names (states sorted: crisis=0, correction=1, bull=2)
        regime_order = [Regime.CRISIS, Regime.CORRECTION, Regime.BULL]
        prob_dict = {
            regime_order[i].value: float(probs[i])
            for i in range(min(self._n_states, len(regime_order)))
        }

        # Current regime = highest probability
        best_idx = int(np.argmax(probs))
        current_regime = regime_order[min(best_idx, len(regime_order) - 1)]

        state = RegimeState(
            regime=current_regime,
            probabilities=prob_dict,
        )

        logger.info(
            "Regime detected: %s (P=%.2f%%), Bull=%.1f%%, "
            "Correction=%.1f%%, Crisis=%.1f%%",
            current_regime.value,
            state.confidence * 100,
            prob_dict.get(Regime.BULL.value, 0) * 100,
            prob_dict.get(Regime.CORRECTION.value, 0) * 100,
            prob_dict.get(Regime.CRISIS.value, 0) * 100,
        )

        return state

    def get_regime_history(
        self, df: pd.DataFrame, rv_window: int = 20
    ) -> pd.DataFrame:
        """Compute regime probabilities for each time step.

        Returns DataFrame with columns: regime, p_bull, p_correction, p_crisis.
        """
        if not self.is_fitted:
            raise RuntimeError("HMM must be fitted before getting history")

        obs = self._prepare_observations(df, rv_window)
        alpha = self._forward(obs)

        # Normalize each row
        row_sums = alpha.sum(axis=1, keepdims=True)
        row_sums[row_sums == 0] = 1.0
        probs = alpha / row_sums

        regime_order = [Regime.CRISIS, Regime.CORRECTION, Regime.BULL]

        # Build result DataFrame
        # Align with the original df index (drop warmup rows)
        warmup = len(df) - len(obs)
        result_index = df.index[warmup:]

        result = pd.DataFrame(index=result_index)
        for i, regime in enumerate(regime_order):
            if i < self._n_states:
                result[f"p_{regime.value}"] = probs[:, i]

        result["regime"] = [
            regime_order[int(np.argmax(probs[t]))].value
            for t in range(len(probs))
        ]

        return result

    # ------------------------------------------------------------------
    # Observation preparation
    # ------------------------------------------------------------------

    def _prepare_observations(
        self, df: pd.DataFrame, rv_window: int
    ) -> np.ndarray:
        """Prepare 2D observation matrix [return, vol_change]."""
        if "log_return" not in df.columns:
            return np.array([]).reshape(0, 2)

        returns = df["log_return"].values

        # Rolling realized vol (close-to-close)
        rv = pd.Series(returns).rolling(rv_window).std() * np.sqrt(252)
        rv_change = rv.diff()

        # Stack into 2D observations
        obs = np.column_stack([returns, rv_change.values])

        # Drop NaN rows
        mask = ~np.any(np.isnan(obs), axis=1)
        return obs[mask]

    # ------------------------------------------------------------------
    # Baum-Welch EM algorithm
    # ------------------------------------------------------------------

    def _baum_welch(self, obs: np.ndarray) -> HMMParams:
        """Fit HMM parameters using Baum-Welch (EM) algorithm."""
        T, d = obs.shape
        n = self._n_states

        # Initialize parameters with K-means-style seeding
        means, covs = self._initialize_emissions(obs)
        A = self._initialize_transition()
        pi = np.ones(n) / n

        prev_ll = -np.inf
        converged = False

        for iteration in range(self._n_iter):
            # E-step: forward-backward
            B = self._emission_probs(obs, means, covs)
            alpha = self._forward_with_params(obs, A, pi, B)
            beta = self._backward(obs, A, B)

            # Compute xi and gamma
            gamma_hmm = self._compute_gamma(alpha, beta)
            xi = self._compute_xi(obs, alpha, beta, A, B)

            # Log-likelihood
            ll = np.sum(np.log(np.sum(alpha, axis=1).clip(min=1e-300)))

            # Check convergence
            if abs(ll - prev_ll) < self._tol:
                converged = True
                break
            prev_ll = ll

            # M-step: update parameters
            pi = gamma_hmm[0] / gamma_hmm[0].sum()

            for i in range(n):
                # Transition probabilities
                xi_sum = xi[:, i, :].sum(axis=0)
                gamma_sum = gamma_hmm[:-1, i].sum()
                if gamma_sum > 1e-10:
                    A[i] = xi_sum / gamma_sum

                # Emission means
                w = gamma_hmm[:, i]
                w_sum = w.sum()
                if w_sum > 1e-10:
                    means[i] = np.average(obs, weights=w, axis=0)

                    # Emission covariances
                    diff = obs - means[i]
                    covs[i] = (
                        np.dot((diff * w[:, None]).T, diff) / w_sum
                    )
                    # Regularize to prevent singularity
                    covs[i] += np.eye(d) * 1e-6

        params = HMMParams(
            n_states=n,
            transition=A,
            initial=pi,
            means=means,
            covariances=covs,
            log_likelihood=float(prev_ll),
            converged=converged,
        )

        return params

    def _initialize_emissions(
        self, obs: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """Initialize emission parameters using quantile-based seeding."""
        T, d = obs.shape
        n = self._n_states

        # Sort observations by first dimension (return)
        sorted_idx = np.argsort(obs[:, 0])

        # Split into n roughly equal groups
        means = np.zeros((n, d))
        covs = np.zeros((n, d, d))

        chunk_size = T // n
        for i in range(n):
            start = i * chunk_size
            end = (i + 1) * chunk_size if i < n - 1 else T
            group = obs[sorted_idx[start:end]]
            means[i] = np.mean(group, axis=0)
            cov = np.cov(group.T)
            if cov.ndim == 0:
                covs[i] = np.array([[float(cov) + 1e-6]])
            else:
                covs[i] = cov + np.eye(d) * 1e-6

        return means, covs

    def _initialize_transition(self) -> np.ndarray:
        """Initialize transition matrix with high self-transition."""
        n = self._n_states
        A = np.full((n, n), 0.05 / (n - 1))
        np.fill_diagonal(A, 0.95)
        # Normalize rows
        A /= A.sum(axis=1, keepdims=True)
        return A

    def _emission_probs(
        self,
        obs: np.ndarray,
        means: np.ndarray,
        covs: np.ndarray,
    ) -> np.ndarray:
        """Compute emission probabilities B[t, i] = P(obs_t | state=i)."""
        T = len(obs)
        n = self._n_states
        B = np.zeros((T, n))

        for i in range(n):
            B[:, i] = self._multivariate_normal_pdf(
                obs, means[i], covs[i]
            )

        return B

    @staticmethod
    def _multivariate_normal_pdf(
        x: np.ndarray, mean: np.ndarray, cov: np.ndarray
    ) -> np.ndarray:
        """Compute multivariate Gaussian PDF for each row of x."""
        d = len(mean)
        diff = x - mean

        try:
            cov_inv = np.linalg.inv(cov)
            cov_det = np.linalg.det(cov)
        except np.linalg.LinAlgError:
            return np.full(len(x), 1e-300)

        if cov_det <= 0:
            cov_det = 1e-300

        norm_const = 1.0 / (
            math.sqrt((2 * math.pi) ** d * cov_det)
        )

        exponent = -0.5 * np.sum(diff @ cov_inv * diff, axis=1)
        return norm_const * np.exp(exponent).clip(min=1e-300)

    def _forward_with_params(
        self,
        obs: np.ndarray,
        A: np.ndarray,
        pi: np.ndarray,
        B: np.ndarray,
    ) -> np.ndarray:
        """Forward algorithm with explicit parameters."""
        T = len(obs)
        n = self._n_states
        alpha = np.zeros((T, n))

        # Initialize
        alpha[0] = pi * B[0]
        scale = alpha[0].sum()
        if scale > 0:
            alpha[0] /= scale

        # Recurse
        for t in range(1, T):
            alpha[t] = (alpha[t - 1] @ A) * B[t]
            scale = alpha[t].sum()
            if scale > 0:
                alpha[t] /= scale

        return alpha

    def _forward(self, obs: np.ndarray) -> np.ndarray:
        """Forward algorithm using fitted parameters."""
        B = self._emission_probs(
            obs, self._params.means, self._params.covariances
        )
        return self._forward_with_params(
            obs, self._params.transition, self._params.initial, B
        )

    def _backward(
        self, obs: np.ndarray, A: np.ndarray, B: np.ndarray
    ) -> np.ndarray:
        """Backward algorithm."""
        T = len(obs)
        n = self._n_states
        beta = np.zeros((T, n))
        beta[-1] = 1.0

        for t in range(T - 2, -1, -1):
            beta[t] = A @ (B[t + 1] * beta[t + 1])
            scale = beta[t].sum()
            if scale > 0:
                beta[t] /= scale

        return beta

    def _compute_gamma(
        self, alpha: np.ndarray, beta: np.ndarray
    ) -> np.ndarray:
        """Compute state occupation probabilities."""
        gamma = alpha * beta
        row_sums = gamma.sum(axis=1, keepdims=True)
        row_sums[row_sums == 0] = 1.0
        return gamma / row_sums

    def _compute_xi(
        self,
        obs: np.ndarray,
        alpha: np.ndarray,
        beta: np.ndarray,
        A: np.ndarray,
        B: np.ndarray,
    ) -> np.ndarray:
        """Compute transition probabilities xi[t, i, j]."""
        T = len(obs)
        n = self._n_states
        xi = np.zeros((T - 1, n, n))

        for t in range(T - 1):
            denom = 0.0
            for i in range(n):
                for j in range(n):
                    xi[t, i, j] = (
                        alpha[t, i] * A[i, j] * B[t + 1, j] * beta[t + 1, j]
                    )
                    denom += xi[t, i, j]

            if denom > 0:
                xi[t] /= denom

        return xi

    def _label_states(self) -> None:
        """Sort states by mean return: crisis (lowest) to bull (highest)."""
        if self._params is None or len(self._params.means) == 0:
            return

        # Sort by first dimension (return) ascending
        order = np.argsort(self._params.means[:, 0])

        self._params.means = self._params.means[order]
        self._params.covariances = self._params.covariances[order]
        self._params.transition = self._params.transition[np.ix_(order, order)]
        self._params.initial = self._params.initial[order]
