"""GARCH volatility forecasting — pure numpy implementation.

Implements GARCH(1,1) and GJR-GARCH(1,1) for conditional variance
forecasting. Uses Maximum Likelihood Estimation (MLE) via scipy-free
optimization (Nelder-Mead simplex in pure numpy).

The GARCH(1,1) model:
    σ²_t = ω + α·ε²_{t-1} + β·σ²_{t-1}

The GJR-GARCH(1,1) model (asymmetric / leverage effect):
    σ²_t = ω + (α + γ·I_{t-1})·ε²_{t-1} + β·σ²_{t-1}
    where I_{t-1} = 1 if ε_{t-1} < 0 (bad news has bigger impact)

All volatility values are annualized (√252 scaling).
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

TRADING_DAYS_YEAR = 252


@dataclass(slots=True)
class GARCHResult:
    """Result of GARCH model fitting."""

    model_type: str  # "garch" or "gjr_garch"
    omega: float = 0.0
    alpha: float = 0.0
    beta: float = 0.0
    gamma: float = 0.0  # GJR leverage term (0 for standard GARCH)
    log_likelihood: float = 0.0
    n_obs: int = 0
    converged: bool = False

    # Fitted conditional variance series
    conditional_variance: np.ndarray = field(
        default_factory=lambda: np.array([])
    )

    @property
    def persistence(self) -> float:
        """α + β + γ/2 — must be < 1 for stationarity."""
        return self.alpha + self.beta + self.gamma / 2.0

    @property
    def unconditional_variance(self) -> float:
        """Long-run variance: ω / (1 - α - β - γ/2)."""
        denom = 1.0 - self.persistence
        if denom <= 0:
            return self.omega / 0.01  # Near-unit-root fallback
        return self.omega / denom

    @property
    def unconditional_vol_annual(self) -> float:
        """Annualized long-run volatility."""
        return math.sqrt(self.unconditional_variance * TRADING_DAYS_YEAR)

    @property
    def half_life(self) -> float:
        """Half-life of volatility shocks in trading days."""
        p = self.persistence
        if p <= 0 or p >= 1:
            return float("inf")
        return math.log(0.5) / math.log(p)


def fit_garch(
    returns: np.ndarray | pd.Series,
    model: str = "garch",
    max_iter: int = 500,
    tol: float = 1e-8,
) -> GARCHResult:
    """Fit a GARCH(1,1) or GJR-GARCH(1,1) model via MLE.

    Uses Nelder-Mead simplex optimization (no scipy needed).

    Args:
        returns: Array of log returns (not percentage).
        model: "garch" or "gjr_garch".
        max_iter: Maximum optimization iterations.
        tol: Convergence tolerance.

    Returns:
        GARCHResult with fitted parameters and conditional variance series.
    """
    if isinstance(returns, pd.Series):
        returns = returns.dropna().values

    returns = np.asarray(returns, dtype=np.float64)
    n = len(returns)

    if n < 50:
        logger.warning("GARCH requires 50+ observations, got %d", n)
        return GARCHResult(model_type=model, n_obs=n)

    # Demean returns
    mu = np.mean(returns)
    eps = returns - mu

    # Sample variance for initialization
    sample_var = np.var(eps)

    is_gjr = model.lower() == "gjr_garch"

    # Initial parameters: [omega, alpha, beta] or [omega, alpha, beta, gamma]
    if is_gjr:
        x0 = np.array([
            sample_var * 0.05,  # omega
            0.05,               # alpha
            0.90,               # beta
            0.05,               # gamma (leverage)
        ])
    else:
        x0 = np.array([
            sample_var * 0.05,  # omega
            0.07,               # alpha
            0.90,               # beta
        ])

    def neg_log_likelihood(params: np.ndarray) -> float:
        """Negative Gaussian log-likelihood for GARCH."""
        if is_gjr:
            omega, alpha, beta, gamma = params
        else:
            omega, alpha, beta = params
            gamma = 0.0

        # Parameter constraints
        if omega <= 1e-12 or alpha < 0 or beta < 0 or gamma < 0:
            return 1e10
        if alpha + beta + gamma / 2.0 >= 1.0:
            return 1e10

        sigma2 = np.empty(n)
        sigma2[0] = sample_var

        for t in range(1, n):
            leverage = gamma * (eps[t - 1] < 0)
            sigma2[t] = (
                omega
                + (alpha + leverage) * eps[t - 1] ** 2
                + beta * sigma2[t - 1]
            )
            # Floor to prevent log(0)
            if sigma2[t] < 1e-12:
                sigma2[t] = 1e-12

        # Gaussian log-likelihood
        ll = -0.5 * np.sum(np.log(sigma2) + eps**2 / sigma2)

        if not np.isfinite(ll):
            return 1e10

        return -ll

    # Nelder-Mead simplex optimization (pure numpy)
    result_params, converged = _nelder_mead(
        neg_log_likelihood, x0, max_iter=max_iter, tol=tol
    )

    # Extract fitted parameters
    if is_gjr:
        omega, alpha, beta, gamma = result_params
    else:
        omega, alpha, beta = result_params
        gamma = 0.0

    # Compute final conditional variance series
    sigma2 = np.empty(n)
    sigma2[0] = sample_var
    for t in range(1, n):
        leverage = gamma * (eps[t - 1] < 0)
        sigma2[t] = (
            omega + (alpha + leverage) * eps[t - 1] ** 2 + beta * sigma2[t - 1]
        )
        sigma2[t] = max(sigma2[t], 1e-12)

    final_ll = -neg_log_likelihood(result_params)

    result = GARCHResult(
        model_type=model,
        omega=float(omega),
        alpha=float(alpha),
        beta=float(beta),
        gamma=float(gamma),
        log_likelihood=float(final_ll),
        n_obs=n,
        converged=converged,
        conditional_variance=sigma2,
    )

    logger.info(
        "GARCH(%s) fit: ω=%.6f, α=%.4f, β=%.4f, γ=%.4f, "
        "persistence=%.4f, LL=%.2f, converged=%s",
        model,
        omega,
        alpha,
        beta,
        gamma,
        result.persistence,
        final_ll,
        converged,
    )

    return result


def forecast_variance(
    result: GARCHResult,
    returns: np.ndarray | pd.Series,
    horizon: int = 22,
) -> np.ndarray:
    """Forecast conditional variance h-steps ahead.

    Uses the recursive GARCH forecast formula:
        σ²_{t+h} = V_L + (α + β + γ/2)^{h-1} · (σ²_{t+1} - V_L)

    where V_L is the unconditional (long-run) variance.

    Args:
        result: Fitted GARCHResult.
        returns: Historical returns (for latest residual/variance).
        horizon: Number of days to forecast.

    Returns:
        Array of forecasted variance values (daily, not annualized).
    """
    if isinstance(returns, pd.Series):
        returns = returns.dropna().values

    returns = np.asarray(returns, dtype=np.float64)

    if len(result.conditional_variance) == 0 or len(returns) == 0:
        return np.full(horizon, np.var(returns))

    mu = np.mean(returns)
    eps_last = returns[-1] - mu
    sigma2_last = result.conditional_variance[-1]

    # One-step-ahead forecast
    leverage = result.gamma * (eps_last < 0)
    sigma2_1 = (
        result.omega
        + (result.alpha + leverage) * eps_last**2
        + result.beta * sigma2_last
    )

    V_L = result.unconditional_variance
    persistence = result.persistence

    forecasts = np.empty(horizon)
    forecasts[0] = sigma2_1

    for h in range(1, horizon):
        forecasts[h] = V_L + persistence**h * (sigma2_1 - V_L)

    return forecasts


def forecast_vol_annual(
    result: GARCHResult,
    returns: np.ndarray | pd.Series,
    horizon: int = 22,
) -> float:
    """Forecast annualized volatility over a horizon.

    Returns the square root of the average forecasted daily variance
    scaled to annual.

    Args:
        result: Fitted GARCHResult.
        returns: Historical returns.
        horizon: Forecast horizon in trading days.

    Returns:
        Annualized volatility forecast.
    """
    var_forecasts = forecast_variance(result, returns, horizon)
    avg_daily_var = np.mean(var_forecasts)
    return float(np.sqrt(avg_daily_var * TRADING_DAYS_YEAR))


# =====================================================================
# Nelder-Mead Simplex (pure numpy, no scipy)
# =====================================================================

def _nelder_mead(
    func: callable,
    x0: np.ndarray,
    max_iter: int = 500,
    tol: float = 1e-8,
    alpha: float = 1.0,
    gamma_nm: float = 2.0,
    rho: float = 0.5,
    sigma: float = 0.5,
) -> tuple[np.ndarray, bool]:
    """Nelder-Mead simplex optimizer.

    Args:
        func: Objective function to minimize.
        x0: Initial parameter vector.
        max_iter: Max iterations.
        tol: Convergence tolerance (simplex spread).
        alpha: Reflection coefficient.
        gamma_nm: Expansion coefficient.
        rho: Contraction coefficient.
        sigma: Shrink coefficient.

    Returns:
        Tuple of (best_params, converged).
    """
    n = len(x0)
    simplex = np.zeros((n + 1, n))
    simplex[0] = x0.copy()

    # Build initial simplex with perturbations
    for i in range(n):
        point = x0.copy()
        delta = max(abs(x0[i]) * 0.1, 1e-6)
        point[i] += delta
        simplex[i + 1] = point

    f_values = np.array([func(simplex[i]) for i in range(n + 1)])
    converged = False

    for iteration in range(max_iter):
        # Sort by function value
        order = np.argsort(f_values)
        simplex = simplex[order]
        f_values = f_values[order]

        # Check convergence
        spread = np.max(f_values) - np.min(f_values)
        if spread < tol:
            converged = True
            break

        # Centroid of all points except worst
        centroid = np.mean(simplex[:-1], axis=0)

        # Reflection
        x_r = centroid + alpha * (centroid - simplex[-1])
        f_r = func(x_r)

        if f_values[0] <= f_r < f_values[-2]:
            simplex[-1] = x_r
            f_values[-1] = f_r
            continue

        # Expansion
        if f_r < f_values[0]:
            x_e = centroid + gamma_nm * (x_r - centroid)
            f_e = func(x_e)
            if f_e < f_r:
                simplex[-1] = x_e
                f_values[-1] = f_e
            else:
                simplex[-1] = x_r
                f_values[-1] = f_r
            continue

        # Contraction
        x_c = centroid + rho * (simplex[-1] - centroid)
        f_c = func(x_c)
        if f_c < f_values[-1]:
            simplex[-1] = x_c
            f_values[-1] = f_c
            continue

        # Shrink
        for i in range(1, n + 1):
            simplex[i] = simplex[0] + sigma * (simplex[i] - simplex[0])
            f_values[i] = func(simplex[i])

    best_idx = np.argmin(f_values)
    return simplex[best_idx], converged
