"""Proximal bridge estimation (paper Section VI-B and Eq. 6-8).

We estimate the *outcome confounding bridge* ``h0`` solving the Fredholm
equation of the first kind

    E[ Y | Z, A, X ] = E[ h0(W, A, X) | Z, A, X ]                       (Eq. 6)

with a finite-dimensional sieve (feature map) and a closed-form two-stage /
projected-ridge solution that mirrors Eq. 18-19. A linear sieve over ``W`` is
used by default, which is exactly the setting in which an injected curvature in
the outcome's U-dependence becomes an *unrepresentable* completeness defect
(see :mod:`proxima.datasets`).

The completeness condition (Assumption 1) is screened, never certified, via the
smallest singular value of the empirical cross-covariance operator
``T_{w|z}`` (Prop. 4: a *necessary* condition, asymmetric in logical status).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional

import numpy as np


# --------------------------------------------------------------------------- #
# Feature maps (sieves)
# --------------------------------------------------------------------------- #
def poly_features(v: np.ndarray, degree: int) -> np.ndarray:
    """Polynomial sieve [v, v^2, ..., v^degree] for a scalar proxy ``v``."""
    v = np.asarray(v, dtype=float).reshape(-1)
    return np.column_stack([v**k for k in range(1, degree + 1)])


def _design(proxy: np.ndarray, A: np.ndarray, X: np.ndarray, degree: int) -> np.ndarray:
    """Design matrix [1, sieve(proxy), X, A, A*sieve(proxy), A*X]."""
    n = proxy.shape[0]
    P = poly_features(proxy, degree)
    X = X.reshape(n, -1)
    A = A.reshape(n, 1)
    return np.column_stack([
        np.ones(n), P, X, A, A * P, A * X,
    ])


# --------------------------------------------------------------------------- #
# Completeness screen (Prop. 4)
# --------------------------------------------------------------------------- #
def _residualize(v: np.ndarray, exog: np.ndarray) -> np.ndarray:
    """Linear residual of ``v`` on ``exog`` columns (with intercept)."""
    n = v.shape[0]
    E = np.column_stack([np.ones(n), exog.reshape(n, -1)])
    beta, *_ = np.linalg.lstsq(E, v, rcond=None)
    return v - E @ beta


def completeness_sigma_min(
    Z: np.ndarray, W: np.ndarray, A: np.ndarray, X: np.ndarray, degree: int = 1
) -> float:
    """Smallest singular value of the empirical cross-covariance operator
    ``T_{w|z}`` on a degree-``degree`` sieve, residualized on (A, X).

    For ``degree=1`` this reduces to the magnitude of the partial correlation
    of ``Z`` and ``W`` given (A, X). It increases with proxy strength and
    decreases toward 0 as the proxies become uninformative about U.
    """
    exog = np.column_stack([A.reshape(-1, 1), X.reshape(W.shape[0], -1)])
    Zf = poly_features(Z, degree)
    Wf = poly_features(W, degree)
    Zr = np.column_stack([_residualize(Zf[:, j], exog) for j in range(Zf.shape[1])])
    Wr = np.column_stack([_residualize(Wf[:, j], exog) for j in range(Wf.shape[1])])
    # standardize columns
    Zr = Zr / (Zr.std(axis=0, ddof=1) + 1e-12)
    Wr = Wr / (Wr.std(axis=0, ddof=1) + 1e-12)
    n = Zr.shape[0]
    C = (Zr.T @ Wr) / n            # empirical cross-covariance (correlation) matrix
    s = np.linalg.svd(C, compute_uv=False)
    return float(s.min())


def completeness_profile(
    Z: np.ndarray, W: np.ndarray, A: np.ndarray, X: np.ndarray, max_degree: int = 4
) -> List[float]:
    """Sieve-resolved ill-posedness profile d -> sigma_min(T^(d)) (Remark 1)."""
    return [completeness_sigma_min(Z, W, A, X, degree=d) for d in range(1, max_degree + 1)]


# --------------------------------------------------------------------------- #
# Outcome bridge (closed-form two-stage ridge, Eq. 18-19)
# --------------------------------------------------------------------------- #
@dataclass
class OutcomeBridge:
    theta: np.ndarray
    degree: int
    sigma_min: float

    def predict(self, W: np.ndarray, a: float, X: np.ndarray) -> np.ndarray:
        n = np.asarray(W).reshape(-1).shape[0]
        A = np.full(n, float(a))
        D = _design(np.asarray(W).reshape(-1), A, np.asarray(X).reshape(n, -1), self.degree)
        return D @ self.theta


def fit_outcome_bridge(
    data, *, degree: int = 1, ridge: float = 1e-3, proj_ridge: float = 1e-3
) -> OutcomeBridge:
    """Closed-form sieve proximal outcome-bridge estimator.

    Solves ``theta = (D' P D + n*ridge*I)^{-1} D' P Y`` with the instrument
    projection ``P = INST (INST'INST + n*proj_ridge*I)^{-1} INST'`` (Eq. 19).
    ``D`` uses sieve features of ``W`` (endogenous), ``INST`` uses sieve
    features of ``Z`` (the negative-control exposure / instrument).
    """
    Z, W, A, X, Y = data.Z, data.W, data.A, data.X, data.Y
    n = Y.shape[0]
    D = _design(W, A, X, degree)
    INST = _design(Z, A, X, degree)

    G = INST.T @ INST + n * proj_ridge * np.eye(INST.shape[1])
    # P D and P Y via solving, never forming the n x n projection explicitly
    PD = INST @ np.linalg.solve(G, INST.T @ D)
    PY = INST @ np.linalg.solve(G, INST.T @ Y)

    lhs = D.T @ PD + n * ridge * np.eye(D.shape[1])
    rhs = D.T @ PY
    theta = np.linalg.solve(lhs, rhs)

    s_min = completeness_sigma_min(Z, W, A, X, degree=degree)
    return OutcomeBridge(theta=theta, degree=degree, sigma_min=s_min)


# --------------------------------------------------------------------------- #
# Potential-outcome mean and overlap
# --------------------------------------------------------------------------- #
def psi_outcome_bridge(bridge: OutcomeBridge, data, a: float) -> float:
    """``psi(a) = E[h0(W, a, X)]`` (outcome-bridge plug-in, paper Eq. 8)."""
    return float(np.mean(bridge.predict(data.W, a, data.X)))


def proximal_overlap(data, trim: float = 0.0) -> float:
    """Empirical proximal overlap ``eta = min_i f(A_i | W_i, X_i)``
    (Assumption 2). We fit a logistic ``f(A=1 | W, X)`` with a few Newton
    steps and report the trimmed minimum of the realized-arm probability.
    """
    W, X, A = data.W, data.X, data.A
    n = W.shape[0]
    F = np.column_stack([np.ones(n), W.reshape(n, 1), X.reshape(n, -1)])
    beta = np.zeros(F.shape[1])
    for _ in range(50):
        p = 1.0 / (1.0 + np.exp(-(F @ beta)))
        Wt = p * (1 - p) + 1e-6
        grad = F.T @ (A - p)
        H = F.T @ (F * Wt[:, None]) + 1e-6 * np.eye(F.shape[1])
        step = np.linalg.solve(H, grad)
        beta = beta + step
        if np.max(np.abs(step)) < 1e-8:
            break
    p1 = 1.0 / (1.0 + np.exp(-(F @ beta)))
    pa = np.where(A == 1, p1, 1.0 - p1)
    if trim > 0:
        lo = np.quantile(pa, trim)
        pa = pa[pa >= lo]
    return float(pa.min())


# --------------------------------------------------------------------------- #
# Empirical completeness defect (data-driven ||b_perp||, paper Eq. 23)
# --------------------------------------------------------------------------- #
def measure_defect(bridge: OutcomeBridge, data, instrument_degree: int = 3) -> float:
    """Estimate ``delta = ||b_perp||``, the part of ``r = E[Y|Z,A,X]`` that the
    fitted bridge cannot represent, by projecting the bridge residual onto a
    *richer* instrument sieve (degree ``instrument_degree`` > the bridge sieve).

    A degree-1 bridge cannot capture curvature in the required adjustment; the
    component of ``Y - hhat`` that a richer ``Z`` sieve can still explain is the
    empirical out-of-range mass. This is the data-driven defect Theorem 2 needs.
    """
    Z, W, A, X, Y = data.Z, data.W, data.A, data.X, data.Y
    h_real = np.where(
        A == 1, bridge.predict(W, 1.0, X), bridge.predict(W, 0.0, X)
    )
    resid = Y - h_real
    INST = _design(Z, A, X, instrument_degree)
    coef, *_ = np.linalg.lstsq(INST, resid, rcond=None)
    explained = INST @ coef
    return float(np.sqrt(np.mean(explained**2)))


def bootstrap_se(data, a: float, *, degree: int = 1, B: int = 100,
                 rng: Optional[np.random.Generator] = None) -> float:
    """Nonparametric-bootstrap standard error of ``psi_hat(a)``."""
    rng = rng or np.random.default_rng(0)
    from .datasets import OracleData  # local import to avoid a cycle at module load
    n = data.Y.shape[0]
    est = np.empty(B)
    for b in range(B):
        idx = rng.integers(0, n, n)
        boot = OracleData(
            A=data.A[idx], Y=data.Y[idx], Z=data.Z[idx], W=data.W[idx],
            X=data.X[idx], U=data.U[idx], tau=data.tau, meta=data.meta,
        )
        br = fit_outcome_bridge(boot, degree=degree)
        est[b] = psi_outcome_bridge(br, boot, a)
    return float(est.std(ddof=1))


__all__ = [
    "poly_features",
    "completeness_sigma_min",
    "completeness_profile",
    "OutcomeBridge",
    "fit_outcome_bridge",
    "psi_outcome_bridge",
    "proximal_overlap",
    "measure_defect",
    "bootstrap_se",
]
