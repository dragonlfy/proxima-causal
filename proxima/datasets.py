"""Synthetic oracle (paper Section VIII-F / Table VIII / Fig. 2).

A linear-Gaussian proximal structural causal model in which the latent state
``U`` and the true ATE ``tau`` are known by construction. Three knobs are
sweepable:

* ``lam``          controls proxy strength -> completeness ``sigma_min``;
* ``defect``       injects curvature the *linear* W-bridge sieve cannot
                   represent, i.e. a controllable completeness defect ``delta``;
* ``prop_slope``   controls overlap ``eta`` via the propensity slope.

Unlike the target-trial-emulation (TTE) anchors, ground truth here is exact,
so interval coverage and the breakdown defect can be checked directly. This is
the experiment the public code reproduces end to end. The MIMIC-IV / MIMIC-CXR
/ eICU benchmarks require PhysioNet-credentialed access and are *not* bundled.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np


@dataclass
class OracleData:
    """A draw from the proximal oracle. Arrays are shape ``(n,)`` unless noted."""

    A: np.ndarray            # binary treatment
    Y: np.ndarray            # outcome
    Z: np.ndarray            # negative-control exposure (treatment-side proxy)
    W: np.ndarray            # negative-control outcome (outcome-side proxy)
    X: np.ndarray            # observed baseline covariate, shape (n, 1)
    U: np.ndarray            # latent state (oracle-only; never given to estimators)
    tau: float               # true ATE, known by construction
    meta: dict


def make_proximal_oracle(
    n: int = 4000,
    tau: float = 0.50,
    lam: float = 1.0,
    defect: float = 0.0,
    prop_slope: float = 0.9,
    noise_z: float = 0.7,
    noise_w: float = 0.7,
    noise_y: float = 0.5,
    channel: str = "linear",
    heavy_tail: bool = False,
    rng: Optional[np.random.Generator] = None,
) -> OracleData:
    """Draw ``n`` i.i.d. tuples from the proximal SCM.

    Parameters
    ----------
    lam : proxy loading on ``U``; larger -> better-separated proxies -> larger
        ``sigma_min`` (completeness).
    defect : magnitude of the curvature mode injected into the outcome's
        ``U``-dependence that the *linear* bridge sieve cannot capture. This is
        the controllable completeness defect ``delta`` of Theorem 2; ``0`` means
        the linear bridge is exact (point identification).
    prop_slope : slope of the (nonlinear) propensity in ``U``; smaller -> worse
        overlap ``eta``.
    channel : ``"linear"`` or ``"nonlinear"`` proxy channel (Table X robustness).
    heavy_tail : if True, use t_3 outcome noise (Table X robustness).
    """
    rng = rng or np.random.default_rng(0)

    U = rng.standard_normal(n)
    X = rng.standard_normal((n, 1))

    # --- proxy channels: Z, W are noisy views of U (paper Eq. 1-2) ----------
    if channel == "nonlinear":
        gamma = 0.6
        Z = lam * U + gamma * (U**2 - 1.0) + noise_z * rng.standard_normal(n)
        W = lam * U + gamma * (U**2 - 1.0) + noise_w * rng.standard_normal(n)
    else:
        Z = lam * U + noise_z * rng.standard_normal(n)
        W = lam * U + noise_w * rng.standard_normal(n)

    # --- treatment depends nonlinearly on U; slope sets overlap -------------
    logit = prop_slope * U + 0.4 * X[:, 0]
    p = 1.0 / (1.0 + np.exp(-logit))
    A = (rng.random(n) < p).astype(float)

    # --- outcome: required U-adjustment carries curvature (the defect) ------
    # base linear term in U (representable) + curvature term (not representable
    # by a linear-W bridge -> completeness defect delta proportional to `defect`)
    g_lin = 0.9 * U
    g_curv = defect * (U**2 - 1.0)
    if heavy_tail:
        eps_y = noise_y * rng.standard_t(3, size=n)
    else:
        eps_y = noise_y * rng.standard_normal(n)
    Y = tau * A + g_lin + g_curv + 0.3 * X[:, 0] + eps_y

    meta = dict(
        n=n, lam=lam, defect=defect, prop_slope=prop_slope,
        channel=channel, heavy_tail=heavy_tail,
        noise_z=noise_z, noise_w=noise_w, noise_y=noise_y,
    )
    return OracleData(A=A, Y=Y, Z=Z, W=W, X=X, U=U, tau=tau, meta=meta)
