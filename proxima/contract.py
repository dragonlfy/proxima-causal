"""Fitness-for-causal-use contract (paper Section VI).

Before returning a number, Proxima certifies that the chosen plan is
well-posed. Completeness and overlap become *spectral / quantitative*
conditions on empirical operators, and the classical falsification tests are
exposed as first-class operators. Crucially:

* the completeness screen is a **necessary** condition, never a proof
  (Prop. 4 / Remark 1): passing returns "not refuted at resolution d", not
  "identified";
* where a plan survives screening but is not provably identified, the contract
  returns the **Theorem 2 partial-identification interval** plus a breakdown
  defect ``delta_star`` -- not a bare point estimate;
* the certificate returns ``True`` or the first violated condition, which the
  engine turns into a typed :class:`~proxima.algebra.Refused`.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from .algebra import Refused
from .bridge import (
    OutcomeBridge,
    fit_outcome_bridge,
    psi_outcome_bridge,
    proximal_overlap,
    measure_defect,
)


@dataclass
class ContractThresholds:
    tau_comp: float = 0.18        # completeness screen floor on sigma_min
    tau_ovl: float = 0.06         # overlap floor on eta
    tau_placebo: float = 0.05     # max admissible placebo effect
    overid_alpha: float = 0.05    # over-identification test level
    delta_star_floor: float = 0.05  # refuse if breakdown defect below this


@dataclass
class Certificate:
    ok: bool
    condition: Optional[str] = None   # first violated condition if not ok
    sigma_min: float = float("nan")
    eta: float = float("nan")
    placebo: float = float("nan")
    overid_p: float = float("nan")
    detail: str = ""

    def __bool__(self) -> bool:
        return bool(self.ok)


# --------------------------------------------------------------------------- #
# Refutation operators (paper Section VI-D)
# --------------------------------------------------------------------------- #
def placebo_test(data, nco_is_pretreatment: bool = True, degree: int = 1) -> float:
    """Negative-control *leakage* test for a **post-treatment** proxy.

    A genuine pre-treatment NCO ``W`` is correlated with ``A`` only through the
    shared latent ``U`` (a back-door path), so a marginal regression of ``W`` on
    ``A`` is *confounded by U* and is **not** a valid exclusion test -- it will
    flag a perfectly valid NCO. We therefore use this statistic only as a
    defence-in-depth detector for a *post-treatment* / leaked proxy that slipped
    past the static rule T-LEAK: there a real directed path ``A -> W`` dominates
    the back-door term and inflates the coefficient.

    Returns ``|coef_A|`` from ``W ~ 1 + A + X``. Sound to gate on only when
    ``nco_is_pretreatment`` is False; the certifier honours that.
    """
    A, X, W = data.A, data.X, data.W
    n = W.shape[0]
    D = np.column_stack([np.ones(n), A.reshape(n, 1), X.reshape(n, -1)])
    coef, *_ = np.linalg.lstsq(D, W, rcond=None)
    return float(abs(coef[1]))


def overid_test(data, degree_a: int = 1, degree_b: int = 2) -> float:
    """Over-identification test (paper Eq. 22): two bridge sieves that both
    certify should agree. We estimate ``psi(1)`` with two different bridge
    resolutions and return an asymptotic p-value for their difference; a small
    p-value signals a violated exclusion / completeness assumption.
    """
    ba = fit_outcome_bridge(data, degree=degree_a)
    bb = fit_outcome_bridge(data, degree=degree_b)
    pa = psi_outcome_bridge(ba, data, 1.0)
    pb = psi_outcome_bridge(bb, data, 1.0)
    # crude variance estimate via the spread of per-unit bridge predictions
    va = np.var(ba.predict(data.W, 1.0, data.X), ddof=1) / data.W.shape[0]
    vb = np.var(bb.predict(data.W, 1.0, data.X), ddof=1) / data.W.shape[0]
    se = np.sqrt(va + vb) + 1e-9
    z = abs(pa - pb) / se
    # two-sided normal p-value
    from math import erfc, sqrt
    p = erfc(z / sqrt(2.0))
    return float(p)


# --------------------------------------------------------------------------- #
# Certification predicate (paper Eq. 21)
# --------------------------------------------------------------------------- #
def certify(
    data,
    bridge: OutcomeBridge,
    thr: ContractThresholds = ContractThresholds(),
    screen_degree: int = 1,
    nco_is_pretreatment: bool = True,
) -> Certificate:
    """cert(p) = (sigma_min >= tau_comp) AND (eta >= tau_ovl) AND OverID(p),
    plus a Placebo(p) leak gate that is sound **only** for a post-treatment
    proxy (see :func:`placebo_test`). Returns the first violated conjunct.
    """
    from .bridge import completeness_sigma_min

    sigma_min = completeness_sigma_min(data.Z, data.W, data.A, data.X, degree=screen_degree)
    eta = proximal_overlap(data)
    placebo = placebo_test(data, nco_is_pretreatment=nco_is_pretreatment)
    overid_p = overid_test(data)

    if sigma_min < thr.tau_comp:
        return Certificate(False, "W-complete", sigma_min, eta, placebo, overid_p,
                           "proxy-completeness screen failed")
    if eta < thr.tau_ovl:
        return Certificate(False, "overlap", sigma_min, eta, placebo, overid_p,
                           "proximal overlap below floor")
    # Marginal placebo is confounded by U for a pre-treatment NCO, so we only
    # gate on it to catch a leaked / post-treatment proxy (defence in depth).
    if (not nco_is_pretreatment) and placebo > thr.tau_placebo:
        return Certificate(False, "post-treatment", sigma_min, eta, placebo, overid_p,
                           "placebo / negative-control test rejected (leaked proxy)")
    if overid_p < thr.overid_alpha:
        return Certificate(False, "exclusion", sigma_min, eta, placebo, overid_p,
                           "over-identification test rejected (bridges disagree)")
    return Certificate(True, None, sigma_min, eta, placebo, overid_p, "not refuted at screen")


# --------------------------------------------------------------------------- #
# Theorem 2: completeness-violation partial-identification interval
# --------------------------------------------------------------------------- #
@dataclass
class PartialID:
    psi_hat: float
    lower: float
    upper: float
    delta: float          # measured completeness defect ||b_perp||
    sigma_min: float
    C1: float             # pilot-calibrated scaling constant
    se: float
    delta_star: float     # breakdown defect: smallest delta crossing the threshold
    threshold: float

    @property
    def half_width(self) -> float:
        return 0.5 * (self.upper - self.lower)


def partial_identification_interval(
    psi_hat: float,
    delta: float,
    sigma_min: float,
    se: float,
    C1: float,
    *,
    alpha: float = 0.05,
    threshold: float = 0.0,
) -> PartialID:
    """Theorem 2 interval ``[psi_hat +/- C1 * delta / sigma_min] +/- z * se``.

    The identification gap ``C1 * delta / sigma_min`` is monotone in both the
    defect ``delta`` and the ill-posedness ``sigma_min^{-1}`` and recovers the
    point identity at ``delta = 0``. ``C1`` must be *pilot-calibrated*
    (Table X): it is DGP-dependent and not universal.
    """
    from math import sqrt
    # z_{1-alpha/2} for the few common alphas (avoid scipy dependency here)
    z = {0.10: 1.6449, 0.05: 1.9600, 0.01: 2.5758}.get(round(alpha, 2), 1.9600)
    gap = C1 * delta / max(sigma_min, 1e-6)
    half = gap + z * se
    lower, upper = psi_hat - half, psi_hat + half
    # breakdown defect: smallest delta whose gap moves the point across threshold
    dist = abs(psi_hat - threshold)
    delta_star = dist * max(sigma_min, 1e-6) / max(C1, 1e-6)
    return PartialID(psi_hat, lower, upper, delta, sigma_min, C1, se, delta_star, threshold)


def calibrate_C1(pilot_pairs) -> float:
    """Least-squares calibration of ``C1`` from pilot ``(bias, delta/sigma_min)``
    pairs, where ``bias = |psi_hat - psi|`` is known (synthetic oracle) or
    benchmarked. ``C1 = sum(bias * x) / sum(x^2)`` with ``x = delta/sigma_min``.
    """
    bias = np.array([abs(b) for b, _ in pilot_pairs], dtype=float)
    x = np.array([v for _, v in pilot_pairs], dtype=float)
    denom = float(np.sum(x * x))
    if denom <= 0:
        return 0.0
    return float(np.sum(bias * x) / denom)
