"""Tests for the proximal bridge: unbiasedness at zero defect, completeness
monotone in proxy strength, and defect measurement increasing with curvature."""
import numpy as np

from proxima.datasets import make_proximal_oracle
from proxima.bridge import (
    fit_outcome_bridge, psi_outcome_bridge, completeness_sigma_min,
    measure_defect, proximal_overlap,
)


def test_bridge_unbiased_at_zero_defect():
    rng = np.random.default_rng(0)
    errs = []
    for _ in range(8):
        d = make_proximal_oracle(n=8000, lam=1.0, defect=0.0, tau=0.5, rng=rng)
        b = fit_outcome_bridge(d, degree=1)
        ate = psi_outcome_bridge(b, d, 1.0) - psi_outcome_bridge(b, d, 0.0)
        errs.append(abs(ate - 0.5))
    assert np.mean(errs) < 0.05


def test_completeness_increases_with_proxy_strength():
    rng = np.random.default_rng(1)
    sm_weak = completeness_sigma_min(
        *(lambda d: (d.Z, d.W, d.A, d.X))(
            make_proximal_oracle(n=8000, lam=0.2, tau=0.5, rng=rng)), degree=1)
    sm_strong = completeness_sigma_min(
        *(lambda d: (d.Z, d.W, d.A, d.X))(
            make_proximal_oracle(n=8000, lam=1.2, tau=0.5, rng=rng)), degree=1)
    assert sm_strong > sm_weak
    assert sm_strong > 0.0


def test_measured_defect_increases_with_curvature():
    rng = np.random.default_rng(2)
    d_lo = make_proximal_oracle(n=8000, lam=1.0, defect=0.0, tau=0.5, rng=rng)
    d_hi = make_proximal_oracle(n=8000, lam=1.0, defect=0.5, tau=0.5, rng=rng)
    b_lo = fit_outcome_bridge(d_lo, degree=1)
    b_hi = fit_outcome_bridge(d_hi, degree=1)
    assert measure_defect(b_hi, d_hi) > measure_defect(b_lo, d_lo)


def test_overlap_in_unit_interval():
    rng = np.random.default_rng(3)
    d = make_proximal_oracle(n=6000, lam=1.0, tau=0.5, rng=rng)
    eta = proximal_overlap(d)
    assert 0.0 <= eta <= 1.0


def test_per_arm_bias_grows_with_defect():
    """The completeness defect biases the per-arm mean psi(a) (Fig. 2b),
    even though it largely cancels in the symmetric ATE difference."""
    rng = np.random.default_rng(4)
    bias_lo, bias_hi = [], []
    for _ in range(6):
        d0 = make_proximal_oracle(n=8000, lam=1.0, defect=0.0, tau=0.5, rng=rng)
        d1 = make_proximal_oracle(n=8000, lam=1.0, defect=0.4, tau=0.5, rng=rng)
        bias_lo.append(abs(psi_outcome_bridge(fit_outcome_bridge(d0, degree=1), d0, 1.0) - 0.5))
        bias_hi.append(abs(psi_outcome_bridge(fit_outcome_bridge(d1, degree=1), d1, 1.0) - 0.5))
    assert np.mean(bias_hi) > np.mean(bias_lo)
