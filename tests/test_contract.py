"""Tests for the fitness-for-causal-use contract and Theorem-2 interval."""
import numpy as np

from proxima.datasets import make_proximal_oracle
from proxima.bridge import fit_outcome_bridge
from proxima.contract import (
    partial_identification_interval, calibrate_C1, certify, ContractThresholds,
    Certificate,
)


def test_interval_collapses_to_point_at_zero_defect():
    pid = partial_identification_interval(
        psi_hat=0.5, delta=0.0, sigma_min=0.6, se=0.0, C1=0.5)
    assert abs(pid.lower - 0.5) < 1e-9
    assert abs(pid.upper - 0.5) < 1e-9


def test_interval_widens_with_defect_and_illposedness():
    base = partial_identification_interval(0.5, 0.1, 0.6, 0.0, C1=0.5).half_width
    more_defect = partial_identification_interval(0.5, 0.3, 0.6, 0.0, C1=0.5).half_width
    more_illposed = partial_identification_interval(0.5, 0.1, 0.2, 0.0, C1=0.5).half_width
    assert more_defect > base
    assert more_illposed > base


def test_breakdown_defect_nonnegative_and_scales():
    near = partial_identification_interval(0.05, 0.1, 0.6, 0.0, C1=0.5, threshold=0.0)
    far = partial_identification_interval(0.80, 0.1, 0.6, 0.0, C1=0.5, threshold=0.0)
    assert near.delta_star >= 0.0
    assert far.delta_star > near.delta_star  # farther from threshold -> harder to flip


def test_calibrate_c1_recovers_slope():
    rng = np.random.default_rng(0)
    true_c1 = 0.7
    xs = rng.uniform(0.1, 1.0, size=200)
    ys = true_c1 * xs + rng.normal(0, 1e-3, size=200)
    c1 = calibrate_C1(list(zip(ys, xs)))
    assert abs(c1 - true_c1) < 0.05


def test_certify_passes_on_strong_proxies():
    rng = np.random.default_rng(1)
    d = make_proximal_oracle(n=5000, lam=1.0, defect=0.1, tau=0.5, rng=rng)
    cert = certify(d, fit_outcome_bridge(d, degree=1), ContractThresholds())
    assert cert.ok
    assert cert.condition is None


def test_certify_refuses_weak_proxies_on_completeness():
    rng = np.random.default_rng(2)
    d = make_proximal_oracle(n=5000, lam=0.1, defect=0.1, tau=0.5, rng=rng)
    cert = certify(d, fit_outcome_bridge(d, degree=1), ContractThresholds())
    assert not cert.ok
    assert cert.condition == "W-complete"


def test_certify_refuses_gross_defect():
    rng = np.random.default_rng(3)
    d = make_proximal_oracle(n=5000, lam=1.0, defect=0.8, tau=0.5, rng=rng)
    cert = certify(d, fit_outcome_bridge(d, degree=1), ContractThresholds())
    assert not cert.ok
    assert cert.condition in ("exclusion", "W-complete", "overlap")


def test_certificate_is_truthy_only_when_ok():
    assert bool(Certificate(True, None))
    assert not bool(Certificate(False, "overlap"))
