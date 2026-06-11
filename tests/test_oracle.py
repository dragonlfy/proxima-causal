"""End-to-end tests for the engine on the synthetic oracle."""
import numpy as np

from proxima.datasets import make_proximal_oracle
from proxima.algebra import CausalSchema, TypedVar, Role, Modality, Stratum, Refused
from proxima.engine import Proxima, Answer
from proxima.contract import ContractThresholds
from proxima.planner import PlannerWeights


def oracle_schema():
    variables = {
        "A": TypedVar("A", Role.TREATMENT, Modality.EHR, Stratum.AT),
        "Y": TypedVar("Y", Role.OUTCOME, Modality.EHR, Stratum.POST),
        "Z": TypedVar("Z", Role.NCE, Modality.EHR, Stratum.PRE),
        "W": TypedVar("W", Role.NCO, Modality.IMG, Stratum.PRE),
        "X": TypedVar("X", Role.CONFOUNDER, Modality.EHR, Stratum.PRE),
        "U": TypedVar("U", Role.LATENT, Modality.NONE, Stratum.PRE),
    }
    edges = [("U", "A"), ("U", "Y"), ("U", "Z"), ("U", "W"),
             ("X", "A"), ("X", "Y"), ("A", "Y")]
    return CausalSchema(variables, edges)


def engine():
    return Proxima(oracle_schema(), thr=ContractThresholds(),
                   weights=PlannerWeights(), C1=0.55)


def test_strong_proxies_return_answer_covering_truth():
    rng = np.random.default_rng(0)
    eng = engine()
    covered = 0
    for _ in range(10):
        d = make_proximal_oracle(n=4000, lam=1.0, defect=0.10, tau=0.5, rng=rng)
        res = eng.query_ate(d, treatment_side=["Z"], outcome_side=["W"],
                            allow_backdoor_fallback=False)
        assert isinstance(res, Answer)
        assert res.plan.strategy == "px"
        p = res.partial_id
        if p.lower <= 0.5 <= p.upper:
            covered += 1
    assert covered >= 8  # honest interval covers truth most of the time


def test_weak_proxies_refuse():
    rng = np.random.default_rng(1)
    eng = engine()
    d = make_proximal_oracle(n=4000, lam=0.1, defect=0.15, tau=0.5, rng=rng)
    res = eng.query_ate(d, treatment_side=["Z"], outcome_side=["W"],
                        allow_backdoor_fallback=False)
    assert isinstance(res, Refused)
    assert res.condition == "W-complete"


def test_gross_defect_refuses():
    rng = np.random.default_rng(2)
    eng = engine()
    d = make_proximal_oracle(n=4000, lam=1.0, defect=0.7, tau=0.5, rng=rng)
    res = eng.query_ate(d, treatment_side=["Z"], outcome_side=["W"],
                        allow_backdoor_fallback=False)
    assert isinstance(res, Refused)


def test_view_reuse_is_answer_preserving():
    rng = np.random.default_rng(3)
    eng = engine()
    d = make_proximal_oracle(n=4000, lam=1.0, defect=0.1, tau=0.5, rng=rng)
    r1 = eng.query_ate(d, treatment_side=["Z"], outcome_side=["W"],
                       allow_backdoor_fallback=False)
    r2 = eng.query_ate(d, treatment_side=["Z"], outcome_side=["W"],
                       allow_backdoor_fallback=False)
    assert isinstance(r1, Answer) and isinstance(r2, Answer)
    assert r2.cache_hit  # second identical query hits the materialized view
    assert abs(r1.partial_id.psi_hat - r2.partial_id.psi_hat) < 1e-12
