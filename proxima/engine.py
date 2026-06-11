"""The Proxima engine: one representation, planned, certified, amortized.

This module ties together the four contributions:

1. the **typed causal-role algebra** (:mod:`proxima.algebra`) -- compile-time
   rejection of non-identifiable compositions;
2. the **identification planner** (:mod:`proxima.planner`) -- cost/variance/
   assumption optimization over the identification lattice;
3. the **fitness-for-causal-use contract** (:mod:`proxima.contract`) -- screen,
   refute, bound, or refuse;
4. the **materialized bridge-function views** (:mod:`proxima.views`) -- an
   efficiency-only reuse layer.

A query (an estimand) returns either a sensitivity-aware
:class:`~proxima.contract.PartialID` answer or a typed
:class:`~proxima.algebra.Refused` carrying the violated condition.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple, Union

import numpy as np

from .algebra import (
    CausalSchema, Modality, Refused, Role, Stratum, TypedVar,
    check_T_ADJ, check_T_POST, check_T_LEAK, TypeError_,
)
from .bridge import (
    OutcomeBridge, psi_outcome_bridge, measure_defect, bootstrap_se,
)
from .contract import (
    ContractThresholds, certify, partial_identification_interval, PartialID,
    calibrate_C1,
)
from .planner import plan, PlannerWeights, PlanResult, Plan
from .views import ViewStore


@dataclass
class Answer:
    """A non-refused answer: the selected plan + the sensitivity-aware interval."""

    plan: Plan
    partial_id: PartialID
    cache_hit: bool = False

    def __str__(self) -> str:  # pragma: no cover - cosmetic
        pid = self.partial_id
        return (f"psi_hat={pid.psi_hat:+.4f}  interval=[{pid.lower:+.4f}, {pid.upper:+.4f}]"
                f"  delta={pid.delta:.3f} sigma_min={pid.sigma_min:.3f}"
                f"  delta*={pid.delta_star:.3f}  via {self.plan.label()}")


Result = Union[Answer, Refused]


@dataclass
class Proxima:
    """An identification-aware causal query engine over a fixed cohort."""

    schema: CausalSchema
    thr: ContractThresholds = field(default_factory=ContractThresholds)
    weights: PlannerWeights = field(default_factory=PlannerWeights)
    C1: float = 0.55                          # pilot-calibrated; see calibrate()
    views: ViewStore = field(default_factory=ViewStore)

    # ---------------------------------------------------------------- typing
    def typecheck(
        self,
        adjust_on: List[str],
        nce_vars: List[str],
        nco_vars: List[str],
        outcome_model_vars: List[str],
        cast_to_confounder: Optional[List[str]] = None,
    ) -> Optional[Refused]:
        """Run the static typing rules T-ADJ / T-POST / T-LEAK. Returns a typed
        ``Refused`` (with the violated rule's condition) on failure, else None.
        """
        try:
            check_T_ADJ(self.schema, adjust_on)
            check_T_POST(self.schema, cast_to_confounder or [])
            check_T_LEAK(self.schema, nce_vars, nco_vars, outcome_model_vars)
        except TypeError_ as e:
            cond = {"T-ADJ": "collider", "T-POST": "post-treatment",
                    "T-LEAK": "exclusion"}.get(e.rule, "exclusion")
            return Refused(cond, str(e))
        return None

    # ----------------------------------------------------------- calibration
    def calibrate(self, pilot_pairs) -> float:
        """Calibrate ``C1`` from pilot ``(bias, delta/sigma_min)`` pairs and
        store it (Table X: C1 is DGP-dependent and must be calibrated)."""
        self.C1 = calibrate_C1(pilot_pairs)
        return self.C1

    # ---------------------------------------------------------------- query
    def query_ate(
        self,
        data,
        *,
        treatment_side: List[str],
        outcome_side: List[str],
        threshold: float = 0.0,
        se_bootstrap: int = 0,
        provenance: Optional[List[str]] = None,
        degree: int = 1,
        allow_backdoor_fallback: bool = True,
    ) -> Result:
        """Answer an ATE-style estimand. Plans over the lattice, certifies via
        the contract, and returns a :class:`Answer` (with a Theorem-2 interval
        and breakdown defect) or a typed :class:`Refused`.

        ``se_bootstrap`` > 0 uses that many bootstrap resamples for the standard
        error; otherwise a fast plug-in se is used.
        """
        res: PlanResult = plan(
            data, treatment_side=treatment_side, outcome_side=outcome_side,
            weights=self.weights, thr=self.thr,
            allow_backdoor_fallback=allow_backdoor_fallback,
        )
        if res.selected is None:
            return res.refused  # typed Refused with the violated condition

        sel = res.selected
        prov = provenance or list({self.schema.variables[v].modality.value
                                   for grp in sel.roles.values() for v in grp
                                   if v in self.schema.variables})

        # fit (or reuse) the bridge views; efficiency-only, never changes answer
        bridge, hit = self.views.get_or_fit(
            data, sel.strategy, sel.roles, prov, degree=degree)

        psi1 = psi_outcome_bridge(bridge, data, 1.0)
        psi0 = psi_outcome_bridge(bridge, data, 0.0)
        ate = psi1 - psi0

        delta = measure_defect(bridge, data)
        sigma_min = sel.cert.sigma_min if sel.cert is not None else bridge.sigma_min

        if se_bootstrap > 0:
            se1 = bootstrap_se(data, 1.0, degree=degree, B=se_bootstrap)
            se0 = bootstrap_se(data, 0.0, degree=degree, B=se_bootstrap)
            se = float(np.hypot(se1, se0))
        else:
            n = data.Y.shape[0]
            se = float(np.hypot(
                np.std(bridge.predict(data.W, 1.0, data.X), ddof=1),
                np.std(bridge.predict(data.W, 0.0, data.X), ddof=1)) / np.sqrt(n))

        pid = partial_identification_interval(
            ate, delta, sigma_min, se, self.C1, threshold=threshold)

        # refuse if the breakdown defect is implausibly small (Section VI-E)
        if pid.delta_star < self.thr.delta_star_floor:
            return Refused("W-complete",
                           f"breakdown defect delta*={pid.delta_star:.3f} below floor "
                           f"{self.thr.delta_star_floor}: an untestable violation could "
                           "flip the conclusion")
        return Answer(sel, pid, cache_hit=hit)
