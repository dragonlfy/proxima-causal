"""The identification planner (paper Section V, Algorithm 1).

A causal estimand typically admits several identification strategies, and the
assignment of modalities to negative-control roles multiplies the candidate
plans. Proxima treats this as a cost-based optimization over a structured plan
space, exactly as a relational optimizer treats join orders, except the "cost"
is statistical (asymptotic variance) as well as computational, and the space is
organized by a lattice of assumptions ordered by strength.

Backdoor sits at the bottom (assumes no unmeasured confounding); proximal sits
near the top (admits unmeasured ``U`` but needs valid proxies + completeness).
The planner enumerates admissible plans bottom-up, certifies each via the
contract, estimates ``(C, V)``, prunes dominated plans, and selects the plan
minimizing a scalarized cost/variance/assumption objective on the Pareto
frontier (Eq. 15).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from itertools import combinations
from typing import Dict, List, Optional, Tuple

import numpy as np

from .algebra import CausalSchema, Modality, Role, Refused
from .bridge import (
    fit_outcome_bridge,
    psi_outcome_bridge,
    completeness_sigma_min,
)
from .contract import ContractThresholds, certify, Certificate


# Strategy kinds S = {bd, fd, iv, px}; assumption strength in [0,1]
# (higher str = assumes less = more robust = higher in the lattice).
STRATEGY_STRENGTH = {"bd": 0.10, "fd": 0.45, "iv": 0.55, "px": 0.90}


@dataclass
class Plan:
    strategy: str                      # one of bd / fd / iv / px
    roles: Dict[str, Tuple[str, ...]]  # role -> assigned variable names
    cost: float = float("nan")         # normalized computational cost C
    variance: float = float("nan")     # normalized asymptotic variance V
    strength: float = float("nan")     # assumption strength str(p)
    cert: Optional[Certificate] = None
    score: float = float("inf")

    def label(self) -> str:
        roledesc = ", ".join(f"{r}={'/'.join(v)}" for r, v in self.roles.items())
        return f"{self.strategy}[{roledesc}]"


@dataclass
class PlannerWeights:
    """User weights for the scalarized objective (Eq. 15). The default
    prioritizes weakest-assumption plans among those within a variance
    tolerance."""

    alpha: float = 0.25   # computational cost weight
    beta: float = 0.35    # variance weight
    gamma: float = 0.40   # assumption-strength weight (reward robustness)


# --------------------------------------------------------------------------- #
# Cost / variance model (paper Section V-B)
# --------------------------------------------------------------------------- #
def _proximal_cost_variance(data, roles, screen_degree: int = 1) -> Tuple[float, float, float]:
    """Return (raw_cost, raw_variance, sigma_min) for a proximal plan.

    Variance inflates with ill-posedness as ``V ~ sigma_min^{-2}`` (Eq. 14);
    cost is dominated by the bridge solve ``Theta(n^2 d)``.
    """
    n = data.W.shape[0]
    sigma_min = completeness_sigma_min(data.Z, data.W, data.A, data.X, degree=screen_degree)
    bridge = fit_outcome_bridge(data, degree=1)
    resid_var = float(np.var(data.Y - np.where(
        data.A == 1, bridge.predict(data.W, 1.0, data.X),
        bridge.predict(data.W, 0.0, data.X)), ddof=1))
    variance = resid_var / max(sigma_min, 1e-3) ** 2   # Eq. 14 operative bound
    cost = (n ** 2) * 1e-6 + 1.0                        # bridge solve dominated
    return cost, variance, sigma_min


def _backdoor_cost_variance(data) -> Tuple[float, float]:
    """Backdoor plan: cheap O(nd), but biased under unmeasured confounding.
    Variance is small but it carries no proxy correction."""
    n = data.W.shape[0]
    # naive outcome regression variance on observed X only
    resid_var = float(np.var(data.Y, ddof=1))
    cost = n * 1e-6 + 0.2
    variance = resid_var / n
    return cost, variance


# --------------------------------------------------------------------------- #
# Role-assignment enumeration over modalities
# --------------------------------------------------------------------------- #
def enumerate_proximal_role_assignments(
    treatment_side: List[str], outcome_side: List[str]
) -> List[Dict[str, Tuple[str, ...]]]:
    """Disjoint assignments of treatment-side candidates to ``Z`` (NCE) and
    outcome-side candidates to ``W`` (NCO). Keeps it to single-modality roles
    for clarity; multi-modality groups are a straightforward extension."""
    out = []
    for z in treatment_side:
        for w in outcome_side:
            out.append({"Z": (z,), "W": (w,)})
    return out


# --------------------------------------------------------------------------- #
# Algorithm 1: identification planning over the lattice L
# --------------------------------------------------------------------------- #
@dataclass
class PlanResult:
    selected: Optional[Plan]
    admissible: List[Plan]
    refused: Optional[Refused]


def plan(
    data,
    *,
    treatment_side: List[str],
    outcome_side: List[str],
    weights: PlannerWeights = PlannerWeights(),
    thr: ContractThresholds = ContractThresholds(),
    allow_backdoor_fallback: bool = True,
) -> PlanResult:
    """Enumerate admissible plans bottom-up, certify, score, and select.

    Returns the selected plan (on the empirical Pareto frontier, minimizing
    Eq. 15) and the certified admissible set; if none certifies, returns a
    typed ``Refused`` carrying the worst plan's violated condition (Prop. 3).
    """
    candidates: List[Plan] = []

    # ---- proximal plans (top of lattice) ----------------------------------
    for roles in enumerate_proximal_role_assignments(treatment_side, outcome_side):
        cert = certify(data, fit_outcome_bridge(data, degree=1), thr)
        cost, var, _ = _proximal_cost_variance(data, roles)
        p = Plan("px", roles, cost=cost, variance=var,
                 strength=STRATEGY_STRENGTH["px"], cert=cert)
        candidates.append(p)

    certified = [p for p in candidates if p.cert and p.cert.ok]

    # ---- backdoor: last-resort fallback, NOT a peer competitor ------------
    # We are in a proximal setting precisely because unmeasured confounding is
    # suspected, so backdoor (no-unmeasured-confounding) is only admissible when
    # *nothing more defensible* certifies. Adding it to the competing pool would
    # let its low cost/variance score displace a certified proximal plan -- the
    # "modalities are features" mistake. So it enters only if `certified` is empty.
    if not certified and allow_backdoor_fallback:
        cost, var = _backdoor_cost_variance(data)
        bd_cert = Certificate(True, None,
                              detail="backdoor fallback (no-unmeasured-confounding assumed)")
        bd = Plan("bd", {"C": ("X",)}, cost=cost, variance=var,
                  strength=STRATEGY_STRENGTH["bd"], cert=bd_cert)
        candidates.append(bd)
        certified = [bd]

    if not certified:
        # worst violated condition across plans -> typed Refused
        worst = candidates[0].cert
        cond = worst.condition if worst is not None else "no-admissible-plan"
        return PlanResult(None, [], Refused(cond, "no admissible plan certified"))

    # ---- normalize (min-max) and score (Eq. 15) ---------------------------
    costs = np.array([p.cost for p in certified])
    varis = np.array([p.variance for p in certified])

    def _mm(x):
        rng = x.max() - x.min()
        return (x - x.min()) / rng if rng > 1e-12 else np.zeros_like(x)

    cn, vn = _mm(costs), _mm(varis)
    for i, p in enumerate(certified):
        p.score = (weights.alpha * cn[i] + weights.beta * vn[i]
                   + weights.gamma * (1.0 - p.strength))

    # Pareto-dominance pruning over (assumption-strength, cost, variance).
    # A candidate q prunes p only if q is at least as robust (lattice order,
    # Alg. 1 line 11) AND no worse on cost/variance, with at least one strict
    # improvement. A more fragile plan can never eliminate a more robust one,
    # so cheap-but-biased backdoor cannot knock out the proximal plan.
    def dominates(q, p):
        return (q.strength >= p.strength
                and q.cost <= p.cost and q.variance <= p.variance
                and (q.cost < p.cost or q.variance < p.variance
                     or q.strength > p.strength))

    pareto = [p for p in certified
              if not any(dominates(q, p) for q in certified if q is not p)]
    pool = pareto if pareto else certified
    selected = min(pool, key=lambda p: p.score)
    return PlanResult(selected, certified, None)
