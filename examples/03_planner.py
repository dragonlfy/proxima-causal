"""The identification planner chooses *which* identification strategy to run
(paper Section V, Algorithm 1).

Strategies live in a lattice ordered by assumption strength:

    backdoor (bd) < front-door (fd) < IV (iv) < proximal (px)

A weaker strategy is cheaper and lower-variance but rests on stronger,
less-defensible assumptions. The planner enumerates admissible plans, asks the
fitness contract to certify each, and selects the one minimizing a scalarized
objective over the Pareto frontier (Eq. 15). Crucially, a *more fragile* plan
can never prune a *more robust* one, so a cheap-but-biased backdoor cannot
silently displace a certified proximal plan.

We show two regimes:

* strong proxies  -> the proximal plan certifies and is selected;
* weak proxies    -> proximal fails the completeness screen; with the backdoor
  fallback *disabled* the engine returns a typed ``Refused`` rather than a
  confidently-wrong answer (this is the paper's "refuse on the beta-blocker /
  MI cohort" behaviour).

Run:  python examples/03_planner.py
"""
from __future__ import annotations

import numpy as np

from proxima.datasets import make_proximal_oracle
from proxima.planner import plan, PlannerWeights, STRATEGY_STRENGTH
from proxima.contract import ContractThresholds
from proxima.algebra import Refused


def report(title, res):
    print(f"\n{title}")
    if res.selected is None:
        print(f"  -> Refused[{res.refused.condition}]: {res.refused.detail}")
        return
    print(f"  selected strategy : {res.selected.strategy}  "
          f"(assumption strength {res.selected.strength:.2f})")
    print(f"  cost / variance   : {res.selected.cost:.3g} / {res.selected.variance:.3g}")
    print("  certified pool    : " +
          ", ".join(f"{p.strategy}[s={p.strength:.2f},score={p.score:.3f}]"
                    for p in res.admissible))


def main():
    rng = np.random.default_rng(7)
    weights = PlannerWeights()
    thr = ContractThresholds()
    print("lattice order by assumption strength:",
          " < ".join(k for k, _ in sorted(STRATEGY_STRENGTH.items(),
                                          key=lambda kv: kv[1])))
    print(f"planner weights: alpha(cost)={weights.alpha}, "
          f"beta(variance)={weights.beta}, gamma(robustness)={weights.gamma}")

    # strong proxies: proximal certifies
    d_strong = make_proximal_oracle(n=5000, lam=1.0, defect=0.15, tau=0.5, rng=rng)
    res = plan(d_strong, treatment_side=["Z"], outcome_side=["W"],
               weights=weights, thr=thr, allow_backdoor_fallback=True)
    report("Strong proxies, backdoor fallback ENABLED:", res)
    print("  note: even though backdoor is cheaper, it cannot prune the more")
    print("        robust proximal plan -- robustness dominates in the lattice.")

    # weak proxies, fallback disabled -> refuse
    d_weak = make_proximal_oracle(n=5000, lam=0.12, defect=0.15, tau=0.5, rng=rng)
    res = plan(d_weak, treatment_side=["Z"], outcome_side=["W"],
               weights=weights, thr=thr, allow_backdoor_fallback=False)
    report("Weak proxies, backdoor fallback DISABLED:", res)
    print("  -> the honest action under un-certifiable proxies is to refuse.")


if __name__ == "__main__":
    main()
