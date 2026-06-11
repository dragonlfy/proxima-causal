"""Materialized bridge-function views amortize repeated queries (paper Sec VII).

A fitted outcome bridge is an expensive two-stage solve. When many queries
share the same (strategy, role-assignment, data-provenance) signature -- e.g. a
dashboard re-asking the same estimand as a cohort grows, or a sweep over
decision thresholds -- the bridge can be *materialized once and reused*. This
is a pure efficiency layer: the cache is keyed by a content hash of the inputs,
so a hit returns a bit-identical bridge and never changes the answer.

Provenance-keyed invalidation means that refreshing one modality dirties only
the views that depend on it, not the whole store.

Run:  python examples/04_amortization.py
"""
from __future__ import annotations

import time

import numpy as np

from proxima.datasets import make_proximal_oracle
from proxima.views import ViewStore


def main():
    rng = np.random.default_rng(3)
    d = make_proximal_oracle(n=12000, lam=1.0, defect=0.1, tau=0.5, rng=rng)
    store = ViewStore()
    roles = {"Z": ("Z",), "W": ("W",)}
    prov = ["EHR", "IMG"]

    n_queries = 50
    print(f"Issuing {n_queries} queries with the same estimand signature\n")

    # cold: first call fits and materializes
    t0 = time.perf_counter()
    _, hit = store.get_or_fit(d, "px", roles, prov)
    cold = time.perf_counter() - t0
    print(f"  query 1 (cold) : hit={hit}  time={cold*1e3:7.3f} ms  (bridge solved)")

    # warm: subsequent identical calls hit the cache
    t0 = time.perf_counter()
    for _ in range(n_queries - 1):
        _, hit = store.get_or_fit(d, "px", roles, prov)
    warm_total = time.perf_counter() - t0
    warm = warm_total / (n_queries - 1)
    print(f"  queries 2..{n_queries} (warm): hit={hit}  avg time={warm*1e3:7.3f} ms  (cache hit)")

    speedup = cold / warm if warm > 0 else float("inf")
    print(f"\n  cache: {store.hits} hits / {store.misses} misses, "
          f"{store.n_views} materialized view(s)")
    print(f"  per-query speedup from amortization: ~{speedup:,.0f}x")

    # cost without the cache: every query re-solves
    store.reset_counters()
    t0 = time.perf_counter()
    fresh = ViewStore()
    for _ in range(n_queries):
        fresh.get_or_fit(d, "px", roles, prov)
        fresh.invalidate_modality("EHR")           # force a miss every time
    no_cache = time.perf_counter() - t0
    with_cache = cold + warm_total
    print(f"\n  wall-clock for {n_queries} queries:")
    print(f"    without reuse (always re-solve): {no_cache*1e3:8.1f} ms")
    print(f"    with materialized views        : {with_cache*1e3:8.1f} ms")

    # provenance-keyed invalidation
    print("\nProvenance-keyed invalidation:")
    store.get_or_fit(d, "px", roles, ["EHR", "IMG"])
    store.get_or_fit(d, "px", {"Z": ("Z",), "W": ("W",)}, ["LABS_ONLY"])
    before = store.n_views
    dropped = store.invalidate_modality("IMG")
    print(f"  refreshing the IMG modality invalidated {dropped} of {before} view(s);")
    print(f"  views not depending on IMG remain valid ({store.n_views} left).")
    print("\nThe answer is identical with or without the cache -- this layer is")
    print("efficiency-only and carries no identification assumptions.")


if __name__ == "__main__":
    main()
