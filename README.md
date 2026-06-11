# PROXIMA

**Identification-aware causal query processing over multimodal clinical data.**

Reference implementation accompanying the paper
*"Modalities Are Proxies, Not Features: Identification-Aware Causal Query
Processing over Multimodal Clinical Data."*

> **Thesis.** In multimodal clinical records, an extra modality (a chest X-ray,
> a note embedding, a waveform) is usually treated as just more *features* to
> throw into a model. But for **causal** questions a modality is more often a
> noisy **proxy** for an unmeasured state — disease severity, frailty, care
> intensity — than a clean covariate. Adjusting for a proxy as if it were a
> confounder neither removes the bias it is meant to remove nor leaves the
> estimand identified. PROXIMA takes the proxy view seriously: it tracks the
> *causal role* of every variable in the type system, plans an identification
> strategy that is actually licensed by those roles, and returns either a
> calibrated answer **with a sensitivity interval** or a **typed refusal** —
> never a confidently wrong point estimate.

---

## Why this exists

A query like *"what is the effect of early antibiotics on 28-day mortality?"*
is not a SELECT. Answering it correctly requires deciding **which** identification
strategy the available data support, **checking** the assumptions that strategy
needs, and **quantifying** what happens when those assumptions only hold
approximately. PROXIMA makes each of those steps a first-class, inspectable
component:

| Paper contribution | Module | What it does |
|---|---|---|
| Typed causal-role algebra | [`proxima/algebra.py`](proxima/algebra.py) | Every variable carries `(role, modality, temporal-stratum)`. Static rules `T-ADJ`, `T-POST`, `T-LEAK` reject non-identifiable compositions *before* any estimation. |
| Identification planner | [`proxima/planner.py`](proxima/planner.py) | Cost/variance optimization over a lattice of strategies `bd ◁ fd ◁ iv ◁ px` ordered by assumption strength; selects a plan on the Pareto frontier (Alg. 1, Eq. 15). |
| Fitness-for-causal-use contract | [`proxima/contract.py`](proxima/contract.py) | Overlap + completeness screen, placebo / over-identification refutation, and the **Theorem-2 partial-identification interval** with a breakdown defect `δ*` — or a typed `Refused`. |
| Materialized bridge views | [`proxima/views.py`](proxima/views.py) | Caches fitted bridge functions keyed by a content hash; **efficiency only**, never changes an answer. Provenance-keyed invalidation. |

[`proxima/engine.py`](proxima/engine.py) ties them together;
[`proxima/datasets.py`](proxima/datasets.py) provides the synthetic proximal
oracle with known ground truth.

---

## Install

```bash
git clone <your-fork-url> proxima && cd proxima
python -m venv .venv && source .venv/bin/activate
pip install -e .            # core (numpy, scipy)
pip install -e ".[dev]"     # + pytest, to run the test suite
```

Python ≥ 3.9. The only runtime dependencies are NumPy and SciPy.

## Quickstart

```python
import numpy as np
from proxima.datasets import make_proximal_oracle
from proxima.algebra import CausalSchema, TypedVar, Role, Modality, Stratum
from proxima.engine import Proxima, Answer

# 1) declare the causal *types* of your variables (roles, modality, time)
variables = {
    "A": TypedVar("A", Role.TREATMENT,  Modality.EHR, Stratum.AT),
    "Y": TypedVar("Y", Role.OUTCOME,    Modality.EHR, Stratum.POST),
    "Z": TypedVar("Z", Role.NCE,        Modality.EHR, Stratum.PRE),   # treatment-side proxy
    "W": TypedVar("W", Role.NCO,        Modality.IMG, Stratum.PRE),   # outcome-side proxy
    "X": TypedVar("X", Role.CONFOUNDER, Modality.EHR, Stratum.PRE),
    "U": TypedVar("U", Role.LATENT,     Modality.NONE, Stratum.PRE),  # unmeasured
}
edges = [("U","A"),("U","Y"),("U","Z"),("U","W"),("X","A"),("X","Y"),("A","Y")]
schema = CausalSchema(variables, edges)

# 2) build an engine and ask for an ATE
eng = Proxima(schema, C1=0.55)
d = make_proximal_oracle(n=4000, lam=1.0, defect=0.1, tau=0.5,
                         rng=np.random.default_rng(0))

res = eng.query_ate(d, treatment_side=["Z"], outcome_side=["W"],
                    allow_backdoor_fallback=False)

if isinstance(res, Answer):
    print(res)        # psi_hat, [lower, upper], delta, sigma_min, delta*, strategy
else:
    print(res)        # Refused[<condition>]: <reason>
```

When the proxies are strong the engine returns a proximal estimate with a
sensitivity interval; when they are too weak to certify, it returns a typed
`Refused("W-complete", ...)` instead of guessing.

---

## What's reproducible here

Everything in [`examples/`](examples/) runs on the **synthetic proximal oracle**,
a linear-Gaussian SCM where the latent confounder `U` and the true ATE are known
by construction, so estimates can be checked against ground truth directly.

```bash
python examples/01_synthetic_oracle.py    # bias law, coverage, breakdown defect
python examples/02_typed_algebra.py       # T-ADJ / T-POST / T-LEAK rejections
python examples/03_planner.py             # lattice selection & honest refusal
python examples/04_amortization.py        # materialized-view reuse speedup
```

Representative output from `01_synthetic_oracle.py` (your numbers will vary
slightly with the seed):

```
1) Unbiasedness at zero defect (true psi(1)=tau=0.50, psi(0)=0)
   proximal  ATE = +0.519        naive (proxy-as-feature) ATE = +0.759
2) The Theorem-2 bias law:  bias ~= C1 * delta / sigma_min
   calibrated C1 = 0.232   ->   R^2 = 0.953
3) Interval coverage
   proximal partial-ID interval : 100.0%      naive 95% CI : 0.0%
4) Breakdown defect delta* at threshold 0
   point = +0.495   interval = [+0.422, +0.569]   delta* = 1.372
```

Read this as: the proximal bridge recovers the truth where a "modality-as-feature"
regression is badly biased; the size of any residual bias is governed by the
**measured** completeness defect `δ` and the proxy ill-posedness `σ_min⁻¹`
exactly as Theorem 2 predicts; the honest interval covers the truth where a
naive confidence interval collapses; and `δ*` tells you how large an untestable
completeness violation would have to be to overturn the conclusion.

### The synthetic oracle's three knobs

`make_proximal_oracle(...)` exposes the three quantities the contract reasons about:

- **`lam`** — proxy loading on `U`. Larger ⇒ better-separated proxies ⇒ larger
  completeness `σ_min`.
- **`defect`** — magnitude of a curvature mode in the outcome's `U`-dependence
  that the *linear* bridge sieve cannot represent. This is the controllable
  completeness defect `δ`; `0` means a correctly specified bridge.
- **`prop_slope`** — propensity slope, which controls overlap `η`.

Sweep them to move the engine between *answer* and *refusal* and to trace the
bias law.

---

## Mental model of a query

```
        typed query
            │
   ┌────────▼─────────┐   T-ADJ / T-POST / T-LEAK
   │  algebra (types) │──────────────► reject ill-typed  →  Refused[condition]
   └────────┬─────────┘
            │ well-typed
   ┌────────▼─────────┐   lattice  bd ◁ fd ◁ iv ◁ px
   │     planner      │   pick most-defensible certifiable strategy
   └────────┬─────────┘
            │ selected plan
   ┌────────▼─────────┐   overlap, completeness (σ_min),
   │     contract     │   placebo / over-id refutation
   └────────┬─────────┘
            │ certified
   ┌────────▼─────────┐   Theorem-2 interval  [ψ̂ ± C1·δ/σ_min] ± z·se
   │  estimate + δ*   │   breakdown defect δ*
   └────────┬─────────┘
            ▼
     Answer  or  Refused[condition]
```

A weaker strategy (backdoor) is cheaper and lower-variance but rests on stronger
assumptions. The planner will **not** let a cheap, fragile plan displace a
certified proximal one; backdoor is only ever used as an explicit last-resort
fallback (`allow_backdoor_fallback=True`), and in a setting where unmeasured
confounding is suspected you will usually want it **off**.

---

## Scope, honesty, and limitations

This is a research reference implementation. It is deliberately explicit about
what it does **not** claim:

- **`C1` is not universal.** The Theorem-2 constant in `[ψ̂ ± C1·δ/σ_min]` is
  DGP-dependent and must be **pilot-calibrated** (paper Table X). `calibrate_C1`
  and `Proxima.calibrate` fit it from pilot `(bias, δ/σ_min)` pairs; do not
  treat the default `C1=0.55` as a constant of nature.
- **Completeness is *screened*, not *certified*.** `σ_min` is a finite-sample,
  sieve-resolved estimate of an inherently untestable condition. A passing
  screen lowers risk; it does not prove identification. `δ*` exists precisely so
  you report how fragile the conclusion is.
- **The marginal placebo test is sound only for *post-treatment* leakage.** For a
  genuine pre-treatment negative-control outcome, a marginal `W ~ A` regression
  is confounded by `U` and is *not* a valid exclusion test, so the contract does
  not gate on it there; it leans on the completeness and over-identification
  screens instead.
- **Undetectable confounders are out of scope.** Nothing here manufactures
  identification that the data do not support. When proxies cannot certify, the
  honest output is `Refused`.
- **No real patient data is bundled.** The paper's MIMIC-IV / MIMIC-CXR /
  clinical-notes / eICU benchmarks require **PhysioNet-credentialed** access and
  a signed data-use agreement, so they cannot be redistributed here. The public
  artifact reproduces the **synthetic-oracle** experiments end to end. To run on
  MIMIC, obtain credentials from PhysioNet, then wrap your cohort in the same
  `TypedVar` schema and feed arrays with the field layout of
  `proxima.datasets.OracleData`.

---

## Repository layout

```
proxima/
├── proxima/
│   ├── algebra.py     # typed causal-role algebra; T-ADJ / T-POST / T-LEAK; Refused
│   ├── bridge.py      # proximal outcome-bridge estimator; completeness σ_min; δ
│   ├── contract.py    # screens, refutations, Theorem-2 interval, C1 calibration
│   ├── planner.py     # identification lattice + cost/variance/strength selection
│   ├── views.py       # materialized bridge-function views (efficiency only)
│   ├── engine.py      # Proxima engine: typecheck → plan → certify → answer/refuse
│   ├── datasets.py    # synthetic proximal oracle with known ground truth
│   └── __init__.py    # public API
├── examples/          # four runnable demos (see above)
├── tests/             # pytest suite (algebra, bridge, contract, end-to-end)
├── pyproject.toml
├── requirements.txt
├── LICENSE            # MIT
└── README.md
```

## Tests

```bash
pip install -e ".[dev]"
pytest -q
```

The suite checks the typing rules, bridge unbiasedness at zero defect,
completeness monotonicity, interval/breakdown-defect behaviour, and the
end-to-end *answer-vs-refuse* decisions on the oracle.

## Citation

If you use this code, please cite the paper:

```bibtex
@inproceedings{proxima,
  title     = {Modalities Are Proxies, Not Features: Identification-Aware
               Causal Query Processing over Multimodal Clinical Data},
  author    = {PROXIMA authors},
  booktitle = {Proceedings of the IEEE International Conference on Data
               Engineering (ICDE)},
  year      = {2025}
}
```

## License

MIT — see [LICENSE](LICENSE).
