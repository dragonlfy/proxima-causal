"""PROXIMA -- an identification-aware causal query engine over multimodal data.

Reference implementation accompanying the paper
*"Modalities Are Proxies, Not Features: Identification-Aware Causal Query
Processing over Multimodal Clinical Data."*

The four contributions map to four modules:

* :mod:`proxima.algebra`  -- typed causal-role algebra (T-ADJ, T-POST, T-LEAK);
* :mod:`proxima.planner`  -- identification lattice + cost/variance planner;
* :mod:`proxima.contract` -- fitness-for-causal-use contract + Theorem-2 interval;
* :mod:`proxima.views`    -- materialized bridge-function views (efficiency only).

:mod:`proxima.engine` ties them together; :mod:`proxima.datasets` provides the
synthetic proximal oracle with known ground truth.
"""
from .algebra import (
    CausalSchema, Modality, Refused, Role, Stratum, TypedVar,
    TypeError_, check_T_ADJ, check_T_POST, check_T_LEAK,
)
from .bridge import (
    OutcomeBridge, fit_outcome_bridge, psi_outcome_bridge,
    completeness_sigma_min, completeness_profile, measure_defect,
    proximal_overlap, bootstrap_se,
)
from .contract import (
    ContractThresholds, Certificate, certify, placebo_test, overid_test,
    partial_identification_interval, PartialID, calibrate_C1,
)
from .planner import (
    Plan, PlannerWeights, PlanResult, plan, STRATEGY_STRENGTH,
)
from .views import ViewStore, ViewKey
from .engine import Proxima, Answer, Result
from .datasets import make_proximal_oracle, OracleData

__version__ = "0.1.0"

__all__ = [
    # algebra
    "CausalSchema", "Modality", "Refused", "Role", "Stratum", "TypedVar",
    "TypeError_", "check_T_ADJ", "check_T_POST", "check_T_LEAK",
    # bridge
    "OutcomeBridge", "fit_outcome_bridge", "psi_outcome_bridge",
    "completeness_sigma_min", "completeness_profile", "measure_defect",
    "proximal_overlap", "bootstrap_se",
    # contract
    "ContractThresholds", "Certificate", "certify", "placebo_test",
    "overid_test", "partial_identification_interval", "PartialID", "calibrate_C1",
    # planner
    "Plan", "PlannerWeights", "PlanResult", "plan", "STRATEGY_STRENGTH",
    # views / engine / data
    "ViewStore", "ViewKey", "Proxima", "Answer", "Result",
    "make_proximal_oracle", "OracleData",
    "__version__",
]
