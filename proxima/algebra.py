"""Typed causal-role algebra (paper Section IV).

Every variable carries a *role*, a *modality provenance*, and a *temporal
stratum*. Relational-style operators are equipped with typing rules that,
relative to an analyst-declared graph ``G_sigma``, refuse compositions that
break identifiability:

* ``T-ADJ``  : no conditioning on a collider (common descendant of T and Y);
* ``T-POST`` : no casting a post-treatment variable to a confounder role;
* ``T-LEAK`` : proxy exclusivity / no leakage of a negative-control proxy.

The typing rules are deliberately *syntactic*. As stressed in the paper, they
enforce internal consistency of the analyst's declaration and block
compositions that are exclusion violations by construction; whether the
declared edges of ``G_sigma`` themselves hold is a substantive claim delegated
to the empirical refutation operators in :mod:`proxima.contract`.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, Iterable, List, Optional, Set, Tuple


class Role(str, Enum):
    """Causal roles, paper R = {T, Y, C, Z, W, M, I}."""

    TREATMENT = "T"
    OUTCOME = "Y"
    CONFOUNDER = "C"          # confounder-proxy used as covariate
    NCE = "Z"                 # negative-control exposure (treatment-side proxy)
    NCO = "W"                 # negative-control outcome (outcome-side proxy)
    MEDIATOR = "M"
    INSTRUMENT = "I"
    LATENT = "U"              # never observed; bookkeeping only


class Modality(str, Enum):
    EHR = "ehr"
    IMG = "img"
    TXT = "txt"
    WAV = "wav"
    NONE = "none"             # for abstract nodes such as U, A, Y themselves


class Stratum(str, Enum):
    """Temporal stratum relative to treatment."""

    PRE = "pre"
    AT = "at"
    POST = "post"


@dataclass(frozen=True)
class TypedVar:
    """A typed variable ``v : <role, modality, stratum>`` (paper Eq. 9)."""

    name: str
    role: Role
    modality: Modality = Modality.NONE
    stratum: Stratum = Stratum.PRE

    @property
    def type_triple(self) -> Tuple[Role, Modality, Stratum]:
        return (self.role, self.modality, self.stratum)

    def __str__(self) -> str:  # pragma: no cover - cosmetic
        return f"{self.name}:<{self.role.value},{self.modality.value},{self.stratum.value}>"


class TypeError_(Exception):
    """Raised when an operator composition fails a static typing rule."""

    def __init__(self, rule: str, message: str):
        self.rule = rule
        super().__init__(f"[{rule}] {message}")


@dataclass
class CausalSchema:
    """A causal schema ``Sigma``: typed variables + a declared annotation graph.

    ``edges`` are *directed* edges ``(parent_name, child_name)`` of the
    analyst-declared graph ``G_sigma`` (paper Section IV-B). Paths through the
    latent ``U`` are modelled explicitly so that "directed path to Y not
    through U" can be evaluated.
    """

    variables: Dict[str, TypedVar] = field(default_factory=dict)
    edges: List[Tuple[str, str]] = field(default_factory=list)

    # ------------------------------------------------------------------ build
    def add(self, var: TypedVar) -> "CausalSchema":
        self.variables[var.name] = var
        return self

    def add_edge(self, parent: str, child: str) -> "CausalSchema":
        self.edges.append((parent, child))
        return self

    # --------------------------------------------------------------- queries
    def role_of(self, name: str) -> Role:
        return self.variables[name].role

    def by_role(self, role: Role) -> List[TypedVar]:
        return [v for v in self.variables.values() if v.role == role]

    def treatment(self) -> TypedVar:
        ts = self.by_role(Role.TREATMENT)
        if not ts:
            raise ValueError("schema has no treatment variable")
        return ts[0]

    def outcome(self) -> TypedVar:
        ys = self.by_role(Role.OUTCOME)
        if not ys:
            raise ValueError("schema has no outcome variable")
        return ys[0]

    def _children(self, name: str) -> List[str]:
        return [c for (p, c) in self.edges if p == name]

    def reachable(self, start: str, *, avoid: Optional[Set[str]] = None) -> Set[str]:
        """All nodes reachable from ``start`` by directed edges, avoiding
        any node in ``avoid`` (used to express "path not through U")."""
        avoid = avoid or set()
        seen: Set[str] = set()
        stack = [start]
        while stack:
            cur = stack.pop()
            for nxt in self._children(cur):
                if nxt in avoid or nxt in seen:
                    continue
                seen.add(nxt)
                stack.append(nxt)
        return seen

    def is_descendant_of_both(self, name: str, a: str, b: str) -> bool:
        """True if ``name`` is reachable from both ``a`` and ``b`` (collider)."""
        return name in self.reachable(a) and name in self.reachable(b)

    def has_path_to_outcome_not_through_U(self, name: str) -> bool:
        """``v ~> Y`` not through U in G_sigma (paper T-LEAK clause)."""
        y = self.outcome().name
        latent = {v.name for v in self.variables.values() if v.role == Role.LATENT}
        return y in self.reachable(name, avoid=latent)


# ===========================================================================
# Static typing rules (paper Section IV-B)
# ===========================================================================
def check_T_ADJ(schema: CausalSchema, adjust_on: Iterable[str]) -> None:
    """No-collider adjustment: forbid conditioning on a common descendant of
    treatment and outcome."""
    t = schema.treatment().name
    y = schema.outcome().name
    for name in adjust_on:
        if schema.is_descendant_of_both(name, t, y):
            raise TypeError_(
                "T-ADJ",
                f"'{name}' is a collider (descendant of both {t} and {y}); "
                "adjusting on it opens a non-causal path.",
            )


def check_T_POST(schema: CausalSchema, cast_to_confounder: Iterable[str]) -> None:
    """No post-treatment adjustment: a ``post`` variable may not be cast to a
    confounder role."""
    for name in cast_to_confounder:
        v = schema.variables[name]
        if v.stratum == Stratum.POST:
            raise TypeError_(
                "T-POST",
                f"'{name}' is post-treatment and cannot serve as a confounder "
                "(would adjust away part of the effect / open a collider path).",
            )


def check_T_LEAK(
    schema: CausalSchema,
    nce_vars: Iterable[str],
    nco_vars: Iterable[str],
    outcome_model_vars: Iterable[str],
) -> None:
    """Proxy exclusivity / no leakage.

    A modality cast to ``Z`` (NCE) must (a) not also be cast to ``W`` (NCO),
    (b) not feed the outcome model, (c) not come from a ``post`` stratum, and
    (d) have no declared directed path to Y other than through U.
    """
    nce = list(nce_vars)
    nco = set(nco_vars)
    outcome_model = set(outcome_model_vars)
    nco_modalities = {schema.variables[n].modality for n in nco}

    for name in nce:
        v = schema.variables[name]
        if name in nco:
            raise TypeError_("T-LEAK", f"'{name}' is cast to both Z and W (proxy reuse).")
        if v.modality in nco_modalities and v.modality != Modality.NONE:
            raise TypeError_(
                "T-LEAK",
                f"modality '{v.modality.value}' of NCE '{name}' also provisions an "
                "NCO; one modality may not serve both proxy sides.",
            )
        if name in outcome_model:
            raise TypeError_("T-LEAK", f"NCE '{name}' also feeds the outcome model.")
        if v.stratum == Stratum.POST:
            raise TypeError_("T-LEAK", f"NCE '{name}' is realized post-treatment.")
        if schema.has_path_to_outcome_not_through_U(name):
            raise TypeError_(
                "T-LEAK",
                f"NCE '{name}' has a declared directed path to the outcome not "
                "through U (NCE exclusion (4) violated by declaration).",
            )


# ===========================================================================
# Denotational semantics: a number or a typed Refused (paper Section IV-C)
# ===========================================================================
# Conditions K = {overlap, Z-complete, W-complete, exclusion, collider, ...}
CONDITIONS = {
    "overlap",
    "Z-complete",
    "W-complete",
    "exclusion",
    "collider",
    "post-treatment",
    "no-admissible-plan",
}


@dataclass(frozen=True)
class Refused:
    """The bottom element ``_|_c`` of the estimand lattice, annotated by the
    violated condition ``c``. Strict in joins/projections so the condition is
    carried, not erased (paper Prop. 2)."""

    condition: str
    detail: str = ""

    def __post_init__(self):
        if self.condition not in CONDITIONS:
            # not fatal, but keep the vocabulary honest
            object.__setattr__(self, "condition", f"other:{self.condition}")

    def __bool__(self) -> bool:  # falsy, like a bottom value
        return False

    def __str__(self) -> str:  # pragma: no cover - cosmetic
        d = f" ({self.detail})" if self.detail else ""
        return f"Refused[{self.condition}]{d}"
