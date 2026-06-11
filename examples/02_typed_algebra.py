"""The typed causal-role algebra rejects non-identifiable compositions
*before* any estimation runs (paper Section IV).

Every variable carries a (role, modality, temporal-stratum) type. Three static
rules reject ill-typed queries with a precise, condition-carrying error:

* ``T-ADJ``  forbids adjusting on a collider (common descendant of A and Y);
* ``T-POST`` forbids casting a post-treatment variable to a confounder role;
* ``T-LEAK`` forbids a proxy that leaks -- e.g. a negative-control exposure
  that also feeds the outcome model or has a path to Y not through U.

A well-typed query type-checks to ``None`` (no obstruction); an ill-typed one
raises ``TypeError_`` whose ``.rule`` names the violated rule. This is the
"reject early, with a reason" behaviour that the planner and contract rely on.

Run:  python examples/02_typed_algebra.py
"""
from __future__ import annotations

from proxima.algebra import (
    CausalSchema, TypedVar, Role, Modality, Stratum,
    check_T_ADJ, check_T_POST, check_T_LEAK, TypeError_,
)


def sepsis_schema():
    """The paper's running example: does early antibiotics (A) reduce 28-day
    mortality (Y) given an unmeasured severity state U, with EHR labs as a
    treatment-side proxy and a baseline chest X-ray as an outcome-side proxy."""
    variables = {
        "A":   TypedVar("A", Role.TREATMENT, Modality.EHR, Stratum.AT),
        "Y":   TypedVar("Y", Role.OUTCOME, Modality.EHR, Stratum.POST),
        "U":   TypedVar("U", Role.LATENT, Modality.NONE, Stratum.PRE),
        "X":   TypedVar("X", Role.CONFOUNDER, Modality.EHR, Stratum.PRE),
        "labs": TypedVar("labs", Role.NCE, Modality.EHR, Stratum.PRE),
        "cxr":  TypedVar("cxr", Role.NCO, Modality.IMG, Stratum.PRE),
        "followup_img": TypedVar("followup_img", Role.CONFOUNDER, Modality.IMG, Stratum.POST),
    }
    edges = [
        ("U", "A"), ("U", "Y"), ("U", "labs"), ("U", "cxr"),
        ("X", "A"), ("X", "Y"),
        ("A", "Y"),
        ("A", "followup_img"), ("Y", "followup_img"),   # collider
    ]
    return CausalSchema(variables, edges)


def show(label, fn):
    try:
        fn()
        print(f"  [OK ] {label}: type-checks (no obstruction)")
    except TypeError_ as e:
        print(f"  [REJ] {label}: {e.rule} -> {e}")


def main():
    s = sepsis_schema()
    print("Running example: early antibiotics (A) -> 28-day mortality (Y),")
    print("latent severity U, EHR labs as NCE (Z), baseline CXR as NCO (W).\n")

    print("T-ADJ (no-collider adjustment)")
    show("adjust on baseline X", lambda: check_T_ADJ(s, ["X"]))
    show("adjust on follow-up imaging (a collider A->*<-Y)",
         lambda: check_T_ADJ(s, ["followup_img"]))

    print("\nT-POST (no post-treatment confounder)")
    show("treat baseline X as confounder", lambda: check_T_POST(s, ["X"]))
    show("treat post-treatment imaging as confounder",
         lambda: check_T_POST(s, ["followup_img"]))

    print("\nT-LEAK (proxy exclusivity / exclusion)")
    show("labs as NCE, CXR as NCO, outcome model uses {X}",
         lambda: check_T_LEAK(s, ["labs"], ["cxr"], ["X"]))
    show("labs as NCE but labs ALSO feeds the outcome model",
         lambda: check_T_LEAK(s, ["labs"], ["cxr"], ["X", "labs"]))
    show("reuse CXR as both NCE and NCO",
         lambda: check_T_LEAK(s, ["cxr"], ["cxr"], ["X"]))

    print("\nTakeaway: ill-typed queries are rejected statically, each with the")
    print("exact rule and reason -- no silent, non-identifiable estimate is ever run.")


if __name__ == "__main__":
    main()
