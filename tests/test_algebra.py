"""Tests for the typed causal-role algebra (T-ADJ, T-POST, T-LEAK)."""
import pytest

from proxima.algebra import (
    CausalSchema, TypedVar, Role, Modality, Stratum,
    check_T_ADJ, check_T_POST, check_T_LEAK, TypeError_, Refused, CONDITIONS,
)


def schema():
    variables = {
        "A": TypedVar("A", Role.TREATMENT, Modality.EHR, Stratum.AT),
        "Y": TypedVar("Y", Role.OUTCOME, Modality.EHR, Stratum.POST),
        "U": TypedVar("U", Role.LATENT, Modality.NONE, Stratum.PRE),
        "X": TypedVar("X", Role.CONFOUNDER, Modality.EHR, Stratum.PRE),
        "labs": TypedVar("labs", Role.NCE, Modality.EHR, Stratum.PRE),
        "cxr": TypedVar("cxr", Role.NCO, Modality.IMG, Stratum.PRE),
        "post_img": TypedVar("post_img", Role.CONFOUNDER, Modality.IMG, Stratum.POST),
    }
    edges = [
        ("U", "A"), ("U", "Y"), ("U", "labs"), ("U", "cxr"),
        ("X", "A"), ("X", "Y"), ("A", "Y"),
        ("A", "post_img"), ("Y", "post_img"),
    ]
    return CausalSchema(variables, edges)


def test_t_adj_allows_baseline_confounder():
    check_T_ADJ(schema(), ["X"])  # must not raise


def test_t_adj_rejects_collider():
    with pytest.raises(TypeError_) as ei:
        check_T_ADJ(schema(), ["post_img"])
    assert ei.value.rule == "T-ADJ"


def test_t_post_allows_pretreatment():
    check_T_POST(schema(), ["X"])


def test_t_post_rejects_post_treatment_confounder():
    with pytest.raises(TypeError_) as ei:
        check_T_POST(schema(), ["post_img"])
    assert ei.value.rule == "T-POST"


def test_t_leak_clean():
    check_T_LEAK(schema(), ["labs"], ["cxr"], ["X"])


def test_t_leak_rejects_proxy_in_outcome_model():
    with pytest.raises(TypeError_) as ei:
        check_T_LEAK(schema(), ["labs"], ["cxr"], ["X", "labs"])
    assert ei.value.rule == "T-LEAK"


def test_t_leak_rejects_proxy_reuse():
    with pytest.raises(TypeError_) as ei:
        check_T_LEAK(schema(), ["cxr"], ["cxr"], ["X"])
    assert ei.value.rule == "T-LEAK"


def test_refused_is_falsy_and_carries_condition():
    r = Refused("overlap", "demo")
    assert not r
    assert r.condition == "overlap"


def test_refused_normalizes_unknown_condition():
    r = Refused("not-a-real-condition")
    assert r.condition.startswith("other:")


def test_conditions_vocabulary_complete():
    for c in ("overlap", "W-complete", "exclusion", "post-treatment",
              "no-admissible-plan"):
        assert c in CONDITIONS
