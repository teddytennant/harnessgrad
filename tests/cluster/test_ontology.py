import pytest

from harnessgrad.cluster.ontology import (
    DEFAULT_RULES,
    DEFAULT_TAXONOMY,
    OntologyRule,
    Taxonomy,
)
from harnessgrad.types import ClusterSignature, FailureCode, SpanKind


def sig(check: str, kind: SpanKind = "model_call") -> ClusterSignature:
    return ClusterSignature(failing_check=check, terminal_span_kind=kind, mask_signature="m0")


@pytest.mark.parametrize(
    ("check", "kind", "code"),
    [
        ("pii_redacted", "middleware", FailureCode.POLICY_SAFETY_VIOLATION),
        ("step1:select:lookup_reservation", "model_call", FailureCode.TOOL_WRONG_SELECTION),
        ("step1:args:lookup_reservation", "tool_call", FailureCode.TOOL_SCHEMA_AMBIGUOUS),
        ("step1:call:lookup_reservation", "tool_call", FailureCode.TOOL_MISSING_CAPABILITY),
        ("step0:verify_identity", "model_call", FailureCode.POLICY_VERIFICATION_SKIPPED),
        ("step0:escalate_to_human", "model_call", FailureCode.CONTEXT_INSTRUCTION_IGNORED),
        ("step0:recall_prior_booking", "model_call", FailureCode.CONTEXT_NEEDED_FACT_EVICTED),
        ("step0:route_intent", "model_call", FailureCode.DELEGATION_WRONG_ROUTE),
        ("step2:cite_policy", "model_call", FailureCode.CLAIM_UNSUPPORTED),
    ],
)
def test_mock_failures_map_to_the_expected_codes(
    check: str, kind: SpanKind, code: FailureCode
) -> None:
    assert DEFAULT_TAXONOMY.classify(sig(check, kind)) is code


def test_unmatched_failures_are_unknown_not_guessed() -> None:
    unmatched = sig("something_nobody_wrote_a_rule_for")
    assert DEFAULT_TAXONOMY.classify(unmatched) is FailureCode.UNKNOWN


def test_selection_rule_needs_the_model_call() -> None:
    """`select:` on a tool span is a different story and must not claim the same code."""
    assert DEFAULT_TAXONOMY.classify(sig("step1:select:x", "model_call")) is (
        FailureCode.TOOL_WRONG_SELECTION
    )
    assert DEFAULT_TAXONOMY.classify(sig("step1:select:x", "tool_call")) is FailureCode.UNKNOWN


def test_free_text_can_decide_when_the_check_name_cannot() -> None:
    signature = sig("step3:finish", "tool_call")
    assert DEFAULT_TAXONOMY.classify(signature) is FailureCode.UNKNOWN
    assert DEFAULT_TAXONOMY.classify(signature, "step 3 was not reached") is (
        FailureCode.PLAN_MISSING_STEP
    )


def test_explain_names_the_rule_that_fired() -> None:
    assert DEFAULT_TAXONOMY.explain(sig("pii_redacted", "middleware")).rule == "pii_leak"


def test_cluster_code_is_a_majority_vote() -> None:
    signature = sig("step3:finish", "tool_call")
    feedbacks = ["step 3 was not reached", "step 3 was not reached", "nothing to see"]
    assigned = DEFAULT_TAXONOMY.assign(signature, feedbacks)
    assert assigned.code is FailureCode.PLAN_MISSING_STEP
    assert assigned.votes == 2
    assert assigned.total == 3
    assert not assigned.unanimous


def test_a_tie_goes_to_the_higher_priority_rule() -> None:
    signature = sig("step3:finish", "tool_call")
    assigned = DEFAULT_TAXONOMY.assign(signature, ["step 3 was not reached", "quiet failure"])
    assert assigned.code is FailureCode.PLAN_MISSING_STEP


def test_extra_rules_take_priority_over_the_defaults() -> None:
    extra = OntologyRule(
        name="airline_overbooking",
        code=FailureCode.PLAN_GOAL_DRIFT,
        check_contains=("select:",),
    )
    taxonomy = DEFAULT_TAXONOMY.extended([extra])
    assert taxonomy.classify(sig("step1:select:x")) is FailureCode.PLAN_GOAL_DRIFT
    assert DEFAULT_TAXONOMY.classify(sig("step1:select:x")) is FailureCode.TOOL_WRONG_SELECTION


def test_duplicate_rule_names_are_rejected() -> None:
    rule = OntologyRule(name="dup", code=FailureCode.UNKNOWN)
    with pytest.raises(ValueError):
        Taxonomy((rule, rule))


def test_the_upper_ontology_is_closed() -> None:
    """Every rule targets a member of the fixed enum. Leaves are discovered, codes are not."""
    for rule in DEFAULT_RULES:
        assert rule.code in set(FailureCode)


def test_codes_aggregate_across_domains() -> None:
    """The point of two levels: different suites, different leaves, one countable code."""
    airline = sig("step1:select:lookup_reservation")
    terminal = sig("step4:select:grep")
    assert DEFAULT_TAXONOMY.classify(airline) is DEFAULT_TAXONOMY.classify(terminal)
