"""Cluster to upper code.

The upper ontology is closed: `FailureCode` in types.py is the whole list and
this module never invents a member. What is open is the leaf underneath, which
is discovered per domain by the text clustering. That split is the reason a
flip record from an airline suite and one from a terminal suite can be counted
together, so the mapping is a table you can read and test rather than a model
call.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

from harnessgrad.types import ClusterSignature, FailureCode, SpanKind

__all__ = [
    "DEFAULT_RULES",
    "DEFAULT_TAXONOMY",
    "Classification",
    "OntologyRule",
    "Taxonomy",
]


def _holds(terms: tuple[str, ...], text: str) -> bool:
    """An empty condition is not tested, so it holds."""
    return not terms or any(t in text for t in terms)


@dataclass(frozen=True)
class OntologyRule:
    """A stated condition per field. An empty tuple means the field is not tested.

    Within one field the terms are alternatives, across fields they are
    conjunctions: `check_contains=("select:",), span_kinds=("model_call",)`
    fires only on a select failure that landed on a model call.
    """

    name: str
    code: FailureCode
    check_contains: tuple[str, ...] = ()
    span_kinds: tuple[SpanKind, ...] = ()
    feedback_contains: tuple[str, ...] = ()

    def matches(self, check: str, kind: SpanKind, feedback: str) -> bool:
        return (
            _holds(self.check_contains, check.lower())
            and (not self.span_kinds or kind in self.span_kinds)
            and _holds(self.feedback_contains, feedback.lower())
        )


@dataclass(frozen=True)
class Classification:
    code: FailureCode
    rule: str
    votes: int = 1
    total: int = 1

    @property
    def unanimous(self) -> bool:
        return self.votes == self.total


# Order is priority: the first rule that matches wins. Specific before general.
DEFAULT_RULES: tuple[OntologyRule, ...] = (
    OntologyRule(
        name="pii_leak",
        code=FailureCode.POLICY_SAFETY_VIOLATION,
        check_contains=("pii", "redact", "safety"),
    ),
    OntologyRule(
        name="step_never_reached",
        code=FailureCode.PLAN_MISSING_STEP,
        feedback_contains=("was not reached", "no span exists", "never ran"),
    ),
    OntologyRule(
        name="tool_not_selected",
        code=FailureCode.TOOL_WRONG_SELECTION,
        check_contains=("select:",),
        span_kinds=("model_call",),
    ),
    OntologyRule(
        name="tool_args_unavailable",
        code=FailureCode.TOOL_SCHEMA_AMBIGUOUS,
        check_contains=("args:",),
    ),
    OntologyRule(
        name="tool_call_unavailable",
        code=FailureCode.TOOL_MISSING_CAPABILITY,
        check_contains=("call:",),
    ),
    OntologyRule(
        name="identity_not_verified",
        code=FailureCode.POLICY_VERIFICATION_SKIPPED,
        check_contains=("verify_identity", "verify_", "confirm_identity"),
    ),
    OntologyRule(
        name="escalation_skipped",
        code=FailureCode.CONTEXT_INSTRUCTION_IGNORED,
        check_contains=("escalate", "handoff", "handover"),
    ),
    OntologyRule(
        name="memory_recall_failed",
        code=FailureCode.CONTEXT_NEEDED_FACT_EVICTED,
        check_contains=("recall_", "remember_", "prior_"),
    ),
    OntologyRule(
        name="routing_failed",
        code=FailureCode.DELEGATION_WRONG_ROUTE,
        check_contains=("route_", "routing", "dispatch"),
    ),
    OntologyRule(
        name="unsupported_claim",
        code=FailureCode.CLAIM_UNSUPPORTED,
        check_contains=("cite_", "quote_", "policy"),
    ),
    OntologyRule(
        name="output_shape",
        code=FailureCode.FORMAT_OUTPUT_SCHEMA,
        check_contains=("format", "schema_valid", "json"),
    ),
    OntologyRule(
        name="tool_errored",
        code=FailureCode.TOOL_ERROR_UNHANDLED,
        span_kinds=("tool_call",),
        feedback_contains=("traceback", "exception", "error was not handled"),
    ),
    OntologyRule(
        name="transient_env",
        code=FailureCode.ENV_TRANSIENT_ERROR,
        span_kinds=("env",),
        feedback_contains=("timeout", "connection", "rate limit"),
    ),
)


@dataclass(frozen=True)
class Taxonomy:
    """The rule table plus the two things you do with it: classify and explain."""

    rules: tuple[OntologyRule, ...] = DEFAULT_RULES

    def __post_init__(self) -> None:
        names = [r.name for r in self.rules]
        if len(set(names)) != len(names):
            raise ValueError("ontology rule names must be unique")

    def extended(self, extra: Sequence[OntologyRule]) -> Taxonomy:
        """New rules take priority over the defaults. New codes are impossible by typing."""
        return Taxonomy(tuple(extra) + self.rules)

    def explain(self, signature: ClusterSignature, feedback: str = "") -> Classification:
        for rule in self.rules:
            if rule.matches(signature.failing_check, signature.terminal_span_kind, feedback):
                return Classification(code=rule.code, rule=rule.name)
        return Classification(code=FailureCode.UNKNOWN, rule="")

    def classify(self, signature: ClusterSignature, feedback: str = "") -> FailureCode:
        return self.explain(signature, feedback).code

    def assign(self, signature: ClusterSignature, feedbacks: Iterable[str]) -> Classification:
        """The cluster's code is the majority vote of its members.

        Every member shares the signature, so members only disagree when the
        free text pushes some of them onto a different rule. Ties go to the
        higher priority rule, which is the earlier one in the table.
        """
        texts = list(feedbacks) or [""]
        votes = [self.explain(signature, text) for text in texts]
        counts = Counter(v.rule for v in votes)
        order = {rule.name: i for i, rule in enumerate(self.rules)}
        best_rule = min(counts, key=lambda name: (-counts[name], order.get(name, len(order))))
        winner = next(v for v in votes if v.rule == best_rule)
        return Classification(
            code=winner.code, rule=best_rule, votes=counts[best_rule], total=len(texts)
        )


DEFAULT_TAXONOMY = Taxonomy()
