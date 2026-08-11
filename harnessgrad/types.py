"""Shared contract for every harnessgrad package.

Rule for picking a base: pydantic BaseModel when the value crosses a boundary
(ledger row, OTel export, LLM output, signed payload), frozen dataclass when it
is an in-process value object that is only ever constructed by our own code.
"""

from __future__ import annotations

import hashlib
import hmac
import json
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path
from typing import Any, Literal, Protocol, runtime_checkable

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

__all__ = [
    "DEFAULT_ALPHA",
    "MIN_CLUSTER_SUPPORT",
    "Attribution",
    "AttributionEvidence",
    "AttributionMethod",
    "BlameBasis",
    "Check",
    "CheckSeverity",
    "ClusterSignature",
    "ComponentKind",
    "ComponentRef",
    "ContextSegment",
    "Contract",
    "EnvCapabilities",
    "Environment",
    "FailureCluster",
    "FailureCode",
    "FlipDirection",
    "FlipProvenance",
    "FlipRecord",
    "Gradient",
    "Harness",
    "InjectedFault",
    "Intervention",
    "InterventionKind",
    "MutatorKind",
    "ProbeBudget",
    "ProbeResult",
    "ReplayPlan",
    "Span",
    "SpanInjection",
    "SpanKind",
    "Split",
    "Task",
    "TaskSuite",
    "Trace",
    "TraceSlice",
    "Verdict",
    "mask_signature",
    "sign_verdict",
    "verify_verdict",
]

# No edit may be proposed against a cluster backed by fewer distinct tasks.
MIN_CLUSTER_SUPPORT = 3

DEFAULT_ALPHA = 0.05


class _Model(BaseModel):
    """Base for the serialized types. Unknown keys are an error, not a shrug."""

    model_config = ConfigDict(extra="forbid")


# --------------------------------------------------------------------------
# Harness components
# --------------------------------------------------------------------------


class ComponentKind(StrEnum):
    SYSTEM_RULES = "system_rules"
    TOOL_DESCRIPTION = "tool_description"
    TOOL_SCHEMA = "tool_schema"
    TOOL_IMPL = "tool_impl"
    MIDDLEWARE = "middleware"
    SKILL = "skill"
    SUBAGENT = "subagent"
    MEMORY_POLICY = "memory_policy"
    ROUTER = "router"
    META = "meta"


@dataclass(frozen=True)
class Contract:
    """What an editor is allowed to do to one component."""

    signature: str | None
    json_schema: dict[str, Any] | None
    invariants: list[str]
    max_tokens: int
    mutable: bool = True
    writable_paths: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class ComponentRef:
    """A component id is "kind:name" and that shape is load bearing.

    Provenance segments, flip records, and ledger keys all join on it, so a
    malformed id would silently split one component into two across tables.
    """

    id: str
    kind: ComponentKind
    path: Path
    contract: Contract

    def __post_init__(self) -> None:
        prefix, sep, name = self.id.partition(":")
        if not sep or not name:
            raise ValueError(f"component id must be 'kind:name', got {self.id!r}")
        if prefix != self.kind.value:
            raise ValueError(
                f"component id prefix {prefix!r} does not match kind {self.kind.value!r}"
            )

    @property
    def name(self) -> str:
        return self.id.partition(":")[2]

    @staticmethod
    def make_id(kind: ComponentKind, name: str) -> str:
        return f"{kind.value}:{name}"


# --------------------------------------------------------------------------
# Traces
# --------------------------------------------------------------------------

SpanKind = Literal["model_call", "tool_call", "middleware", "judge", "env", "memory"]


@dataclass(frozen=True, slots=True)
class ContextSegment:
    """Half-open byte range [start, end) of the rendered prompt, and its author."""

    start: int
    end: int
    component_id: str

    def __post_init__(self) -> None:
        if self.start < 0:
            raise ValueError("segment start must be non-negative")
        if self.end < self.start:
            raise ValueError("segment end must not precede start")

    @property
    def length(self) -> int:
        return self.end - self.start


def _union_length(ranges: Sequence[tuple[int, int]]) -> int:
    """Total bytes covered, counting a byte once no matter how many ranges hold it."""
    total = 0
    cur_start, cur_end = -1, -1
    for start, end in sorted(ranges):
        if start > cur_end:
            total += max(0, cur_end - cur_start)
            cur_start, cur_end = start, end
        elif end > cur_end:
            cur_end = end
    total += max(0, cur_end - cur_start)
    return total


class Span(_Model):
    span_id: str
    parent_id: str | None = None
    t: int
    kind: SpanKind
    provenance: list[ContextSegment] = Field(default_factory=list)
    request: dict[str, Any] | None = None
    response: dict[str, Any] | None = None
    prefix_hash: str = ""
    metrics: dict[str, float] = Field(default_factory=dict)

    def mass(self) -> dict[str, int]:
        """Bytes contributed per component. The prior weight over probe purchases.

        Two segments of the same component that overlap contribute their union,
        not their sum. Two different components covering the same bytes each get
        credit for those bytes, because both were in the room.
        """
        by_component: dict[str, list[tuple[int, int]]] = {}
        for seg in self.provenance:
            by_component.setdefault(seg.component_id, []).append((seg.start, seg.end))
        return {cid: _union_length(ranges) for cid, ranges in by_component.items()}

    def components(self) -> set[str]:
        return {seg.component_id for seg in self.provenance}


class Trace(_Model):
    trace_id: str
    task_id: str
    harness_ref: str
    seed: int = 0
    spans: list[Span] = Field(default_factory=list)
    metrics: dict[str, float] = Field(default_factory=dict)
    immutables_checksum: dict[str, str] = Field(default_factory=dict)

    @field_validator("spans")
    @classmethod
    def _unique_span_ids(cls, spans: list[Span]) -> list[Span]:
        ids = [s.span_id for s in spans]
        if len(set(ids)) != len(ids):
            raise ValueError("span ids must be unique within a trace")
        return spans

    def ordered(self) -> list[Span]:
        return sorted(self.spans, key=lambda s: s.t)

    def span(self, span_id: str) -> Span:
        for s in self.spans:
            if s.span_id == span_id:
                return s
        raise KeyError(span_id)

    def children(self, span_id: str) -> list[Span]:
        return [s for s in self.ordered() if s.parent_id == span_id]

    def causal_path(self, span_id: str) -> list[Span]:
        """Root first, target last. Step 1 of the gradient walks this."""
        chain: list[Span] = []
        seen: set[str] = set()
        cur: str | None = span_id
        while cur is not None and cur not in seen:
            seen.add(cur)
            span = self.span(cur)
            chain.append(span)
            cur = span.parent_id
        chain.reverse()
        return chain

    def siblings(self, span_id: str) -> list[Span]:
        """Co-producers of the failing call, which the diagnoser must see pinned."""
        target = self.span(span_id)
        return [
            s for s in self.ordered() if s.parent_id == target.parent_id and s.span_id != span_id
        ]

    def mass(self) -> dict[str, int]:
        total: dict[str, int] = {}
        for span in self.spans:
            for cid, n in span.mass().items():
                total[cid] = total.get(cid, 0) + n
        return total


class TraceSlice(_Model):
    """The sibling-conditioned view handed to the diagnoser, never a whole trace."""

    trace_id: str
    task_id: str
    focus_span_id: str
    spans: list[Span] = Field(default_factory=list)
    components: list[str] = Field(default_factory=list)
    mass: dict[str, int] = Field(default_factory=dict)
    failing_checks: list[str] = Field(default_factory=list)


# --------------------------------------------------------------------------
# Verdicts
# --------------------------------------------------------------------------

CheckSeverity = Literal["invariant", "task", "soft"]


class Check(_Model):
    name: str
    passed: bool
    detail: str = ""
    severity: CheckSeverity = "task"


class Verdict(_Model):
    reward: float
    objectives: dict[str, float] = Field(default_factory=dict)
    checks: list[Check] = Field(default_factory=list)
    feedback: str = ""
    signature: str = ""

    def failing_checks(self) -> list[Check]:
        return [c for c in self.checks if not c.passed]

    def invariant_violations(self) -> list[Check]:
        return [c for c in self.checks if not c.passed and c.severity == "invariant"]

    @property
    def passed(self) -> bool:
        return all(c.passed for c in self.checks if c.severity in ("invariant", "task"))

    def unsigned_payload(self) -> bytes:
        """Canonical bytes the HMAC covers. Everything except the signature itself."""
        body = self.model_dump(mode="json", exclude={"signature"})
        return json.dumps(body, sort_keys=True, separators=(",", ":")).encode()


def sign_verdict(verdict: Verdict, key: bytes) -> Verdict:
    """Return a copy carrying the HMAC. The key is per run and lives in the orchestrator."""
    mac = hmac.new(key, verdict.unsigned_payload(), hashlib.sha256).hexdigest()
    return verdict.model_copy(update={"signature": mac})


def verify_verdict(verdict: Verdict, key: bytes) -> bool:
    expected = hmac.new(key, verdict.unsigned_payload(), hashlib.sha256).hexdigest()
    return hmac.compare_digest(expected, verdict.signature)


# --------------------------------------------------------------------------
# Tasks
# --------------------------------------------------------------------------


class Split(StrEnum):
    TRAIN = "train"
    PROBE_ANCHOR = "probe_anchor"
    DEV = "dev"
    TEST = "test"


class Task(_Model):
    id: str
    prompt: str
    domain: str = ""
    split: Split = Split.TRAIN
    tags: list[str] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)


class TaskSuite(_Model):
    name: str
    tasks: list[Task] = Field(default_factory=list)

    @field_validator("tasks")
    @classmethod
    def _unique_task_ids(cls, tasks: list[Task]) -> list[Task]:
        ids = [t.id for t in tasks]
        if len(set(ids)) != len(ids):
            raise ValueError("task ids must be unique within a suite")
        return tasks

    def __len__(self) -> int:
        return len(self.tasks)

    def get(self, task_id: str) -> Task:
        for t in self.tasks:
            if t.id == task_id:
                return t
        raise KeyError(task_id)

    def by_split(self, split: Split) -> list[Task]:
        return [t for t in self.tasks if t.split == split]


# --------------------------------------------------------------------------
# Environment
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class EnvCapabilities:
    """Declared, and checked. `emits_provenance` false means no causal attribution."""

    name: str
    supports_replay: bool = False
    supports_span_injection: bool = False
    deterministic: bool = False
    emits_provenance: bool = False
    max_parallel: int = 1


class SpanInjection(_Model):
    """A corrective observation dropped next to a span before replaying forward."""

    at_span: str
    observation: str
    kind: SpanKind = "env"
    position: Literal["before", "after"] = "after"


class ReplayPlan(_Model):
    """Recorded responses keyed by prefix hash, reused until the run diverges."""

    source_trace_id: str
    responses: dict[str, dict[str, Any]] = Field(default_factory=dict)
    diverge_after_t: int | None = None
    injections: list[SpanInjection] = Field(default_factory=list)

    def response_for(self, prefix_hash: str, t: int) -> dict[str, Any] | None:
        if self.diverge_after_t is not None and t > self.diverge_after_t:
            return None
        return self.responses.get(prefix_hash)


@runtime_checkable
class Harness(Protocol):
    """A git worktree of individually addressable components.

    `with_intervention` covers ablate, restore, and substitute, which are text
    edits. Perturb is not a harness edit; it rides in ReplayPlan.injections.
    """

    def components(self) -> dict[str, ComponentRef]: ...

    def read(self, cid: str) -> str: ...

    def git_ref(self) -> str: ...

    def checksum_immutables(self) -> dict[str, str]: ...

    def with_intervention(self, intervention: Intervention) -> Harness: ...


@runtime_checkable
class Environment(Protocol):
    """The only domain-specific surface in the framework."""

    async def rollout(
        self, harness: Harness, task: Task, *, seed: int, replay: ReplayPlan | None = None
    ) -> Trace: ...

    async def verify(self, task: Task, trace: Trace) -> Verdict: ...

    def capabilities(self) -> EnvCapabilities: ...


# --------------------------------------------------------------------------
# Interventions and probes
# --------------------------------------------------------------------------

InterventionKind = Literal["ablate", "restore", "substitute", "perturb"]


@dataclass(frozen=True)
class Intervention:
    component_id: str
    kind: InterventionKind
    payload: str | None = None
    at_span: str | None = None

    def __post_init__(self) -> None:
        if self.kind == "substitute" and self.payload is None:
            raise ValueError("substitute needs replacement text")
        if self.kind == "perturb":
            if self.at_span is None:
                raise ValueError("perturb needs a span to inject at")
            if self.payload is None:
                raise ValueError("perturb needs a corrective observation")
        if self.kind == "ablate" and self.payload is not None:
            raise ValueError("ablate takes no payload")

    @property
    def key(self) -> str:
        """Stable ledger key. Payload text is hashed so long substitutions stay short."""
        digest = hashlib.sha256((self.payload or "").encode()).hexdigest()[:12]
        return f"{self.kind}:{self.component_id}:{self.at_span or '-'}:{digest}"


@dataclass(frozen=True)
class ProbeBudget:
    """Policy for how much measurement one attribution round may buy."""

    max_probes: int = 16
    max_seeds_per_intervention: int = 5
    min_seeds: int = 3
    max_rollout_equivalents: float = 64.0
    alpha: float = DEFAULT_ALPHA

    def __post_init__(self) -> None:
        if self.min_seeds > self.max_seeds_per_intervention:
            raise ValueError("min_seeds exceeds max_seeds_per_intervention")
        if not 0.0 < self.alpha < 1.0:
            raise ValueError("alpha must be in (0, 1)")


class ProbeResult(_Model):
    """One (intervention, task, seed) counterfactual, measured against a baseline."""

    intervention: Intervention
    task_id: str
    seed: int
    baseline_passed: bool
    probe_passed: bool
    baseline_reward: float
    probe_reward: float
    baseline_trace_id: str = ""
    probe_trace_id: str = ""
    divergence_t: int | None = None
    replayed_fraction: float = 0.0
    cost_rollouts: float = 1.0

    @property
    def flipped(self) -> bool:
        return self.baseline_passed != self.probe_passed


# --------------------------------------------------------------------------
# Failure ontology
# --------------------------------------------------------------------------


class FailureCode(StrEnum):
    """Fixed upper ontology. Per-domain leaf clusters hang underneath these.

    Two levels is what lets flip records from different domains aggregate, so
    this list is deliberately closed. New leaves are discovered; new codes are not.
    """

    TOOL_SCHEMA_AMBIGUOUS = "tool.schema_ambiguous"
    TOOL_WRONG_SELECTION = "tool.wrong_selection"
    TOOL_ARG_MALFORMED = "tool.arg_malformed"
    TOOL_MISSING_CAPABILITY = "tool.missing_capability"
    TOOL_OUTPUT_MISREAD = "tool.output_misread"
    TOOL_ERROR_UNHANDLED = "tool.error_unhandled"

    CONTEXT_NEEDED_FACT_EVICTED = "context.needed_fact_evicted"
    CONTEXT_INSTRUCTION_IGNORED = "context.instruction_ignored"
    CONTEXT_CONFLICTING_RULES = "context.conflicting_rules"
    CONTEXT_OVERFLOW = "context.overflow"
    CONTEXT_STALE_MEMORY = "context.stale_memory"

    PLAN_PREMATURE_FINALIZATION = "plan.premature_finalization"
    PLAN_MISSING_STEP = "plan.missing_step"
    PLAN_WRONG_ORDER = "plan.wrong_order"
    PLAN_LOOP = "plan.loop"
    PLAN_GOAL_DRIFT = "plan.goal_drift"

    CLAIM_UNSUPPORTED = "claim.unsupported"
    CLAIM_CONTRADICTED = "claim.contradicted"
    CLAIM_FABRICATED_REFERENCE = "claim.fabricated_reference"

    DELEGATION_CONTEXT_LOSS = "delegation.context_loss"
    DELEGATION_WRONG_ROUTE = "delegation.wrong_route"
    DELEGATION_RESULT_DROPPED = "delegation.result_dropped"

    POLICY_SAFETY_VIOLATION = "policy.safety_violation"
    POLICY_UNAUTHORIZED_ACTION = "policy.unauthorized_action"
    POLICY_VERIFICATION_SKIPPED = "policy.verification_skipped"

    FORMAT_OUTPUT_SCHEMA = "format.output_schema"
    FORMAT_TRUNCATED = "format.truncated"

    ENV_TRANSIENT_ERROR = "env.transient_error"
    UNKNOWN = "unknown"

    @property
    def family(self) -> str:
        return self.value.partition(".")[0]


def mask_signature(component_ids: Iterable[str]) -> str:
    """Order-independent digest of the components in scope. Part of the cluster key."""
    joined = "\n".join(sorted(set(component_ids)))
    return hashlib.sha256(joined.encode()).hexdigest()[:16]


@dataclass(frozen=True)
class ClusterSignature:
    failing_check: str
    terminal_span_kind: SpanKind
    mask_signature: str

    @property
    def key(self) -> str:
        return f"{self.failing_check}|{self.terminal_span_kind}|{self.mask_signature}"


class FailureCluster(_Model):
    id: str
    code: FailureCode = FailureCode.UNKNOWN
    leaf: str = ""
    signature: ClusterSignature
    task_ids: list[str] = Field(default_factory=list)
    trace_ids: list[str] = Field(default_factory=list)
    mass: dict[str, int] = Field(default_factory=dict)
    feedback_samples: list[str] = Field(default_factory=list)

    @property
    def support(self) -> int:
        """Distinct tasks, not distinct traces. Ten seeds of one task is support 1."""
        return len(set(self.task_ids))

    def clears_consensus(self, minimum: int = MIN_CLUSTER_SUPPORT) -> bool:
        return self.support >= minimum


# --------------------------------------------------------------------------
# Attribution and gradient
# --------------------------------------------------------------------------


class AttributionMethod(StrEnum):
    STRUCTURAL = "structural"
    REFLECTIVE = "reflective"
    CAUSAL = "causal"


class BlameBasis(StrEnum):
    """What separated this component from the rest, which is not the same as the method.

    `method` says which signals ran. This says which one settled the ordering. A
    probe that flipped at the same rate as another probe measured something, but
    it did not decide anything: the free prior did, and a blame the prior chose
    among equal flippers is a guess with a trial count attached. The two are kept
    apart so a headline can be computed over the blames the probe really decided.
    """

    PROBE = "probe"
    TIE_BREAK = "tie_break"
    NO_FLIP = "no_flip"
    UNMEASURED = "unmeasured"


class AttributionEvidence(_Model):
    """Which method actually ran, and the numbers it produced.

    A run on a non-replayable environment must never read as causally attributed,
    so the method is recorded next to the score rather than assumed by the caller.
    """

    method: AttributionMethod
    basis: BlameBasis = BlameBasis.UNMEASURED
    provenance_bytes: int = 0
    sibling_components: list[str] = Field(default_factory=list)
    rationale: str = ""
    confidence: float | None = None
    flip_rate: float | None = None
    ci_low: float | None = None
    ci_high: float | None = None
    n_probes: int = 0
    n_seeds: int = 0

    @model_validator(mode="after")
    def _causal_needs_numbers(self) -> AttributionEvidence:
        if self.method == AttributionMethod.CAUSAL and self.flip_rate is None:
            raise ValueError("causal evidence must carry a measured flip rate")
        return self


class Attribution(_Model):
    cluster_id: str
    component_id: str
    score: float
    rank: int = 0
    evidence: AttributionEvidence


class Gradient(_Model):
    """A finite difference in component space, with the support that earned it."""

    cluster_id: str
    code: FailureCode
    component_id: str
    credit: float
    ci_low: float
    ci_high: float
    support: list[str]
    evidence: AttributionEvidence
    exonerated: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def _consensus(self) -> Gradient:
        if len(set(self.support)) < MIN_CLUSTER_SUPPORT:
            raise ValueError(f"gradient needs >= {MIN_CLUSTER_SUPPORT} distinct supporting tasks")
        if self.ci_low > self.ci_high:
            raise ValueError("ci_low exceeds ci_high")
        return self

    @property
    def significant(self) -> bool:
        return self.ci_low > 0.0


# --------------------------------------------------------------------------
# Ledger records
# --------------------------------------------------------------------------


class FlipProvenance(StrEnum):
    """Where a flip label came from. The three sources are not interchangeable.

    Injection labels are synthetic damage, probe labels are measured
    counterfactuals, trial labels are real accepted or rejected edits. They are
    reported separately because the predictor's calibration differs across them.
    """

    INJECTION = "injection"
    PROBE = "probe"
    TRIAL = "trial"


FlipDirection = Literal["fix", "regression", "none"]


class FlipRecord(_Model):
    id: str
    provenance: FlipProvenance
    component_id: str
    component_kind: ComponentKind
    intervention_kind: InterventionKind
    task_id: str
    split: Split
    harness_ref: str
    seed: int = 0
    before_passed: bool
    after_passed: bool
    before_reward: float = 0.0
    after_reward: float = 0.0
    mass_bytes: int = 0
    failure_code: FailureCode | None = None
    run_id: str = ""
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))

    @property
    def flipped(self) -> bool:
        return self.before_passed != self.after_passed

    @property
    def direction(self) -> FlipDirection:
        if self.before_passed == self.after_passed:
            return "none"
        return "fix" if self.after_passed else "regression"


# --------------------------------------------------------------------------
# Fault injection ground truth
# --------------------------------------------------------------------------


class MutatorKind(StrEnum):
    """Typed damage per component kind. None of these parse code."""

    TRUNCATE_DESCRIPTION = "truncate_description"
    DROP_REQUIRED_SCHEMA_FIELD = "drop_required_schema_field"
    LOOSEN_TYPE_CONSTRAINT = "loosen_type_constraint"
    DELETE_RULE = "delete_rule"
    INVERT_CONFIG_BOOL = "invert_config_bool"
    SHRINK_MEMORY_K = "shrink_memory_k"
    DEGRADE_TOOL_OUTPUT = "degrade_tool_output"
    MISORDER_INSTRUCTIONS = "misorder_instructions"
    STRIP_ERROR_MESSAGE = "strip_error_message"


class InjectedFault(_Model):
    """Ground truth for M1: one component was damaged, and we know which."""

    fault_id: str
    component_id: str
    mutator: MutatorKind
    harness_ref: str = ""
    detail: str = ""
    expected_flips: list[str] = Field(default_factory=list)
