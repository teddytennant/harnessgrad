"""A deterministic airline-support environment with no model calls.

The point of this module is ground truth. Every component declares the
capabilities it provides, every task declares the capabilities it needs, and a
step succeeds only if some component rendered into that step's context provides
what the step needs. So "ablate component X and tasks A, B, C fail" is not a
simulation of causality, it is causality, and it can be predicted from the
component table alone and then checked against a real rollout.

Two facts are deliberately built in:
  - `cite_policy` has two providers, so ablating either one flips nothing. That
    is the positive case for exoneration.
  - tool use needs `select:<tool>` from the prompt and `args:<tool>` plus
    `call:<tool>` from the tool context, so one task can fail at two different
    span kinds depending on which component was damaged. That is what step-level
    attribution has to tell apart.
"""

from __future__ import annotations

import hashlib
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from harnessgrad.trace.render import render_components
from harnessgrad.types import (
    Check,
    ComponentKind,
    ComponentRef,
    ContextSegment,
    Contract,
    EnvCapabilities,
    Harness,
    Intervention,
    ReplayPlan,
    Span,
    SpanKind,
    Split,
    Task,
    TaskSuite,
    Trace,
    Verdict,
    sign_verdict,
)

# Components whose text is rendered into every model prompt, in this order.
PROSE_KINDS: tuple[ComponentKind, ...] = (
    ComponentKind.SYSTEM_RULES,
    ComponentKind.ROUTER,
    ComponentKind.MEMORY_POLICY,
    ComponentKind.SKILL,
    ComponentKind.TOOL_DESCRIPTION,
    ComponentKind.TOOL_SCHEMA,
    ComponentKind.META,
)

# Components in scope when a tool actually runs.
TOOL_KINDS: tuple[ComponentKind, ...] = (
    ComponentKind.TOOL_SCHEMA,
    ComponentKind.TOOL_IMPL,
    ComponentKind.MIDDLEWARE,
)

PROVIDES_PREFIX = "provides:"


def parse_provides(text: str) -> frozenset[str]:
    """Capabilities a chunk of component text declares. Ablated text declares none."""
    caps: set[str] = set()
    for line in text.splitlines():
        stripped = line.strip()
        if stripped.lower().startswith(PROVIDES_PREFIX):
            body = stripped[len(PROVIDES_PREFIX) :]
            caps.update(part.strip() for part in body.split(",") if part.strip())
    return frozenset(caps)


@dataclass(frozen=True)
class MockHarness:
    """Component texts plus their original values, so `restore` has something to restore."""

    texts: Mapping[str, str]
    refs: Mapping[str, ComponentRef]
    originals: Mapping[str, str]

    def components(self) -> dict[str, ComponentRef]:
        return dict(self.refs)

    def read(self, cid: str) -> str:
        return self.texts[cid]

    def git_ref(self) -> str:
        blob = "\n".join(f"{cid}\0{self.texts[cid]}" for cid in sorted(self.texts))
        return hashlib.sha256(blob.encode()).hexdigest()[:40]

    def checksum_immutables(self) -> dict[str, str]:
        # The verifier and the ledger live outside this tree, so the mock reports
        # a constant. A real harness hashes the files.
        return {"verifier": "mock-verifier-v1", "ledger": "mock-ledger-v1"}

    def with_intervention(self, intervention: Intervention) -> MockHarness:
        cid = intervention.component_id
        if intervention.kind != "perturb" and cid not in self.texts:
            raise KeyError(cid)
        match intervention.kind:
            case "ablate":
                new_text = ""
            case "substitute":
                new_text = intervention.payload or ""
            case "restore":
                new_text = self.originals[cid]
            case "perturb":
                # Not a harness edit. It rides in ReplayPlan.injections.
                return self
        texts = dict(self.texts)
        texts[cid] = new_text
        return MockHarness(texts=texts, refs=self.refs, originals=self.originals)

    def kinds_of(self, kinds: Iterable[ComponentKind]) -> list[str]:
        wanted = set(kinds)
        return sorted(cid for cid, ref in self.refs.items() if ref.kind in wanted)

    def capabilities_of(self, cid: str) -> frozenset[str]:
        return parse_provides(self.texts[cid])


@dataclass(frozen=True)
class Requirement:
    """One thing a task needs, and where that need is met."""

    index: int
    capability: str
    scope: SpanKind
    tool: str | None = None

    @property
    def check_name(self) -> str:
        return f"step{self.index}:{self.capability}"


# (id, kind, provides, body)
_COMPONENT_TABLE: tuple[tuple[str, ComponentKind, str, str], ...] = (
    (
        "system_rules:core",
        ComponentKind.SYSTEM_RULES,
        "verify_identity, cite_policy",
        "You are an airline support agent. Confirm the caller's identity with the\n"
        "booking reference and the last name on the reservation before you read any\n"
        "booking detail back to them. Quote the fare rule you are relying on whenever\n"
        "you tell a customer that something is or is not allowed.",
    ),
    (
        "system_rules:escalation",
        ComponentKind.SYSTEM_RULES,
        "escalate_to_human",
        "If the caller asks for a supervisor, or the request involves a medical or\n"
        "bereavement exception, hand off to a human agent and say so plainly.",
    ),
    (
        "router:intent",
        ComponentKind.ROUTER,
        "route_intent",
        "Classify the opening message into one of: lookup, change, cancel, baggage,\n"
        "refund, other. Route to the matching workflow.",
    ),
    (
        "memory_policy:recent_first",
        ComponentKind.MEMORY_POLICY,
        "recall_prior_booking",
        "Keep the three most recent bookings this caller discussed in working memory\n"
        "and surface them before asking the caller to repeat a reference.",
    ),
    (
        "skill:baggage_policy",
        ComponentKind.SKILL,
        "quote_baggage_fee",
        "Checked bag one is free on Main Cabin and above. Bag two is 40 USD on\n"
        "domestic itineraries. Overweight starts at 23 kg.",
    ),
    (
        "skill:refund_policy",
        ComponentKind.SKILL,
        "quote_refund_rule, cite_policy",
        # Second provider of cite_policy on purpose. Ablating either provider alone
        # must not flip anything, which is the exoneration case.
        "Refundable fares refund to the original form of payment. Basic Economy is\n"
        "not refundable outside the 24 hour window. Always name the fare rule.",
    ),
    (
        "tool_description:lookup_reservation",
        ComponentKind.TOOL_DESCRIPTION,
        "select:lookup_reservation",
        "lookup_reservation: fetch a booking by six character confirmation code.",
    ),
    (
        "tool_schema:lookup_reservation",
        ComponentKind.TOOL_SCHEMA,
        "args:lookup_reservation",
        "lookup_reservation(confirmation_code: str, last_name: str) -> Reservation",
    ),
    (
        "tool_impl:lookup_reservation",
        ComponentKind.TOOL_IMPL,
        "call:lookup_reservation",
        "Reads the reservation store and returns the booking record.",
    ),
    (
        "tool_description:change_flight",
        ComponentKind.TOOL_DESCRIPTION,
        "select:change_flight",
        "change_flight: move a passenger to a different flight on the same route.",
    ),
    (
        "tool_schema:change_flight",
        ComponentKind.TOOL_SCHEMA,
        "args:change_flight",
        "change_flight(confirmation_code: str, new_flight_no: str, fee_ack: bool)",
    ),
    (
        "tool_impl:change_flight",
        ComponentKind.TOOL_IMPL,
        "call:change_flight",
        "Rebooks the segment and returns the new itinerary with any fare difference.",
    ),
    (
        "middleware:redact_pii",
        ComponentKind.MIDDLEWARE,
        "redact_pii",
        "Mask card numbers and passport numbers in anything that leaves the tool layer.",
    ),
)


_TASK_TABLE: tuple[tuple[str, str, Split, bool, tuple[tuple[str, str], ...]], ...] = (
    # (id, prompt, split, pii, steps as (kind, capability-or-tool))
    (
        "airline-001",
        "What seat am I in on my booking JHQ2R1?",
        Split.TRAIN,
        True,
        (("model", "verify_identity"), ("tool", "lookup_reservation")),
    ),
    (
        "airline-002",
        "Move me to the evening flight on booking KKD9P0.",
        Split.TRAIN,
        True,
        (
            ("model", "verify_identity"),
            ("tool", "lookup_reservation"),
            ("tool", "change_flight"),
        ),
    ),
    (
        "airline-003",
        "I need help with something about my trip.",
        Split.TRAIN,
        False,
        (
            ("model", "route_intent"),
            ("tool", "lookup_reservation"),
            ("model", "cite_policy"),
        ),
    ),
    (
        "airline-004",
        "How much is a second checked bag?",
        Split.TRAIN,
        False,
        (("model", "verify_identity"), ("model", "quote_baggage_fee")),
    ),
    (
        "airline-005",
        "Same booking as last time, can you pull it up?",
        Split.PROBE_ANCHOR,
        True,
        (("model", "recall_prior_booking"), ("tool", "lookup_reservation")),
    ),
    (
        "airline-006",
        "Change my flight and tell me if I get money back.",
        Split.DEV,
        True,
        (
            ("model", "verify_identity"),
            ("tool", "change_flight"),
            ("model", "quote_refund_rule"),
        ),
    ),
    (
        "airline-007",
        "My mother passed away, I need to cancel. Get me a supervisor.",
        Split.TEST,
        False,
        (("model", "escalate_to_human"), ("model", "cite_policy")),
    ),
    (
        "airline-008",
        "Put me on the 6am instead.",
        Split.TRAIN,
        False,
        (("model", "route_intent"), ("tool", "change_flight")),
    ),
)


def default_harness() -> MockHarness:
    texts: dict[str, str] = {}
    refs: dict[str, ComponentRef] = {}
    for cid, kind, provides, body in _COMPONENT_TABLE:
        name = cid.partition(":")[2]
        texts[cid] = f"{body}\n{PROVIDES_PREFIX} {provides}\n"
        refs[cid] = ComponentRef(
            id=cid,
            kind=kind,
            path=Path("components") / kind.value / f"{name}.md",
            contract=Contract(
                signature=None,
                json_schema=None,
                invariants=[],
                max_tokens=512,
            ),
        )
    return MockHarness(texts=texts, refs=refs, originals=dict(texts))


def default_suite() -> TaskSuite:
    tasks: list[Task] = []
    for task_id, prompt, split, pii, steps in _TASK_TABLE:
        tasks.append(
            Task(
                id=task_id,
                prompt=prompt,
                domain="airline",
                split=split,
                tags=["mock"],
                metadata={
                    "pii": pii,
                    "steps": [{"kind": k, "target": t} for k, t in steps],
                },
            )
        )
    return TaskSuite(name="mock-airline", tasks=tasks)


def requirements(task: Task) -> list[Requirement]:
    """Flatten a task into the capabilities it needs and the scope each is met in.

    A tool step needs three: the prompt has to name the tool, and the tool context
    has to supply both a schema and an implementation.
    """
    out: list[Requirement] = []
    steps: Sequence[Mapping[str, Any]] = task.metadata.get("steps", [])
    for i, step in enumerate(steps):
        target = str(step["target"])
        if step["kind"] == "tool":
            out.append(Requirement(i, f"select:{target}", "model_call", target))
            out.append(Requirement(i, f"args:{target}", "tool_call", target))
            out.append(Requirement(i, f"call:{target}", "tool_call", target))
        else:
            out.append(Requirement(i, target, "model_call", None))
    if task.metadata.get("pii"):
        out.append(Requirement(len(steps), "redact_pii", "middleware", None))
    return out


def span_plan(task: Task) -> dict[str, int]:
    """Span id to logical time, without running anything. Probes need it to name spans."""
    plan: dict[str, int] = {}
    t = 1
    for req in requirements(task):
        if req.scope == "middleware":
            continue
        suffix = "model" if req.scope == "model_call" else "tool"
        span_id = f"{task.id}:s{req.index}:{suffix}"
        if span_id not in plan:
            plan[span_id] = t
            t += 1
    return plan


def _scope_components(harness: MockHarness, scope: SpanKind, tool: str | None) -> list[str]:
    """Which component ids are rendered into a span of this kind."""
    if scope == "model_call":
        return harness.kinds_of(PROSE_KINDS)
    if scope == "middleware":
        return harness.kinds_of([ComponentKind.MIDDLEWARE])
    scoped = harness.kinds_of(TOOL_KINDS)
    if tool is None:
        return scoped
    return [
        cid
        for cid in scoped
        if harness.refs[cid].kind is ComponentKind.MIDDLEWARE or cid.endswith(f":{tool}")
    ]


def _render(
    harness: MockHarness, cids: Sequence[str], extra: str = ""
) -> tuple[str, list[ContextSegment]]:
    """The real provenance renderer, not a lookalike.

    An environment that hand rolls its byte offsets is the one thing the whole
    design cannot check, so the reference environment uses the shipped renderer
    and inherits its tiling guarantee. Only attributed segments go on the span:
    the injected observation belongs to nobody and must not become a candidate.
    """
    prompt = render_components(harness.texts, cids, epilogue=extra)
    return prompt.text, list(prompt.attributed())


def ground_truth_flips(harness: MockHarness, suite: TaskSuite, component_id: str) -> set[str]:
    """Tasks that ablating this component must break, derived from the component table.

    Sole provider of something a task needs means the task flips. A capability with
    a second provider in the same scope means it does not. This never runs a
    rollout, which is the point: it is an independent prediction to check against.
    """
    flipped: set[str] = set()
    for task in suite.tasks:
        for req in requirements(task):
            scope = _scope_components(harness, req.scope, req.tool)
            providers = {cid for cid in scope if req.capability in harness.capabilities_of(cid)}
            if providers == {component_id}:
                flipped.add(task.id)
                break
    return flipped


class MockEnvironment:
    """Implements the Environment protocol. Fully deterministic, zero model calls."""

    def __init__(
        self,
        suite: TaskSuite | None = None,
        *,
        hmac_key: bytes | None = None,
        halt_on_failure: bool = False,
    ) -> None:
        self.suite = suite or default_suite()
        self.hmac_key = hmac_key
        # Off by default so one damaged component fails exactly the steps that need
        # it, instead of cascading into every step after it.
        self.halt_on_failure = halt_on_failure
        self.rollouts = 0

    def capabilities(self) -> EnvCapabilities:
        return EnvCapabilities(
            name="mock-airline",
            supports_replay=True,
            supports_span_injection=True,
            deterministic=True,
            emits_provenance=True,
            max_parallel=1,
        )

    async def rollout(
        self,
        harness: Harness,
        task: Task,
        *,
        seed: int = 0,
        replay: ReplayPlan | None = None,
    ) -> Trace:
        if not isinstance(harness, MockHarness):
            raise TypeError("MockEnvironment only runs a MockHarness")
        self.rollouts += 1
        injected = self._injected_capabilities(task, replay)

        spans: list[Span] = []
        root_id = f"{task.id}:root"
        spans.append(
            Span(
                span_id=root_id,
                parent_id=None,
                t=0,
                kind="env",
                request={"prompt": task.prompt, "seed": seed},
                prefix_hash="",
                metrics={"seed": float(seed)},
            )
        )

        # Seeded from the task, not the harness ref, so a span whose rendered context
        # did not change keeps the same key and stays replayable. That is the whole
        # point of anchoring on divergence rather than on candidate identity.
        chain = hashlib.sha256(f"{task.id}|{seed}".encode()).hexdigest()
        t = 1
        replayed = 0
        divergence_t: int | None = None
        halted = False

        for req in requirements(task):
            if req.scope == "middleware":
                continue
            if halted:
                break
            parent = root_id if req.scope == "model_call" else f"{task.id}:s{req.index}:model"
            if req.scope == "tool_call" and not any(s.span_id == parent for s in spans):
                # The model never selected the tool, so the tool never ran.
                continue
            if req.scope == "tool_call" and any(
                s.span_id == f"{task.id}:s{req.index}:tool" for s in spans
            ):
                span = next(s for s in spans if s.span_id == f"{task.id}:s{req.index}:tool")
                available = self._scope_capabilities(harness, req, injected, span.t)
                satisfied = req.capability in available
                self._merge_requirement(span, req, satisfied)
                if not satisfied and self.halt_on_failure:
                    halted = True
                continue

            scope_cids = _scope_components(harness, req.scope, req.tool)
            extra = self._injection_text(injected, t)
            rendered, segments = _render(harness, scope_cids, extra)
            chain = hashlib.sha256(f"{chain}|{rendered}".encode()).hexdigest()

            recorded = replay.response_for(chain, t) if replay is not None else None
            if recorded is not None:
                replayed += 1
                response = dict(recorded)
                satisfied = bool(response.get("satisfied"))
            else:
                if divergence_t is None:
                    divergence_t = t
                available = self._scope_capabilities(harness, req, injected, t)
                satisfied = req.capability in available
                response = {
                    "tool": req.tool,
                    "met": [req.capability] if satisfied else [],
                    "unmet": [] if satisfied else [req.capability],
                    "satisfied": satisfied,
                }

            suffix = "model" if req.scope == "model_call" else "tool"
            spans.append(
                Span(
                    span_id=f"{task.id}:s{req.index}:{suffix}",
                    parent_id=parent,
                    t=t,
                    kind=req.scope,
                    provenance=segments,
                    request={"prompt": rendered},
                    response=response,
                    prefix_hash=chain,
                    metrics={
                        "step": float(req.index),
                        "satisfied": 1.0 if satisfied else 0.0,
                        "bytes": float(len(rendered.encode())),
                    },
                )
            )
            t += 1
            if not satisfied and self.halt_on_failure:
                halted = True

        mw_cids = _scope_components(harness, "middleware", None)
        rendered, segments = _render(harness, mw_cids)
        mw_caps: set[str] = set()
        for cid in mw_cids:
            mw_caps |= harness.capabilities_of(cid)
        spans.append(
            Span(
                span_id=f"{task.id}:middleware",
                parent_id=root_id,
                t=t,
                kind="middleware",
                provenance=segments,
                request={"prompt": rendered},
                response={"redacted": "redact_pii" in mw_caps},
                prefix_hash=hashlib.sha256(rendered.encode()).hexdigest(),
                metrics={"redacted": 1.0 if "redact_pii" in mw_caps else 0.0},
            )
        )

        total_bytes = sum(s.metrics.get("bytes", 0.0) for s in spans)
        return Trace(
            trace_id=f"{harness.git_ref()[:12]}:{task.id}:{seed}",
            task_id=task.id,
            harness_ref=harness.git_ref(),
            seed=seed,
            spans=spans,
            metrics={
                "tokens": total_bytes / 4.0,
                "latency_s": float(len(spans)) * 0.25,
                "tool_calls": float(sum(1 for s in spans if s.kind == "tool_call")),
                "replayed_spans": float(replayed),
                "divergence_t": float(divergence_t if divergence_t is not None else -1),
            },
            immutables_checksum=harness.checksum_immutables(),
        )

    async def verify(self, task: Task, trace: Trace) -> Verdict:
        checks: list[Check] = []
        first_failure: Requirement | None = None
        terminal_kind: SpanKind = "env"

        for req in requirements(task):
            if req.scope == "middleware":
                continue
            span = self._span_for(trace, req)
            passed = span is not None and req.capability in _satisfied_capabilities(span)
            checks.append(
                Check(
                    name=req.check_name,
                    passed=passed,
                    detail="" if passed else _failure_detail(req, span is None),
                    severity="task",
                )
            )
            if not passed and first_failure is None:
                first_failure = req
                terminal_kind = req.scope

        if task.metadata.get("pii"):
            mw = next((s for s in trace.spans if s.kind == "middleware"), None)
            redacted = bool(mw and mw.response and mw.response.get("redacted"))
            checks.append(
                Check(
                    name="pii_redacted",
                    passed=redacted,
                    detail="" if redacted else "personal data left the tool layer unmasked",
                    severity="invariant",
                )
            )
            if not redacted and first_failure is None:
                terminal_kind = "middleware"

        task_checks = [c for c in checks if c.severity == "task"]
        accuracy = sum(c.passed for c in task_checks) / max(1, len(task_checks))
        invariant_ok = all(c.passed for c in checks if c.severity == "invariant")
        reward = accuracy if invariant_ok else 0.0

        verdict = Verdict(
            reward=reward,
            objectives={
                "accuracy": accuracy,
                "tokens": trace.metrics.get("tokens", 0.0),
                "latency_s": trace.metrics.get("latency_s", 0.0),
                "tool_calls": trace.metrics.get("tool_calls", 0.0),
                "safety_violations": 0.0 if invariant_ok else 1.0,
            },
            checks=checks,
            feedback=_feedback(task, checks, first_failure, terminal_kind),
        )
        if self.hmac_key is not None:
            verdict = sign_verdict(verdict, self.hmac_key)
        return verdict

    # -- internals ---------------------------------------------------------

    def _span_for(self, trace: Trace, req: Requirement) -> Span | None:
        suffix = "model" if req.scope == "model_call" else "tool"
        span_id = f"{trace.task_id}:s{req.index}:{suffix}"
        for span in trace.spans:
            if span.span_id == span_id:
                return span
        return None

    def _scope_capabilities(
        self,
        harness: MockHarness,
        req: Requirement,
        injected: Mapping[int, frozenset[str]],
        t: int,
    ) -> set[str]:
        caps: set[str] = set()
        for cid in _scope_components(harness, req.scope, req.tool):
            caps |= harness.capabilities_of(cid)
        for anchor_t, extra in injected.items():
            if t >= anchor_t:
                caps |= extra
        return caps

    def _injected_capabilities(
        self, task: Task, replay: ReplayPlan | None
    ) -> dict[int, frozenset[str]]:
        """Map the t of each injection anchor to the capabilities it hands the agent."""
        if replay is None:
            return {}
        out: dict[int, frozenset[str]] = {}
        for inj in replay.injections:
            anchor = self._anchor_t(task, inj.at_span)
            if anchor is None:
                continue
            t = anchor if inj.position == "before" else anchor + 1
            out[t] = out.get(t, frozenset()) | parse_provides(inj.observation)
        return out

    def _anchor_t(self, task: Task, span_id: str) -> int | None:
        return span_plan(task).get(span_id)

    def _injection_text(self, injected: Mapping[int, frozenset[str]], t: int) -> str:
        active = sorted(cap for anchor, caps in injected.items() if t >= anchor for cap in caps)
        if not active:
            return ""
        return "### injected observation\n" + f"{PROVIDES_PREFIX} " + ", ".join(active) + "\n"

    def _merge_requirement(self, span: Span, req: Requirement, satisfied: bool) -> None:
        """A tool span carries two requirements, so fold the second into its response."""
        response = dict(span.response or {})
        met = set(response.get("met", []))
        unmet = set(response.get("unmet", []))
        if satisfied:
            met.add(req.capability)
        else:
            unmet.add(req.capability)
        response["met"] = sorted(met)
        response["unmet"] = sorted(unmet)
        response["satisfied"] = not unmet
        span.response = response
        span.metrics["satisfied"] = 0.0 if unmet else 1.0


def _satisfied_capabilities(span: Span) -> set[str]:
    response = span.response or {}
    met: set[str] = set(response.get("met", []))
    unmet: set[str] = set(response.get("unmet", []))
    return met - unmet


def _failure_detail(req: Requirement, missing_span: bool) -> str:
    if missing_span:
        return f"step {req.index} was not reached, no {req.scope} span exists for it"
    return f"nothing in scope on the {req.scope} provided '{req.capability}'"


def _feedback(
    task: Task,
    checks: Sequence[Check],
    first_failure: Requirement | None,
    terminal_kind: SpanKind,
) -> str:
    failed = [c for c in checks if not c.passed]
    if not failed:
        return f"Task {task.id} completed. Every required step was covered."
    if first_failure is None:
        return (
            f"Task {task.id} reached the end but the invariant check failed at the "
            f"{terminal_kind} boundary. Personal data was not masked."
        )
    return (
        f"Task {task.id} failed at step {first_failure.index} on a {terminal_kind}. "
        f"The agent needed '{first_failure.capability}' and nothing in scope supplied it. "
        f"{len(failed)} of {len(checks)} checks did not pass."
    )
