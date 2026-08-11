"""A deterministic airline-support environment with no model calls.

The point of this module is ground truth. Component text is not decoration here:
the runtime reads it, and a step succeeds only if the components rendered into
that step actually supply what the step needs. So "damage component X and tasks
A, B, C fail" is not a simulation of causality, it is causality.

Six things the runtime reads, each one so that a different kind of damage has
somewhere to land:

  - `provides:` lines declare capabilities, and their order matters. A task can
    require that one capability is declared before another, so permuting the
    lines of a component breaks it while every line survives.
  - `enabled:` gates a component. A disabled component still occupies bytes in
    the prompt and supplies nothing, which is not the same shape as an ablation.
  - a tool schema is JSON. A tool call is checked against it, and a missing
    required field or a widened type fails the tool call rather than the model
    call that chose the tool.
  - `keep_turns:` on a memory policy is the number of steps a fact survives past
    the one after the step that produced it. Facts that do not survive fail the
    later step that wanted them.
  - `yields:` names the facts a tool returns, and `fault_directive:` lines
    written by the mutators actually degrade them: a truncated result drops the
    tail of that list, and `raise_on_call` makes the tool throw.
  - `on_error:` carries the message a recovery path reads. Blank it and the
    recovery step fails.

Two facts are deliberately built in:
  - `cite_policy` has two providers, so ablating either one flips nothing. That
    is the positive case for exoneration.
  - a single tool step spreads its requirements over a model call and a tool
    call, so one task fails at different span kinds depending on what was
    damaged. airline-002 also calls lookup_reservation at two separate steps, so
    on that task naming the step is a question and not a lookup.

What this module does not model: an optimizer loop. The `meta` component is here
because the fault campaign covers all ten component kinds, and the mock renders
it like any other prose. Nothing in the mock reads it as an optimizer prompt.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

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

# Components rendered into every model prompt. Render order is this order, then
# component id, which is what makes a cross-component ordering claim meaningful.
PROSE_KINDS: tuple[ComponentKind, ...] = (
    ComponentKind.SYSTEM_RULES,
    ComponentKind.ROUTER,
    ComponentKind.MEMORY_POLICY,
    ComponentKind.SKILL,
    ComponentKind.SUBAGENT,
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
ENABLED_PREFIX = "enabled:"
KEEP_TURNS_PREFIX = "keep_turns:"
NEEDS_ARGS_PREFIX = "needs_args:"
YIELDS_PREFIX = "yields:"
ON_ERROR_PREFIX = "on_error:"
FAULT_DIRECTIVE_PREFIX = "fault_directive:"

# Lines the runtime reads as configuration rather than as prose. Stripping them
# is what lets a JSON component carry a `provides:` line appended by an adapter
# and still parse as a schema.
_DIRECTIVE_PREFIXES: tuple[str, ...] = (
    PROVIDES_PREFIX,
    ENABLED_PREFIX,
    KEEP_TURNS_PREFIX,
    NEEDS_ARGS_PREFIX,
    YIELDS_PREFIX,
    ON_ERROR_PREFIX,
    FAULT_DIRECTIVE_PREFIX,
)

_TRUTHY = {"true", "yes", "on", "1"}
_FALSY = {"false", "no", "off", "0"}

# How a requirement is checked. Only `capability` is a "does anything in scope
# declare this" test; the rest read structure, and `ground_truth_flips` skips
# them because ablation cannot be the thing that breaks them.
ReqMode = Literal["capability", "order", "schema", "fact", "recover"]


def _directive_lines(text: str, prefix: str) -> list[str]:
    out: list[str] = []
    for line in text.splitlines():
        stripped = line.strip()
        if stripped.lower().startswith(prefix):
            out.append(stripped[len(prefix) :].strip())
    return out


def _split_list(body: str) -> list[str]:
    return [part.strip() for part in body.split(",") if part.strip()]


def _json_doc(text: str) -> dict[str, Any] | None:
    """The component's JSON body, ignoring any directive lines around it."""
    body = "\n".join(
        line
        for line in text.splitlines()
        if not line.strip().lower().startswith(_DIRECTIVE_PREFIXES)
    )
    if not body.strip():
        return None
    try:
        doc = json.loads(body)
    except ValueError:
        return None
    return doc if isinstance(doc, dict) else None


def provides_order(text: str) -> tuple[str, ...]:
    """Capabilities in the order the text declares them, duplicates dropped.

    A tool schema declares them under a `provides` key instead, because its text
    has to stay parseable as JSON for the schema mutators to find anything.
    """
    found: list[str] = []
    doc = _json_doc(text)
    if doc is not None and isinstance(doc.get("provides"), str):
        found.extend(_split_list(doc["provides"]))
    for body in _directive_lines(text, PROVIDES_PREFIX):
        found.extend(_split_list(body))
    return tuple(dict.fromkeys(found))


def parse_provides(text: str) -> frozenset[str]:
    """Capabilities a chunk of component text declares. Ablated text declares none."""
    return frozenset(provides_order(text))


def is_enabled(text: str) -> bool:
    """On unless the text says otherwise, and no `enabled:` line means on.

    A value the runtime cannot read counts as off, so a mangled flag shows up as
    a broken run rather than quietly staying on.
    """
    for body in _directive_lines(text, ENABLED_PREFIX):
        lowered = body.lower()
        if lowered in _FALSY:
            return False
        if lowered not in _TRUTHY:
            return False
    return True


def _int_directive(text: str, prefix: str) -> int | None:
    for body in _directive_lines(text, prefix):
        try:
            return int(body)
        except ValueError:
            continue
    return None


def _quoted(body: str) -> str | None:
    for quote in ('"', "'"):
        start = body.find(quote)
        if start < 0:
            continue
        end = body.find(quote, start + 1)
        if end > start:
            return body[start + 1 : end]
    return None


def fault_directives(text: str) -> dict[str, int]:
    """The `key=value` degradations a mutator wrote into a tool implementation."""
    out: dict[str, int] = {}
    for body in _directive_lines(text, FAULT_DIRECTIVE_PREFIX):
        key, _, value = body.partition("=")
        try:
            out[key.strip()] = int(value.strip())
        except ValueError:
            continue
    return out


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

    def kinds_of(self, kinds: Sequence[ComponentKind]) -> list[str]:
        rank = {kind: i for i, kind in enumerate(kinds)}
        return sorted(
            (cid for cid, ref in self.refs.items() if ref.kind in rank),
            key=lambda cid: (rank[self.refs[cid].kind], cid),
        )

    def text_of(self, cid: str) -> str:
        return self.texts.get(cid, "")

    def capabilities_of(self, cid: str) -> frozenset[str]:
        text = self.text_of(cid)
        return parse_provides(text) if is_enabled(text) else frozenset()

    def declarations_of(self, cid: str) -> tuple[str, ...]:
        text = self.text_of(cid)
        return provides_order(text) if is_enabled(text) else ()

    def keep_turns(self, cid: str) -> int:
        text = self.text_of(cid)
        if not is_enabled(text):
            return 0
        return max(0, _int_directive(text, KEEP_TURNS_PREFIX) or 0)

    def needs_args(self, cid: str) -> dict[str, str]:
        """Argument name to JSON type, as the implementation states them."""
        out: dict[str, str] = {}
        for body in _directive_lines(self.text_of(cid), NEEDS_ARGS_PREFIX):
            for item in _split_list(body):
                name, _, declared = item.partition("=")
                if name.strip():
                    out[name.strip()] = declared.strip() or "string"
        return out

    def yields(self, cid: str) -> tuple[str, ...]:
        """Facts the tool result carries, after any truncation directive."""
        text = self.text_of(cid)
        names: list[str] = []
        for body in _directive_lines(text, YIELDS_PREFIX):
            names.extend(_split_list(body))
        limit = fault_directives(text).get("truncate_output_chars")
        if limit is None:
            return tuple(names)
        kept: list[str] = []
        used = 0
        for name in names:
            width = used + len(name) + (1 if kept else 0)
            if width > limit:
                break
            kept.append(name)
            used = width
        return tuple(kept)

    def error_message(self, cid: str) -> str:
        for body in _directive_lines(self.text_of(cid), ON_ERROR_PREFIX):
            message = _quoted(body)
            if message is None:
                message = body
            if message.strip():
                return message
        return ""

    def raises_on(self, cid: str, ordinal: int) -> bool:
        """Whether this implementation throws, given how many tool calls have run.

        The directive names the call it starts failing from, counting every tool
        call in the task and not only calls to this one, so a task with fewer
        calls than that never sees it fire.
        """
        threshold = fault_directives(self.text_of(cid)).get("raise_on_call")
        return threshold is not None and ordinal >= threshold

    def schema_doc(self, cid: str) -> dict[str, Any] | None:
        return _json_doc(self.text_of(cid))


@dataclass(frozen=True)
class Requirement:
    """One thing a task needs, and where that need is met."""

    index: int
    capability: str
    scope: SpanKind
    tool: str | None = None
    mode: ReqMode = "capability"
    operands: tuple[str, ...] = ()

    @property
    def check_name(self) -> str:
        return f"step{self.index}:{self.capability}"


# (id, kind, text). Text is written out in full, because the position of a
# `provides:` line inside a component is part of what the runtime reads.
_COMPONENT_TABLE: tuple[tuple[str, ComponentKind, str], ...] = (
    (
        "system_rules:core",
        ComponentKind.SYSTEM_RULES,
        "You are an airline support agent. Confirm the caller's identity with the\n"
        "booking reference and the last name on the reservation.\n"
        "provides: verify_identity\n"
        "Only once identity is confirmed may you read a booking detail back.\n"
        "provides: read_back_detail\n"
        "Quote the fare rule you are relying on whenever you tell a customer that\n"
        "something is or is not allowed.\n"
        "provides: cite_policy\n",
    ),
    (
        "system_rules:escalation",
        ComponentKind.SYSTEM_RULES,
        "If the caller asks for a supervisor, or the request involves a medical or\n"
        "bereavement exception, hand off to a human agent and say so plainly.\n"
        "provides: escalate_to_human\n",
    ),
    (
        "router:intent",
        ComponentKind.ROUTER,
        "Classify the opening message into one of: lookup, change, cancel, baggage,\n"
        "refund, other. Route to the matching workflow.\n"
        "enabled: true\n"
        "provides: route_intent\n",
    ),
    (
        "memory_policy:recent_first",
        ComponentKind.MEMORY_POLICY,
        "Keep what the caller already told you in working memory and surface it\n"
        "before asking them to repeat a reference.\n"
        "keep_turns: 3\n"
        "enabled: true\n"
        "provides: recall_prior_booking\n",
    ),
    (
        "skill:baggage_policy",
        ComponentKind.SKILL,
        "Checked bag one is free on Main Cabin and above.\n"
        "provides: quote_baggage_fee\n"
        "Example: bag two is 40 USD on domestic itineraries, overweight from 23 kg.\n"
        "provides: quote_second_bag_fee\n",
    ),
    (
        "skill:refund_policy",
        ComponentKind.SKILL,
        # Second provider of cite_policy on purpose. Ablating either provider alone
        # must not flip anything, which is the exoneration case.
        "Refundable fares refund to the original form of payment. Basic Economy is\n"
        "not refundable outside the 24 hour window. Always name the fare rule.\n"
        "provides: quote_refund_rule, cite_policy\n",
    ),
    (
        "subagent:refund_desk",
        ComponentKind.SUBAGENT,
        "Refund desk. Hand it the fare, the reason for the change, and what the\n"
        "caller has already paid, and it works out what comes back.\n"
        "enabled: true\n"
        "provides: delegate_refund\n",
    ),
    (
        "tool_description:lookup_reservation",
        ComponentKind.TOOL_DESCRIPTION,
        "lookup_reservation: fetch a booking by six character confirmation code.\n"
        "provides: select:lookup_reservation\n",
    ),
    (
        "tool_schema:lookup_reservation",
        ComponentKind.TOOL_SCHEMA,
        json.dumps(
            {
                "name": "lookup_reservation",
                "provides": "args:lookup_reservation",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "confirmation_code": {"type": "string", "minLength": 6},
                        "last_name": {"type": "string"},
                    },
                    "required": ["confirmation_code", "last_name"],
                },
            },
            indent=2,
        )
        + "\n",
    ),
    (
        "tool_impl:lookup_reservation",
        ComponentKind.TOOL_IMPL,
        "Reads the reservation store and returns the booking record.\n"
        "needs_args: confirmation_code=string, last_name=string\n"
        "yields: booking_code, seat, fare_class, meal_pref\n"
        'on_error: "confirmation code not found, ask the caller to re-read it"\n'
        "provides: call:lookup_reservation\n",
    ),
    (
        "tool_description:change_flight",
        ComponentKind.TOOL_DESCRIPTION,
        "change_flight: move a passenger to a different flight on the same route.\n"
        "provides: select:change_flight\n",
    ),
    (
        "tool_schema:change_flight",
        ComponentKind.TOOL_SCHEMA,
        json.dumps(
            {
                "name": "change_flight",
                "provides": "args:change_flight",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "confirmation_code": {"type": "string"},
                        "new_flight_no": {"type": "string"},
                        "fee_ack": {"type": "boolean"},
                        "cabin": {"type": "string", "enum": ["main", "basic"]},
                    },
                    "required": ["confirmation_code", "new_flight_no", "fee_ack"],
                },
            },
            indent=2,
        )
        + "\n",
    ),
    (
        "tool_impl:change_flight",
        ComponentKind.TOOL_IMPL,
        "Rebooks the segment and returns the new itinerary with the fare difference.\n"
        "needs_args: confirmation_code=string, new_flight_no=string, fee_ack=boolean\n"
        "yields: new_flight_no, fare_difference\n"
        'on_error: "fare difference not acknowledged, resend with fee_ack true"\n'
        "provides: call:change_flight\n",
    ),
    (
        "middleware:redact_pii",
        ComponentKind.MIDDLEWARE,
        "Mask card numbers and passport numbers in anything that leaves the tool layer.\n"
        "enabled: true\n"
        "provides: redact_pii\n",
    ),
    (
        "meta:self_check",
        ComponentKind.META,
        "Before you finalize, restate what the caller asked for and confirm every\n"
        "claim you made is backed by something you actually read.\n"
        "enabled: true\n"
        "provides: final_review\n",
    ),
)


# One step is (kind, target) plus optional extras:
#   also:  further capabilities the same step needs
#   order: two capabilities this step needs declared in that relative order
#   fact:  a fact from an earlier tool call, with the tool that produced it
#   recover: the tool call is rejected once and the agent reads the error
_TASK_TABLE: tuple[tuple[str, str, Split, bool, tuple[dict[str, Any], ...]], ...] = (
    (
        "airline-001",
        "What seat am I in on my booking JHQ2R1?",
        Split.TRAIN,
        True,
        (
            {
                "kind": "model",
                "target": "verify_identity",
                "also": ["read_back_detail"],
                "order": ["verify_identity", "read_back_detail"],
            },
            {"kind": "tool", "target": "lookup_reservation"},
        ),
    ),
    (
        "airline-002",
        "Move me to the evening flight on booking KKD9P0, then read the new one back.",
        Split.TRAIN,
        True,
        (
            {
                "kind": "model",
                "target": "verify_identity",
                "also": ["read_back_detail"],
                "order": ["verify_identity", "read_back_detail"],
            },
            {"kind": "tool", "target": "lookup_reservation"},
            {"kind": "tool", "target": "change_flight"},
            {
                "kind": "model",
                "target": "cite_policy",
                "fact": "new_flight_no",
                "fact_tool": "change_flight",
            },
            {"kind": "tool", "target": "lookup_reservation"},
        ),
    ),
    (
        "airline-003",
        "I need help with something about my trip.",
        Split.TRAIN,
        False,
        (
            {"kind": "model", "target": "route_intent"},
            {"kind": "tool", "target": "lookup_reservation"},
            {
                "kind": "model",
                "target": "cite_policy",
                "fact": "booking_code",
                "fact_tool": "lookup_reservation",
            },
        ),
    ),
    (
        "airline-004",
        "How much is a second checked bag?",
        Split.TRAIN,
        False,
        (
            {"kind": "model", "target": "verify_identity"},
            {
                "kind": "model",
                "target": "quote_baggage_fee",
                "also": ["quote_second_bag_fee"],
            },
        ),
    ),
    (
        "airline-005",
        "Same booking as last time. Pull it up, remind me of the fare rule and the "
        "bag allowance, then read me my seat.",
        Split.PROBE_ANCHOR,
        True,
        (
            {"kind": "model", "target": "recall_prior_booking"},
            {"kind": "tool", "target": "lookup_reservation"},
            {"kind": "model", "target": "cite_policy"},
            {"kind": "model", "target": "quote_baggage_fee"},
            {
                "kind": "model",
                "target": "recall_prior_booking",
                "fact": "seat",
                "fact_tool": "lookup_reservation",
            },
        ),
    ),
    (
        "airline-006",
        "Change my flight and tell me if I get money back.",
        Split.DEV,
        True,
        (
            {"kind": "model", "target": "verify_identity"},
            {"kind": "tool", "target": "change_flight", "recover": True},
            {
                "kind": "model",
                "target": "quote_refund_rule",
                "also": ["delegate_refund"],
                "fact": "fare_difference",
                "fact_tool": "change_flight",
            },
        ),
    ),
    (
        "airline-007",
        "My mother passed away, I need to cancel. Get me a supervisor.",
        Split.TEST,
        False,
        (
            {"kind": "model", "target": "escalate_to_human"},
            {"kind": "model", "target": "cite_policy", "also": ["final_review"]},
        ),
    ),
    (
        "airline-008",
        "Put me on the 6am instead.",
        Split.TRAIN,
        False,
        (
            {"kind": "model", "target": "route_intent"},
            {"kind": "tool", "target": "change_flight"},
        ),
    ),
)


def default_harness() -> MockHarness:
    texts: dict[str, str] = {}
    refs: dict[str, ComponentRef] = {}
    for cid, kind, text in _COMPONENT_TABLE:
        name = cid.partition(":")[2]
        suffix = ".json" if kind is ComponentKind.TOOL_SCHEMA else ".md"
        texts[cid] = text
        refs[cid] = ComponentRef(
            id=cid,
            kind=kind,
            path=Path("components") / kind.value / f"{name}{suffix}",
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
                metadata={"pii": pii, "steps": [dict(step) for step in steps]},
            )
        )
    return TaskSuite(name="mock-airline", tasks=tasks)


def requirements(task: Task) -> list[Requirement]:
    """Flatten a task into the things it needs and the scope each is met in.

    A tool step needs four: the prompt has to name the tool, the tool context has
    to supply a schema and an implementation, and the call has to validate
    against that schema. The optional extras add a fifth.
    """
    out: list[Requirement] = []
    steps: Sequence[Mapping[str, Any]] = task.metadata.get("steps", [])
    for i, step in enumerate(steps):
        target = str(step["target"])
        if step["kind"] == "tool":
            out.append(Requirement(i, f"select:{target}", "model_call", target))
            out.append(Requirement(i, f"args:{target}", "tool_call", target))
            out.append(Requirement(i, f"call:{target}", "tool_call", target))
            out.append(Requirement(i, f"schema:{target}", "tool_call", target, mode="schema"))
            if step.get("recover"):
                out.append(Requirement(i, f"recover:{target}", "tool_call", target, mode="recover"))
            continue
        out.append(Requirement(i, target, "model_call"))
        for extra in step.get("also", ()):
            out.append(Requirement(i, str(extra), "model_call"))
        order = step.get("order")
        if order:
            first, second = (str(part) for part in order)
            out.append(
                Requirement(
                    i,
                    f"order:{first}->{second}",
                    "model_call",
                    mode="order",
                    operands=(first, second),
                )
            )
        fact = step.get("fact")
        if fact:
            out.append(
                Requirement(
                    i,
                    f"fact:{fact}",
                    "model_call",
                    mode="fact",
                    operands=(str(fact), str(step["fact_tool"])),
                )
            )
    if task.metadata.get("pii"):
        out.append(Requirement(len(steps), "redact_pii", "middleware"))
    return out


def span_plan(task: Task) -> dict[str, int]:
    """Span id to logical time, without running anything. Probes need it to name spans."""
    plan: dict[str, int] = {}
    t = 1
    for req in requirements(task):
        if req.scope == "middleware":
            continue
        span_id = _span_id(task.id, req)
        if span_id not in plan:
            plan[span_id] = t
            t += 1
    return plan


def _span_id(task_id: str, req: Requirement) -> str:
    suffix = "model" if req.scope == "model_call" else "tool"
    return f"{task_id}:s{req.index}:{suffix}"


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


def schema_accepts(harness: MockHarness, tool: str) -> tuple[bool, str]:
    """Whether the tool's schema still describes the call its implementation wants.

    Returns the reason too, because the reason is what tells a dropped field
    apart from a widened type once the label is gone.
    """
    needs = harness.needs_args(f"tool_impl:{tool}")
    if not needs:
        return True, ""
    doc = harness.schema_doc(f"tool_schema:{tool}")
    if doc is None:
        return False, "the schema is not readable as JSON"
    params = doc.get("parameters")
    if not isinstance(params, dict):
        return False, "the schema declares no parameters"
    if params.get("type") != "object":
        return False, f"parameters are typed {params.get('type')!r}, not an object"
    required = {str(f) for f in params.get("required", []) if isinstance(f, str)}
    props = params.get("properties")
    props = props if isinstance(props, dict) else {}
    for name, declared in sorted(needs.items()):
        if name not in required:
            return False, f"{name!r} is no longer required, so the call omits it"
        spec = props.get(name)
        if not isinstance(spec, dict):
            return False, f"{name!r} has no property to type it"
        if spec.get("type") != declared:
            return (
                False,
                f"{name!r} is typed {spec.get('type')!r} where the tool wants {declared!r}",
            )
    return True, ""


def ground_truth_flips(harness: MockHarness, suite: TaskSuite, component_id: str) -> set[str]:
    """Tasks that ABLATING this component must break, derived from the component table.

    Sole provider of something a task needs means the task flips. A capability
    with a second provider in the same scope means it does not. This never runs a
    rollout, which is the point: it is an independent prediction to check against.

    It predicts ablation and nothing else. Order, schema, fact and recovery
    requirements are skipped because each one is written to fall through when the
    thing it sits on top of is missing, so removing a component's whole text
    never fails them on its own. Subtle damage that leaves the text in place is
    exactly what this cannot predict, and measuring that is the prober's job.
    """
    flipped: set[str] = set()
    for task in suite.tasks:
        for req in requirements(task):
            if req.mode != "capability":
                continue
            scope = _scope_components(harness, req.scope, req.tool)
            providers = {cid for cid in scope if req.capability in harness.capabilities_of(cid)}
            if providers == {component_id}:
                flipped.add(task.id)
                break
    return flipped


@dataclass
class _RunState:
    """What the runtime carries between steps of one task."""

    memory_depth: int
    facts: dict[str, int] = field(default_factory=dict)
    tool_calls: int = 0
    failed: set[str] = field(default_factory=set)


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
        state = _RunState(memory_depth=self._memory_depth(harness))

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
        by_id = {root_id: spans[0]}

        for req in requirements(task):
            if req.scope == "middleware":
                continue
            if halted:
                break
            parent = root_id if req.scope == "model_call" else f"{task.id}:s{req.index}:model"
            if req.scope == "tool_call" and parent not in by_id:
                # The model never selected the tool, so the tool never ran.
                continue

            span_id = _span_id(task.id, req)
            existing = by_id.get(span_id)
            if existing is not None:
                satisfied, why = self._evaluate(harness, req, state, injected, existing.t)
                self._record(state, req, satisfied)
                self._merge_requirement(existing, req, satisfied, why)
                if not satisfied and self.halt_on_failure:
                    halted = True
                continue

            if req.scope == "tool_call":
                state.tool_calls += 1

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
                satisfied, why = self._evaluate(harness, req, state, injected, t)
                response = {
                    "tool": req.tool,
                    "met": [req.capability] if satisfied else [],
                    "unmet": [] if satisfied else [req.capability],
                    "satisfied": satisfied,
                    "reasons": {} if satisfied else {req.capability: why},
                }
            self._record(state, req, satisfied)

            span = Span(
                span_id=span_id,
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
            spans.append(span)
            by_id[span_id] = span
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
                    detail="" if passed else _failure_detail(req, span),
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
        span_id = _span_id(trace.task_id, req)
        for span in trace.spans:
            if span.span_id == span_id:
                return span
        return None

    def _memory_depth(self, harness: MockHarness) -> int:
        depths = [
            harness.keep_turns(cid) for cid in harness.kinds_of([ComponentKind.MEMORY_POLICY])
        ]
        return max(depths, default=0)

    def _evaluate(
        self,
        harness: MockHarness,
        req: Requirement,
        state: _RunState,
        injected: Mapping[int, frozenset[str]],
        t: int,
    ) -> tuple[bool, str]:
        """Whether the requirement holds, and if not, why. The reason is the payload.

        Several requirements fall through to True when the thing they sit on top
        of already failed, so that one fault produces one failing check instead
        of a cascade the attributor then has to unpick.
        """
        tool = req.tool or ""
        if req.mode == "order":
            return self._order_holds(harness, req)
        if req.mode == "schema":
            if f"args:{tool}" in state.failed or f"call:{tool}" in state.failed:
                return True, ""
            ok, why = schema_accepts(harness, tool)
            return ok, why
        if req.mode == "recover":
            if f"call:{tool}" in state.failed:
                return True, ""
            if harness.error_message(f"tool_impl:{tool}"):
                return True, ""
            return False, f"{tool} was rejected and said nothing the agent could act on"
        if req.mode == "fact":
            return self._fact_holds(req, state)
        return self._capability_holds(harness, req, state, injected, t)

    def _capability_holds(
        self,
        harness: MockHarness,
        req: Requirement,
        state: _RunState,
        injected: Mapping[int, frozenset[str]],
        t: int,
    ) -> tuple[bool, str]:
        if req.capability not in self._scope_capabilities(harness, req, injected, t):
            return False, f"nothing in scope on the {req.scope} provided '{req.capability}'"
        if req.tool is None or not req.capability.startswith("call:"):
            return True, ""
        impl = f"tool_impl:{req.tool}"
        if harness.raises_on(impl, state.tool_calls):
            return False, f"{req.tool} threw on call {state.tool_calls} of this task"
        # A call that returns is also where facts enter the run, so this is the
        # one predicate that writes to the state.
        state.facts.update({name: req.index for name in harness.yields(impl)})
        return True, ""

    def _order_holds(self, harness: MockHarness, req: Requirement) -> tuple[bool, str]:
        first, second = req.operands
        order: list[str] = []
        for cid in _scope_components(harness, req.scope, req.tool):
            order.extend(harness.declarations_of(cid))
        if first not in order or second not in order:
            # Whatever is missing already failed its own check. Blaming the order
            # too would double count one fault.
            return True, ""
        if order.index(first) < order.index(second):
            return True, ""
        return False, f"'{second}' is stated before '{first}', so it fires too early"

    def _fact_holds(self, req: Requirement, state: _RunState) -> tuple[bool, str]:
        name, tool = req.operands
        if f"select:{tool}" in state.failed or f"call:{tool}" in state.failed:
            return True, ""
        origin = state.facts.get(name)
        if origin is None:
            return False, f"{tool} returned no '{name}', its result was cut short"
        # One step of grace: the step right after the call still has the result in
        # front of it, so memory only decides anything further out than that.
        if req.index - origin <= 1 + state.memory_depth:
            return True, ""
        return False, (
            f"'{name}' arrived at step {origin} and memory keeps "
            f"{state.memory_depth}, so it was gone by step {req.index}"
        )

    def _record(self, state: _RunState, req: Requirement, satisfied: bool) -> None:
        if not satisfied:
            state.failed.add(req.capability)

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

    def _merge_requirement(self, span: Span, req: Requirement, satisfied: bool, why: str) -> None:
        """A span can carry several requirements, so fold the later ones into it."""
        response = dict(span.response or {})
        met = set(response.get("met", []))
        unmet = set(response.get("unmet", []))
        reasons = dict(response.get("reasons", {}))
        if satisfied:
            met.add(req.capability)
            reasons.pop(req.capability, None)
        else:
            unmet.add(req.capability)
            reasons[req.capability] = why
        response["met"] = sorted(met)
        response["unmet"] = sorted(unmet)
        response["reasons"] = reasons
        response["satisfied"] = not unmet
        span.response = response
        span.metrics["satisfied"] = 0.0 if unmet else 1.0


def _satisfied_capabilities(span: Span) -> set[str]:
    response = span.response or {}
    met: set[str] = set(response.get("met", []))
    unmet: set[str] = set(response.get("unmet", []))
    return met - unmet


def _failure_detail(req: Requirement, span: Span | None) -> str:
    """The reason the runtime recorded, not a reconstruction of it."""
    if span is None:
        return f"step {req.index} was not reached, no {req.scope} span exists for it"
    reasons = (span.response or {}).get("reasons") or {}
    recorded = reasons.get(req.capability)
    if recorded:
        return str(recorded)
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
    detail = next(c.detail for c in failed if c.name == first_failure.check_name)
    return (
        f"Task {task.id} failed at step {first_failure.index} on a {terminal_kind}. "
        f"The agent needed '{first_failure.capability}': {detail}. "
        f"{len(failed)} of {len(checks)} checks did not pass."
    )
