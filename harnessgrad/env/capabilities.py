"""What an environment declared it can do, and what a declaration cannot settle.

Two flags decide something. `emits_provenance` decides whether a structural mask
exists at all, so a structural claim against a recording proxy is refusable.
`supports_span_injection` decides whether a perturb probe can run. Replay is not
in that list: it makes a counterfactual cheaper, never possible, and `probe.py`
degrades to a full re-run without downgrading the claim.

Causal is not declarable here. What a counterfactual needs is an adapter that
re-runs the harness it was handed, and no flag says whether it does. The honesty
check settles it by evidence instead: ablate a component, watch the verdict move.

`attest`, `audit_attributions`, and `require_attributions_honest` are an optional
audit. Nothing in the M1 pipeline calls them, the engine builds
`AttributionEvidence` directly, and `AttestedEnvironment` only guards the
adapters someone chose to wrap. Read all four as a lint you can run at your own
boundary, not as an invariant the package enforces.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any

from harnessgrad.types import (
    Attribution,
    AttributionEvidence,
    AttributionMethod,
    EnvCapabilities,
    Environment,
    Harness,
    InterventionKind,
    ReplayPlan,
    Task,
    Trace,
    Verdict,
)

__all__ = [
    "AttestedEnvironment",
    "CapabilityError",
    "attest",
    "audit_attributions",
    "best_available_method",
    "capability_summary",
    "permitted_methods",
    "require_attributions_honest",
    "require_method",
    "supports_intervention",
]


class CapabilityError(RuntimeError):
    """Something asked an environment for more than it declared."""


def permitted_methods(caps: EnvCapabilities) -> frozenset[AttributionMethod]:
    """Everything but structural, and structural too once the adapter emits provenance.

    Causal is in the set for every adapter. That is not a claim that every
    adapter can probe, it is an admission that the capability contract has no
    field which would tell us. An adapter that ignores the harness it is handed,
    like the recording proxy, will pass this and fail `check_adapter_honesty`.
    """
    allowed = set(AttributionMethod)
    if not caps.emits_provenance:
        allowed.discard(AttributionMethod.STRUCTURAL)
    return frozenset(allowed)


def best_available_method(caps: EnvCapabilities) -> AttributionMethod:
    """The strongest method the declaration on its own establishes.

    Never causal, because no declared flag establishes causal. The honesty check
    raises its own ceiling to causal after it has seen an ablation move a verdict.
    """
    if caps.emits_provenance:
        return AttributionMethod.STRUCTURAL
    return AttributionMethod.REFLECTIVE


def supports_intervention(caps: EnvCapabilities, kind: InterventionKind) -> bool:
    """Perturb needs span injection. The text edits only need a harness."""
    if kind == "perturb":
        return caps.supports_span_injection
    return True


def require_method(caps: EnvCapabilities, method: AttributionMethod) -> None:
    """Refuse a method the declaration contradicts, which today means structural only."""
    if method not in permitted_methods(caps):
        raise CapabilityError(
            f"environment {caps.name!r} cannot support {method.value} attribution; "
            f"the strongest it declared is {best_available_method(caps).value}"
        )


def attest(caps: EnvCapabilities, method: AttributionMethod, **fields: Any) -> AttributionEvidence:
    """Evidence stamped with the method that ran, refused if the declaration rules it out.

    Optional. `AttributionEvidence` is a public model and the engine builds it
    without coming through here, so this catches your own mistakes and nobody
    else's.
    """
    require_method(caps, method)
    return AttributionEvidence(method=method, **fields)


def audit_attributions(attributions: Iterable[Attribution], caps: EnvCapabilities) -> list[str]:
    """Attributions the declaration contradicts, one line each.

    Only structural claims can be caught. A causal claim against an adapter that
    never re-runs anything is just as wrong and there is nothing here to catch it
    with, so run the honesty check as well.
    """
    allowed = permitted_methods(caps)
    return [
        f"{a.cluster_id}/{a.component_id} claims {a.evidence.method.value} "
        f"on environment {caps.name!r}, which supports "
        f"{', '.join(sorted(m.value for m in allowed))}"
        for a in attributions
        if a.evidence.method not in allowed
    ]


def require_attributions_honest(attributions: Iterable[Attribution], caps: EnvCapabilities) -> None:
    """`audit_attributions` as an exception. Call it yourself; the pipeline does not."""
    violations = audit_attributions(attributions, caps)
    if violations:
        raise CapabilityError("\n".join(violations))


def capability_summary(caps: EnvCapabilities) -> str:
    """One line for `harnessgrad init` to print."""
    flags = [
        name
        for name, on in (
            ("replay", caps.supports_replay),
            ("span_injection", caps.supports_span_injection),
            ("deterministic", caps.deterministic),
            ("provenance", caps.emits_provenance),
        )
        if on
    ]
    have = ", ".join(flags) if flags else "none"
    return (
        f"{caps.name}: {have}; declared attribution ceiling "
        f"{best_available_method(caps).value}; parallel {caps.max_parallel}"
    )


@dataclass
class AttestedEnvironment:
    """Wraps any adapter and holds it to its own declaration.

    Two directions. Callers cannot hand a replay plan to an adapter that does not
    replay, and an adapter that claims provenance cannot return a trace without
    any. Both would otherwise show up much later as a silently wrong gradient.
    """

    inner: Environment

    def capabilities(self) -> EnvCapabilities:
        return self.inner.capabilities()

    async def rollout(
        self,
        harness: Harness,
        task: Task,
        *,
        seed: int = 0,
        replay: ReplayPlan | None = None,
    ) -> Trace:
        caps = self.capabilities()
        if replay is not None:
            wants_replay = bool(replay.responses) or replay.diverge_after_t is not None
            if wants_replay and not caps.supports_replay:
                raise CapabilityError(f"environment {caps.name!r} does not support replay")
            if replay.injections and not caps.supports_span_injection:
                raise CapabilityError(f"environment {caps.name!r} does not support span injection")
        trace = await self.inner.rollout(harness, task, seed=seed, replay=replay)
        if caps.emits_provenance and not any(s.provenance for s in trace.spans):
            raise CapabilityError(
                f"environment {caps.name!r} declares provenance but trace "
                f"{trace.trace_id!r} carries none"
            )
        return trace

    async def verify(self, task: Task, trace: Trace) -> Verdict:
        return await self.inner.verify(task, trace)
