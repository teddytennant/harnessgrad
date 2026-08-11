"""What an environment declared it can do, and the obligation that comes with it.

An adapter announces capabilities once. Everything downstream is then held to
them: `attest` is the only sanctioned way to build `AttributionEvidence`, so a
structural guess made against a recording proxy cannot be filed as a causal
measurement. `AttestedEnvironment` enforces the same thing on the way in, by
refusing a replay plan an adapter never claimed to support.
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


# Strongest first.
_METHOD_ORDER: tuple[AttributionMethod, ...] = (
    AttributionMethod.CAUSAL,
    AttributionMethod.STRUCTURAL,
    AttributionMethod.REFLECTIVE,
)


def permitted_methods(caps: EnvCapabilities) -> frozenset[AttributionMethod]:
    """Reflective always, structural if the adapter emits provenance, causal if it replays.

    Causal is tied to replay rather than to determinism because replay is what
    makes a probe paired with its baseline. An unpaired re-run measures the
    environment's noise as much as the intervention.
    """
    allowed = {AttributionMethod.REFLECTIVE}
    if caps.emits_provenance:
        allowed.add(AttributionMethod.STRUCTURAL)
    if caps.supports_replay:
        allowed.add(AttributionMethod.CAUSAL)
    return frozenset(allowed)


def best_available_method(caps: EnvCapabilities) -> AttributionMethod:
    allowed = permitted_methods(caps)
    return next(m for m in _METHOD_ORDER if m in allowed)


def supports_intervention(caps: EnvCapabilities, kind: InterventionKind) -> bool:
    """Perturb needs span injection. The text edits only need a harness."""
    if kind == "perturb":
        return caps.supports_span_injection
    return True


def require_method(caps: EnvCapabilities, method: AttributionMethod) -> None:
    if method not in permitted_methods(caps):
        raise CapabilityError(
            f"environment {caps.name!r} cannot support {method.value} attribution; "
            f"the strongest it declared is {best_available_method(caps).value}"
        )


def attest(caps: EnvCapabilities, method: AttributionMethod, **fields: Any) -> AttributionEvidence:
    """Build evidence that names the method that actually ran, or refuse to build it."""
    require_method(caps, method)
    return AttributionEvidence(method=method, **fields)


def audit_attributions(attributions: Iterable[Attribution], caps: EnvCapabilities) -> list[str]:
    """Attributions claiming more than the adapter can deliver, one line each."""
    allowed = permitted_methods(caps)
    return [
        f"{a.cluster_id}/{a.component_id} claims {a.evidence.method.value} "
        f"on environment {caps.name!r}, which supports "
        f"{', '.join(sorted(m.value for m in allowed))}"
        for a in attributions
        if a.evidence.method not in allowed
    ]


def require_attributions_honest(attributions: Iterable[Attribution], caps: EnvCapabilities) -> None:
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
        f"{caps.name}: {have}; max attribution method "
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
