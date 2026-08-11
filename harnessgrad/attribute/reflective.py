"""One diagnoser call per failure cluster. Its output is a shopping list, not a verdict."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Protocol, runtime_checkable

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from harnessgrad.types import (
    Attribution,
    AttributionEvidence,
    AttributionMethod,
    FailureCluster,
    TraceSlice,
)

__all__ = [
    "Hypothesis",
    "HypothesisParseError",
    "LLMClient",
    "LiteLLMClient",
    "RankerOutput",
    "ReflectiveRanker",
    "parse_hypotheses",
]

SYSTEM_PROMPT = """You rank suspects for one cluster of agent failures.

You are not deciding anything. A counterfactual probe runs after you and decides.
Your job is to order the candidates so the probe budget gets spent on the right
ones first.

Rules:
- Only use component ids from the candidate list. Anything else is discarded.
- A candidate marked absent contributed no bytes to the failing span. That is
  compatible with it having been deleted or emptied, so absent is a suspect too.
- Confidence is your own probability that intervening on that component alone
  flips this cluster. Do not flatten it to 1.0.

Reply with JSON and nothing else:
{"hypotheses": [{"component_id": "kind:name", "confidence": 0.0, "rationale": ""}]}
"""


class HypothesisParseError(ValueError):
    """The diagnoser returned something that is not the output contract."""


@runtime_checkable
class LLMClient(Protocol):
    """The whole model surface of this package. Tests pass a fake, nothing else changes."""

    async def complete(self, *, system: str, user: str) -> str: ...


@dataclass(frozen=True)
class LiteLLMClient:
    """litellm behind the interface, so the model is a config value and not a dependency.

    The import is deferred because litellm is slow to import and no test path
    should pay for it.
    """

    model: str
    temperature: float = 0.0
    max_tokens: int = 1024

    async def complete(self, *, system: str, user: str) -> str:
        from litellm import acompletion

        response = await acompletion(
            model=self.model,
            temperature=self.temperature,
            max_tokens=self.max_tokens,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
        )
        content = response.choices[0].message.content
        if not isinstance(content, str):
            raise HypothesisParseError("model returned no text")
        return content


class Hypothesis(BaseModel):
    model_config = ConfigDict(extra="forbid")

    component_id: str
    confidence: float = Field(ge=0.0, le=1.0)
    rationale: str = ""


class _HypothesisEnvelope(BaseModel):
    model_config = ConfigDict(extra="forbid")

    hypotheses: list[Hypothesis] = Field(default_factory=list)


@dataclass(frozen=True)
class RankerOutput:
    """What the model said, plus what was thrown away and why it was thrown away."""

    hypotheses: list[Hypothesis]
    dropped: list[str]
    raw: str


def _strip_fence(text: str) -> str:
    body = text.strip()
    if not body.startswith("```"):
        return body
    lines = body.splitlines()
    if lines and lines[0].startswith("```"):
        lines = lines[1:]
    if lines and lines[-1].strip() == "```":
        lines = lines[:-1]
    return "\n".join(lines).strip()


def parse_hypotheses(raw: str, candidates: Sequence[str]) -> RankerOutput:
    """Parse the output contract, drop anything naming a component we did not offer.

    Hallucinated component ids are the common failure and they are cheap to
    handle: a probe cannot be bought for a component that does not exist, so they
    are recorded and discarded rather than raising.
    """
    try:
        payload: Any = json.loads(_strip_fence(raw))
    except json.JSONDecodeError as exc:
        raise HypothesisParseError(f"diagnoser did not return json: {exc}") from exc
    if not isinstance(payload, dict):
        raise HypothesisParseError("diagnoser returned json that is not an object")
    try:
        envelope = _HypothesisEnvelope.model_validate(payload)
    except ValidationError as exc:
        raise HypothesisParseError(f"diagnoser broke the output contract: {exc}") from exc

    allowed = set(candidates)
    kept: list[Hypothesis] = []
    dropped: list[str] = []
    seen: set[str] = set()
    for h in envelope.hypotheses:
        if h.component_id not in allowed or h.component_id in seen:
            dropped.append(h.component_id)
            continue
        seen.add(h.component_id)
        kept.append(h)
    kept.sort(key=lambda h: (-h.confidence, h.component_id))
    return RankerOutput(hypotheses=kept, dropped=dropped, raw=raw)


@dataclass(frozen=True)
class ReflectiveRanker:
    """Importance sampler over probes, not an oracle: LLM attribution measures 14.2%
    at step level on Who&When, which is useless as a verdict and fine for ordering.

    One call per cluster, never per task. Per-task diagnosis costs support-many
    calls to answer a question that only has one answer per cluster, and it
    reports the same guess several times as if that were corroboration.
    """

    client: LLMClient
    max_slices: int = 3
    max_mass_rows: int = 12

    async def rank(
        self,
        cluster: FailureCluster,
        slices: Sequence[TraceSlice],
        candidates: Sequence[str],
        *,
        absent: Sequence[str] = (),
        sibling_components: Sequence[str] = (),
    ) -> list[Attribution]:
        if not candidates:
            return []
        output = await self.diagnose(
            cluster, slices, candidates, absent=absent, sibling_components=sibling_components
        )
        siblings = list(sibling_components)
        return [
            Attribution(
                cluster_id=cluster.id,
                component_id=h.component_id,
                score=h.confidence,
                rank=i,
                evidence=AttributionEvidence(
                    method=AttributionMethod.REFLECTIVE,
                    sibling_components=siblings,
                    rationale=h.rationale,
                    confidence=h.confidence,
                ),
            )
            for i, h in enumerate(output.hypotheses, start=1)
        ]

    async def diagnose(
        self,
        cluster: FailureCluster,
        slices: Sequence[TraceSlice],
        candidates: Sequence[str],
        *,
        absent: Sequence[str] = (),
        sibling_components: Sequence[str] = (),
    ) -> RankerOutput:
        user = self.build_prompt(
            cluster, slices, candidates, absent=absent, sibling_components=sibling_components
        )
        raw = await self.client.complete(system=SYSTEM_PROMPT, user=user)
        return parse_hypotheses(raw, candidates)

    def build_prompt(
        self,
        cluster: FailureCluster,
        slices: Sequence[TraceSlice],
        candidates: Sequence[str],
        *,
        absent: Sequence[str] = (),
        sibling_components: Sequence[str] = (),
    ) -> str:
        absent_set = set(absent)
        lines: list[str] = [
            f"cluster: {cluster.id}",
            f"code: {cluster.code.value}",
            f"failing check: {cluster.signature.failing_check}",
            f"terminal span kind: {cluster.signature.terminal_span_kind}",
            f"support: {cluster.support} distinct tasks",
            "",
            "candidates (bytes contributed to the failing path):",
        ]
        mass: Mapping[str, int] = cluster.mass or _merge_mass(slices)
        for cid in sorted(candidates, key=lambda c: (-mass.get(c, 0), c))[: self.max_mass_rows]:
            tag = " [absent]" if cid in absent_set else ""
            lines.append(f"  {cid}: {mass.get(cid, 0)}{tag}")

        if sibling_components:
            lines += [
                "",
                "co-producers pinned at their current values, not candidates:",
                "  " + ", ".join(sibling_components),
            ]

        for sl in slices[: self.max_slices]:
            lines += [
                "",
                f"task {sl.task_id}, failing span {sl.focus_span_id}",
                f"  failing checks: {', '.join(sl.failing_checks) or 'none recorded'}",
                f"  spans on the path: {', '.join(s.span_id for s in sl.spans)}",
            ]

        if cluster.feedback_samples:
            lines += ["", "verifier feedback:"]
            lines += [f"  {s}" for s in cluster.feedback_samples[: self.max_slices]]

        return "\n".join(lines)


def _merge_mass(slices: Sequence[TraceSlice]) -> dict[str, int]:
    total: dict[str, int] = {}
    for sl in slices:
        for cid, n in sl.mass.items():
            total[cid] = total.get(cid, 0) + n
    return total
