"""An offline stand-in for the diagnoser, so the M1 report runs with no API key.

This is not a model and it is not pretending to be one. It reads the same prompt
the real diagnoser gets and answers with the shallowest thing that prompt
supports: match the words in the failing check against the words in each
component id, break ties by provenance mass. That is roughly the floor of what a
language model does on this task, and it is stated here rather than buried so
nobody reads the reflective column as a measurement of GPT-anything.

Swap it for `LiteLLMClient` and the same report runs against a real model.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field

from harnessgrad.attribute.reflective import LLMClient

__all__ = ["CallCounter", "KeywordDiagnoser", "capability_tokens", "tokens_of"]

_SPLIT = re.compile(r"[^a-z0-9]+")
_DIGITS = re.compile(r"\d+")
_CANDIDATE = re.compile(r"^\s{2}(?P<cid>[a-z_]+:[^:\s]+):\s*(?P<mass>\d+)(?P<tag>\s*\[absent\])?$")
_FAILING_CHECK = re.compile(r"^failing check:\s*(?P<check>.+)$", re.MULTILINE)
_QUOTED = re.compile(r"'([^']+)'")

# Words that appear in every failure description and so separate nothing.
_STOPWORDS = frozenset(
    {"step", "task", "agent", "needed", "scope", "call", "model", "tool", "the", "and"}
)

# Two words count as the same word when they share this much of a stem. It is
# what lets "escalate" reach "escalation" without a stemmer.
_STEM = 5


def tokens_of(text: str) -> list[str]:
    """Words, with step counters filed off so `step1` and `step7` both read as noise."""
    stripped = (_DIGITS.sub("", t) for t in _SPLIT.split(text.lower()))
    return [t for t in stripped if len(t) >= 3 and t not in _STOPWORDS]


def capability_tokens(prompt: str) -> list[str]:
    """Words describing what the agent was missing, from the check name and feedback."""
    parts: list[str] = []
    match = _FAILING_CHECK.search(prompt)
    if match:
        parts.extend(tokens_of(match.group("check")))
    for quoted in _QUOTED.findall(prompt):
        parts.extend(tokens_of(quoted))
    seen: dict[str, None] = {}
    for token in parts:
        seen.setdefault(token, None)
    return list(seen)


def _same_word(a: str, b: str) -> bool:
    if a == b:
        return True
    n = 0
    for x, y in zip(a, b, strict=False):
        if x != y:
            break
        n += 1
    return n >= _STEM


@dataclass(frozen=True)
class _Candidate:
    cid: str
    mass: int
    absent: bool


def _candidates(prompt: str) -> list[_Candidate]:
    out: list[_Candidate] = []
    for line in prompt.splitlines():
        match = _CANDIDATE.match(line)
        if match:
            out.append(
                _Candidate(
                    cid=match.group("cid"),
                    mass=int(match.group("mass")),
                    absent=bool(match.group("tag")),
                )
            )
    return out


@dataclass(frozen=True)
class KeywordDiagnoser:
    """Satisfies LLMClient. Deterministic, offline, and deliberately shallow."""

    top_n: int = 6
    absent_bonus: float = 0.15

    async def complete(self, *, system: str, user: str) -> str:
        return self.answer(user)

    def answer(self, prompt: str) -> str:
        wanted = capability_tokens(prompt)
        candidates = _candidates(prompt)
        if not candidates:
            return '{"hypotheses": []}'
        heaviest = max((c.mass for c in candidates), default=0) or 1

        scored: list[tuple[int, float, _Candidate]] = []
        for cand in candidates:
            own = tokens_of(cand.cid)
            hits = sum(1 for w in wanted if any(_same_word(w, o) for o in own))
            scored.append((hits, cand.mass / heaviest, cand))
        best = max(hits for hits, _, _ in scored)

        scored.sort(key=lambda row: (-row[0], -row[1], row[2].cid))
        hypotheses = []
        for hits, share, cand in scored[: self.top_n]:
            # No word matched anywhere, so the only signal left is size, and size
            # is a weak reason to blame something. Say so with a low confidence.
            base = 0.35 + 0.5 * (hits / best) if best else 0.15 + 0.25 * share
            confidence = min(0.95, base + (self.absent_bonus if cand.absent else 0.0))
            hypotheses.append(
                {
                    "component_id": cand.cid,
                    "confidence": round(confidence, 3),
                    "rationale": (
                        f"{hits} word(s) of the failing check appear in the id, "
                        f"{cand.mass} bytes on the path"
                    ),
                }
            )
        return json.dumps({"hypotheses": hypotheses})


@dataclass
class CallCounter:
    """Wraps an LLMClient and counts calls, so the report can price the arm."""

    client: LLMClient
    calls: int = field(default=0)

    async def complete(self, *, system: str, user: str) -> str:
        self.calls += 1
        return await self.client.complete(system=system, user=user)
