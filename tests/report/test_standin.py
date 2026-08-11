from __future__ import annotations

import asyncio
import json

from harnessgrad.attribute.reflective import parse_hypotheses
from harnessgrad.report import CallCounter, KeywordDiagnoser
from harnessgrad.report.standin import capability_tokens, tokens_of

PROMPT = """cluster: cl_x
code: tool.wrong_selection
failing check: step1:select:lookup_reservation
terminal span kind: model_call
support: 4 distinct tasks

candidates (bytes contributed to the failing path):
  system_rules:core: 3440
  tool_schema:lookup_reservation: 2016
  tool_description:lookup_reservation: 930
  router:intent: 100 [absent]

verifier feedback:
  Task airline-001 failed at step 1. The agent needed 'select:lookup_reservation'.
"""


def test_tokens_drop_the_words_that_appear_in_every_failure() -> None:
    assert tokens_of("step1:select:lookup_reservation") == ["select", "lookup", "reservation"]


def test_capability_tokens_read_the_check_and_the_quoted_feedback() -> None:
    assert capability_tokens(PROMPT) == ["select", "lookup", "reservation"]


def test_the_answer_is_the_output_contract() -> None:
    raw = KeywordDiagnoser().answer(PROMPT)
    candidates = [
        "system_rules:core",
        "tool_schema:lookup_reservation",
        "tool_description:lookup_reservation",
        "router:intent",
    ]
    parsed = parse_hypotheses(raw, candidates)
    assert not parsed.dropped
    assert {h.component_id for h in parsed.hypotheses} == set(candidates)


def test_the_two_components_named_by_the_check_come_first() -> None:
    """Both tool components match two words, so they tie ahead of everything else
    and mass breaks the tie. This is the confusion the stand-in reproduces: a
    shallow reader cannot tell a tool description from its schema.
    """
    payload = json.loads(KeywordDiagnoser().answer(PROMPT))
    assert [h["component_id"] for h in payload["hypotheses"]][:2] == [
        "tool_schema:lookup_reservation",
        "tool_description:lookup_reservation",
    ]


def test_word_matching_beats_size() -> None:
    """The two 930 byte and 2016 byte tool components both outrank the 3440 byte
    system prompt, because the failing check names the tool and not the prompt.
    """
    payload = json.loads(KeywordDiagnoser().answer(PROMPT))
    ids = [h["component_id"] for h in payload["hypotheses"]]
    assert ids.index("tool_description:lookup_reservation") < ids.index("system_rules:core")


def test_it_never_flattens_confidence_to_one() -> None:
    payload = json.loads(KeywordDiagnoser().answer(PROMPT))
    assert all(0.0 < h["confidence"] <= 0.95 for h in payload["hypotheses"])


def test_a_prompt_with_no_candidates_answers_with_nothing() -> None:
    assert json.loads(KeywordDiagnoser().answer("nothing here")) == {"hypotheses": []}


def test_the_counter_counts() -> None:
    counter = CallCounter(KeywordDiagnoser())
    asyncio.run(counter.complete(system="s", user=PROMPT))
    asyncio.run(counter.complete(system="s", user=PROMPT))
    assert counter.calls == 2
