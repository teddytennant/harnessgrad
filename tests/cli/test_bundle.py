from __future__ import annotations

import asyncio
from pathlib import Path

import pytest

from harnessgrad.cli.bundle import Episode, EpisodeBundle, read_bundle, write_bundle
from harnessgrad.env.mock import MockEnvironment, default_harness, default_suite
from harnessgrad.types import Intervention


def _bundle() -> EpisodeBundle:
    harness = default_harness()
    suite = default_suite()
    env = MockEnvironment(suite)
    damaged = harness.with_intervention(
        Intervention(component_id="tool_description:lookup_reservation", kind="ablate")
    )
    episodes = []
    for task in suite.tasks:
        trace = asyncio.run(env.rollout(damaged, task, seed=0))
        verdict = asyncio.run(env.verify(task, trace))
        episodes.append(Episode(task=task, trace=trace, verdict=verdict))
    return EpisodeBundle(harness_ref=damaged.git_ref(), suite_name=suite.name, episodes=episodes)


def test_a_bundle_round_trips_exactly(tmp_path: Path) -> None:
    original = _bundle()
    write_bundle(original, tmp_path / "b.json")
    assert read_bundle(tmp_path / "b.json") == original


def test_failures_are_the_episodes_that_did_not_pass() -> None:
    bundle = _bundle()
    failures = bundle.failures()
    assert failures
    assert len(failures) < len(bundle.episodes)
    assert all(not e.verdict.passed for e in failures)


def test_an_unknown_field_is_refused(tmp_path: Path) -> None:
    (tmp_path / "b.json").write_text('{"episodes": [], "surprise": 1}', encoding="utf-8")
    with pytest.raises(ValueError):
        read_bundle(tmp_path / "b.json")
