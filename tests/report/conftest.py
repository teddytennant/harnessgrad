from __future__ import annotations

import asyncio

import pytest

from harnessgrad.report import CampaignConfig, M1Result, run_campaign

# Ten damage seeds over the eleven builtin mutators. That is 480 planned faults,
# 380 the mutators actually build, and 205 that break at least one task. It runs
# in a few seconds, which is why the whole M1 deliverable is a test.
CAMPAIGN = CampaignConfig(damage_seeds=tuple(range(10)))


@pytest.fixture(scope="session")
def campaign() -> M1Result:
    return asyncio.run(run_campaign(CAMPAIGN))
