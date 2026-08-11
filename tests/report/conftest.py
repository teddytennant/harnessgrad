from __future__ import annotations

import asyncio

import pytest

from harnessgrad.report import CampaignConfig, M1Result, run_campaign

# Ten damage seeds over the eleven builtin mutators. That is 390 planned faults,
# 210 the mutators will actually build, and 55 that change an outcome. It runs in
# about two seconds, which is why the whole M1 deliverable is a test.
CAMPAIGN = CampaignConfig(damage_seeds=tuple(range(10)))


@pytest.fixture(scope="session")
def campaign() -> M1Result:
    return asyncio.run(run_campaign(CAMPAIGN))
