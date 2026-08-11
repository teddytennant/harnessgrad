from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import pytest

from harnessgrad.harness import GitHarness
from tests.harness.fixture import example_harness


@pytest.fixture
def harness(tmp_path: Path) -> Iterator[GitHarness]:
    yield example_harness(tmp_path / "airline")
