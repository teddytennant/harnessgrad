"""Recorded episodes on disk, so blame can be assigned away from the run.

`faultgen --episodes` writes these and `attribute` reads them. Carrying the
injected fault along is what lets `attribute` say whether it was right, which is
the only reason the field exists.
"""

from __future__ import annotations

import json
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field

from harnessgrad.types import InjectedFault, Task, Trace, Verdict

__all__ = ["Episode", "EpisodeBundle", "read_bundle", "write_bundle"]


class Episode(BaseModel):
    model_config = ConfigDict(extra="forbid")

    task: Task
    trace: Trace
    verdict: Verdict


class EpisodeBundle(BaseModel):
    model_config = ConfigDict(extra="forbid")

    harness_ref: str = ""
    suite_name: str = ""
    episodes: list[Episode] = Field(default_factory=list)
    injected: InjectedFault | None = None

    def failures(self) -> list[Episode]:
        return [e for e in self.episodes if not e.verdict.passed]


def write_bundle(bundle: EpisodeBundle, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(bundle.model_dump(mode="json"), indent=1), encoding="utf-8")
    return path


def read_bundle(path: Path) -> EpisodeBundle:
    return EpisodeBundle.model_validate_json(path.read_text(encoding="utf-8"))
