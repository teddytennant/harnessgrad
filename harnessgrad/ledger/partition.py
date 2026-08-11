"""The two-file ledger: a public partition and a private one for the test split.

Routing is by split and there is no override. A process that opened the ledger
without private access cannot write or read a test-split row at all, because the
private Store was never constructed. That is a weaker guarantee than the file
modes, and it is meant to be: the modes are the enforcement, this is the part
that makes an accidental leak loud instead of silent.
"""

from __future__ import annotations

import os
from collections.abc import Iterable, Sequence
from datetime import datetime
from pathlib import Path
from types import TracebackType
from typing import Any, Self

from pydantic import BaseModel, ConfigDict

from harnessgrad.ledger.audit import AuditReport, audit_partitions
from harnessgrad.ledger.store import (
    DIR_MODE_PRIVATE,
    FlipStat,
    RunSummary,
    Store,
    merged_flip_stats,
)
from harnessgrad.types import FlipRecord, ProbeResult, Split, Trace, Verdict

__all__ = [
    "PRIVATE_DB_NAME",
    "PUBLIC_DB_NAME",
    "Ledger",
    "PrivatePartitionClosedError",
    "RolloutReceipt",
    "default_private_root",
    "ensure_private_root",
]

PUBLIC_DB_NAME = "ledger.duckdb"
PRIVATE_DB_NAME = "private.duckdb"


class PrivatePartitionClosedError(PermissionError):
    """This process opened the ledger without test-split access."""


class RolloutReceipt(BaseModel):
    model_config = ConfigDict(extra="forbid")

    content_key: str
    cache_hit: bool
    verdict_accepted: bool


def default_private_root(public_root: Path | str) -> Path:
    """A sibling, never a child. A child would be reachable by a public glob."""
    root = Path(public_root)
    return root.parent / f"{root.name}-private"


def ensure_private_root(path: Path | str) -> Path:
    """Create the private root at 0700 and tighten it if it already exists looser."""
    root = Path(path)
    root.mkdir(parents=True, exist_ok=True)
    os.chmod(root, DIR_MODE_PRIVATE)
    return root


class Ledger:
    def __init__(
        self,
        public_root: Path | str,
        private_root: Path | str | None = None,
        *,
        run_id: str = "",
        hmac_key: bytes | None = None,
        private_access: bool = False,
    ) -> None:
        self.public_root = Path(public_root)
        self.private_root = (
            Path(private_root) if private_root is not None else default_private_root(public_root)
        )
        self.run_id = run_id
        self.private_access = private_access
        self.public = Store(
            self.public_root, db_name=PUBLIC_DB_NAME, private=False, hmac_key=hmac_key
        )
        self._private: Store | None = None
        if private_access:
            ensure_private_root(self.private_root)
            self._private = Store(
                self.private_root,
                db_name=PRIVATE_DB_NAME,
                private=True,
                hmac_key=hmac_key,
            )

    # -- lifecycle ---------------------------------------------------------

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close()

    def close(self) -> None:
        self.public.close()
        if self._private is not None:
            self._private.close()

    @property
    def private(self) -> Store:
        if self._private is None:
            raise PrivatePartitionClosedError(
                f"the test partition at {self.private_root} was not opened by this process"
            )
        return self._private

    def store_for(self, split: Split) -> Store:
        if split is Split.TEST:
            return self.private
        return self.public

    def stores(self) -> list[Store]:
        """Every partition this process can actually reach."""
        return [self.public] if self._private is None else [self.public, self._private]

    # -- writes ------------------------------------------------------------

    def record_rollout(
        self,
        trace: Trace,
        verdict: Verdict | None = None,
        *,
        split: Split = Split.TRAIN,
        strict: bool = False,
    ) -> RolloutReceipt:
        store = self.store_for(split)
        cache_hit = store.has_trace(trace.harness_ref, trace.task_id, trace.seed)
        key = store.put_trace(trace, split=split, run_id=self.run_id, strict=strict)
        accepted = True
        if verdict is not None:
            accepted = store.put_verdict(
                verdict,
                trace_id=trace.trace_id,
                task_id=trace.task_id,
                harness_ref=trace.harness_ref,
                split=split,
                run_id=self.run_id,
            )
        return RolloutReceipt(content_key=key, cache_hit=cache_hit, verdict_accepted=accepted)

    def record_flip(self, record: FlipRecord) -> None:
        self.store_for(record.split).put_flip(record)

    def record_flips(self, records: Iterable[FlipRecord]) -> int:
        written = 0
        for record in records:
            self.store_for(record.split).put_flip(record)
            written += 1
        return written

    def record_probe(self, result: ProbeResult, *, split: Split = Split.TRAIN) -> None:
        self.store_for(split).put_probe(result, run_id=self.run_id)

    # -- reads -------------------------------------------------------------

    def get_trace(
        self, harness_ref: str, task_id: str, seed: int, *, split: Split = Split.TRAIN
    ) -> Trace | None:
        return self.store_for(split).get_trace(harness_ref, task_id, seed)

    def flips(self, **filters: Any) -> list[FlipRecord]:
        out: list[FlipRecord] = []
        for store in self.stores():
            out.extend(store.flips(**filters))
        out.sort(key=lambda r: (r.created_at, r.id))
        return out

    def flip_stats(
        self, *, group_by: Sequence[str] = ("component_id",), **filters: Any
    ) -> list[FlipStat]:
        return merged_flip_stats(
            store.flip_stats(group_by=group_by, **filters) for store in self.stores()
        )

    def probes(self, **filters: Any) -> list[ProbeResult]:
        out: list[ProbeResult] = []
        for store in self.stores():
            out.extend(store.probes(**filters))
        return out

    def runs(self) -> list[RunSummary]:
        """Cross-run view of the public partition. Runs are the unit that compounds."""
        return self.public.runs()

    def counts(self) -> dict[str, dict[str, int]]:
        out = {"public": self.public.counts()}
        if self._private is not None:
            out["private"] = self._private.counts()
        return out

    def since(self, moment: datetime, **filters: Any) -> list[FlipRecord]:
        return self.flips(since=moment, **filters)

    # -- audit -------------------------------------------------------------

    def audit(self, *, euid: int | None = None, mounts_path: Path | None = None) -> AuditReport:
        kwargs: dict[str, Any] = {"private_db_name": PRIVATE_DB_NAME}
        if euid is not None:
            kwargs["euid"] = euid
        if mounts_path is not None:
            kwargs["mounts_path"] = mounts_path
        return audit_partitions(self.public_root, self.private_root, **kwargs)
