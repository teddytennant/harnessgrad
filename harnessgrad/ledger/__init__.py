"""Persistent store for traces, verdicts, flips, and probes.

duckdb over Parquet, two physically separate database files, and a permission
audit that answers "can this process read the test split" from the filesystem
rather than from the call graph.
"""

from harnessgrad.ledger.audit import (
    AuditReport,
    MountInfo,
    PathFacts,
    audit_partitions,
    format_audit,
    mount_for,
    path_facts,
    read_mounts,
)
from harnessgrad.ledger.partition import (
    PRIVATE_DB_NAME,
    PUBLIC_DB_NAME,
    Ledger,
    PrivatePartitionClosedError,
    RolloutReceipt,
    default_private_root,
    ensure_private_root,
)
from harnessgrad.ledger.schema import trace_content_key
from harnessgrad.ledger.splits import (
    DEFAULT_WEIGHTS,
    assign_split,
    assign_splits,
    assign_suite,
    split_digest,
    split_fraction,
    split_sizes,
)
from harnessgrad.ledger.store import (
    DIR_MODE_PRIVATE,
    FILE_MODE_PRIVATE,
    FlipStat,
    LedgerConflictError,
    QuarantinedVerdict,
    RunSummary,
    Store,
    harden,
    merged_flip_stats,
)

__all__ = [
    "DEFAULT_WEIGHTS",
    "DIR_MODE_PRIVATE",
    "FILE_MODE_PRIVATE",
    "PRIVATE_DB_NAME",
    "PUBLIC_DB_NAME",
    "AuditReport",
    "FlipStat",
    "Ledger",
    "LedgerConflictError",
    "MountInfo",
    "PathFacts",
    "PrivatePartitionClosedError",
    "QuarantinedVerdict",
    "RolloutReceipt",
    "RunSummary",
    "Store",
    "assign_split",
    "assign_splits",
    "assign_suite",
    "audit_partitions",
    "default_private_root",
    "ensure_private_root",
    "format_audit",
    "harden",
    "merged_flip_stats",
    "mount_for",
    "path_facts",
    "read_mounts",
    "split_digest",
    "split_fraction",
    "split_sizes",
    "trace_content_key",
]
