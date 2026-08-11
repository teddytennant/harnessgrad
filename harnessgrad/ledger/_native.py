"""duckdb and pyarrow, imported through the loader workaround in harnessgrad._native.

Everything else in this package imports these three names from here rather than
importing duckdb or pyarrow itself.
"""

from __future__ import annotations

from harnessgrad._native import load

__all__ = ["duckdb", "pa", "pq"]

duckdb = load("duckdb")
pa = load("pyarrow")
pq = load("pyarrow.parquet")
