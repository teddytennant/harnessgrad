"""Import the compiled dependencies on hosts that hide libstdc++ from the loader.

duckdb and pyarrow both ship extension modules linked against the system C++
runtime. NixOS keeps no libstdc++ on the default loader path, so those imports
fail with a missing shared object even though the wheels installed fine. nix-ld
publishes a directory that has one. Preloading from there and retrying is dead
code on every other machine, because the first attempt already succeeded.

Everything else in this package imports these three names from here rather than
importing duckdb or pyarrow itself, so the workaround lives in exactly one file.
"""

from __future__ import annotations

import ctypes
import importlib
import os
from pathlib import Path
from types import ModuleType

__all__ = ["duckdb", "pa", "pq"]

_PRELOAD = ("libstdc++.so.6", "libgcc_s.so.1")

_preloaded = False


def _preload_from_nix_ld() -> list[str]:
    global _preloaded
    if _preloaded:
        return []
    _preloaded = True
    loaded: list[str] = []
    roots = [p for p in os.environ.get("NIX_LD_LIBRARY_PATH", "").split(":") if p]
    for root in roots:
        for name in _PRELOAD:
            candidate = Path(root) / name
            if not candidate.exists():
                continue
            try:
                ctypes.CDLL(str(candidate), mode=ctypes.RTLD_GLOBAL)
            except OSError:
                continue
            loaded.append(str(candidate))
    return loaded


def _load(name: str) -> ModuleType:
    try:
        return importlib.import_module(name)
    except ImportError:
        if not _preload_from_nix_ld():
            raise
        return importlib.import_module(name)


duckdb = _load("duckdb")
pa = _load("pyarrow")
pq = _load("pyarrow.parquet")
