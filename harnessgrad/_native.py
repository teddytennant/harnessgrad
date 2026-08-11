"""Import the compiled dependencies on hosts that hide libstdc++ from the loader.

numpy, scipy, statsmodels, duckdb, pyarrow and hdbscan all ship extension
modules linked against the system C++ runtime and zlib. NixOS keeps neither on
the default loader path, so those imports fail with a missing shared object even
though the wheels installed fine. nix-ld publishes a directory that has both.
Preloading from there and retrying is dead code on every other machine, because
the first attempt already succeeded.

Anything in the package that reaches for a compiled dependency imports it from
here, so the workaround lives in exactly one file.
"""

from __future__ import annotations

import ctypes
import importlib
import os
from pathlib import Path
from types import ModuleType

__all__ = ["load", "preload"]

_PRELOAD = ("libstdc++.so.6", "libgcc_s.so.1", "libz.so.1")

_preloaded = False


def preload() -> list[str]:
    """Pull the runtime libraries into the process. Returns what it actually loaded."""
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


def load(name: str) -> ModuleType:
    """Import a module that may need the preload, retrying once after it."""
    try:
        return importlib.import_module(name)
    except ImportError:
        if not preload():
            raise
        return importlib.import_module(name)
