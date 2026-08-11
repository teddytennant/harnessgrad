"""How the CLI gets hold of a domain: one import path, three objects.

Every command that needs to run something takes `--adapter module:attribute`.
The attribute is either an AdapterBundle or a callable returning one. That is the
whole plug point, and it is deliberately smaller than the Environment protocol so
a domain does not have to teach the CLI about its task loader.
"""

from __future__ import annotations

import importlib
from dataclasses import dataclass

from harnessgrad.env.mock import MockEnvironment, default_harness, default_suite
from harnessgrad.types import Environment, Harness, TaskSuite

__all__ = ["DEFAULT_ADAPTER", "AdapterBundle", "load_adapter", "mock_adapter"]

DEFAULT_ADAPTER = "harnessgrad.cli.adapters:mock_adapter"


@dataclass(frozen=True)
class AdapterBundle:
    env: Environment
    harness: Harness
    suite: TaskSuite


def mock_adapter() -> AdapterBundle:
    """The built-in airline mock. Deterministic, offline, and the default."""
    suite = default_suite()
    return AdapterBundle(env=MockEnvironment(suite), harness=default_harness(), suite=suite)


def load_adapter(spec: str) -> AdapterBundle:
    module_name, _, attribute = spec.partition(":")
    if not module_name or not attribute:
        raise ValueError(f"adapter must look like 'module:attribute', got {spec!r}")
    module = importlib.import_module(module_name)
    try:
        target = getattr(module, attribute)
    except AttributeError as exc:
        raise ValueError(f"{module_name} has no attribute {attribute!r}") from exc
    bundle = target() if callable(target) else target
    if not isinstance(bundle, AdapterBundle):
        raise TypeError(f"{spec} produced {type(bundle).__name__}, not an AdapterBundle")
    return bundle
