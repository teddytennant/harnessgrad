from __future__ import annotations

import pytest

from harnessgrad.cli.adapters import DEFAULT_ADAPTER, AdapterBundle, load_adapter, mock_adapter
from harnessgrad.types import Environment, TaskSuite


def test_the_default_adapter_is_the_mock() -> None:
    got = load_adapter(DEFAULT_ADAPTER)
    assert isinstance(got, AdapterBundle)
    assert isinstance(got.env, Environment)
    assert isinstance(got.suite, TaskSuite)
    assert got.env.capabilities().name == "mock-airline"


def test_a_bundle_value_works_as_well_as_a_factory() -> None:
    import harnessgrad.cli.adapters as module

    module.example_bundle = mock_adapter()  # type: ignore[attr-defined]
    try:
        got = load_adapter("harnessgrad.cli.adapters:example_bundle")
        assert got.env.capabilities().name == "mock-airline"
    finally:
        del module.example_bundle  # type: ignore[attr-defined]


@pytest.mark.parametrize("spec", ["nomodulehere", "harnessgrad.cli.adapters", ":nope"])
def test_a_malformed_spec_is_a_value_error(spec: str) -> None:
    with pytest.raises(ValueError):
        load_adapter(spec)


def test_a_missing_attribute_says_which_one() -> None:
    with pytest.raises(ValueError, match="no attribute"):
        load_adapter("harnessgrad.cli.adapters:not_here")


def test_something_that_is_not_a_bundle_is_refused() -> None:
    with pytest.raises(TypeError):
        load_adapter("harnessgrad.cli.adapters:DEFAULT_ADAPTER")
