"""The interval numbers are checked against published Wilson values, not against themselves."""

from __future__ import annotations

import pytest

from harnessgrad.attribute.stats import StoppingRule, StopReason, wilson_interval, z_critical
from harnessgrad.types import ProbeBudget


def test_z_critical_matches_the_standard_normal_table() -> None:
    assert z_critical(0.05) == pytest.approx(1.959964, abs=1e-6)
    assert z_critical(0.01) == pytest.approx(2.575829, abs=1e-6)


def test_z_critical_rejects_alpha_outside_the_unit_interval() -> None:
    with pytest.raises(ValueError):
        z_critical(0.0)
    with pytest.raises(ValueError):
        z_critical(1.0)


@pytest.mark.parametrize(
    ("successes", "trials", "low", "high"),
    [
        # Agresti and Coull's worked examples, 95 percent.
        (10, 10, 0.722467, 1.0),
        (2, 10, 0.056682, 0.509838),
        (0, 20, 0.0, 0.161125),
        (4, 4, 0.510109, 1.0),
        (0, 4, 0.0, 0.489891),
    ],
)
def test_wilson_matches_published_values(
    successes: int, trials: int, low: float, high: float
) -> None:
    assert wilson_interval(successes, trials) == pytest.approx((low, high), abs=1e-6)


def test_no_trials_means_no_information() -> None:
    assert wilson_interval(0, 0) == (0.0, 1.0)


def test_impossible_counts_are_rejected() -> None:
    with pytest.raises(ValueError):
        wilson_interval(3, 2)
    with pytest.raises(ValueError):
        wilson_interval(-1, 2)
    with pytest.raises(ValueError):
        wilson_interval(0, -1)


def test_one_flip_already_separates_from_zero() -> None:
    """Documents why the rule needs min_effect: Wilson's lower bound clears zero
    for any single success, even one in a hundred."""
    low, _ = wilson_interval(1, 100)
    assert low > 0.0
    assert low == pytest.approx(0.001767, abs=1e-6)


def test_look_alpha_is_bonferroni_across_the_looks() -> None:
    rule = StoppingRule(alpha=0.05, max_looks=3)
    assert rule.look_alpha == pytest.approx(0.05 / 3)
    assert rule.interval(0, 12) == pytest.approx((0.0, 0.323225), abs=1e-6)


def test_from_budget_counts_one_look_per_seed_past_the_minimum() -> None:
    budget = ProbeBudget(min_seeds=3, max_seeds_per_intervention=5)
    assert StoppingRule.from_budget(budget).max_looks == 3
    tight = ProbeBudget(min_seeds=3, max_seeds_per_intervention=3)
    assert StoppingRule.from_budget(tight).max_looks == 1


def test_futility_must_sit_above_the_effect_floor() -> None:
    with pytest.raises(ValueError):
        StoppingRule(min_effect=0.6, futility=0.5)
    with pytest.raises(ValueError):
        StoppingRule(max_looks=0)


def test_all_trials_flipping_is_called_causal_at_the_first_look() -> None:
    rule = StoppingRule(alpha=0.05, max_looks=1)
    assert rule.decide(4, 4, look=1) is StopReason.CAUSAL
    assert rule.interval(4, 4)[0] == pytest.approx(0.510109, abs=1e-6)


def test_three_clean_trials_are_not_enough_to_exonerate_but_twelve_are() -> None:
    rule = StoppingRule(alpha=0.05, max_looks=3, futility=0.5)
    assert rule.interval(0, 3)[1] == pytest.approx(0.656402, abs=1e-6)
    assert rule.decide(0, 3, look=1) is StopReason.CONTINUE
    assert rule.decide(0, 12, look=2) is StopReason.CLEARED


def test_an_undecided_campaign_at_the_last_look_is_exhausted_not_cleared() -> None:
    rule = StoppingRule(alpha=0.05, max_looks=2, futility=0.5)
    assert rule.decide(0, 2, look=2) is StopReason.EXHAUSTED


def test_min_effect_raises_the_bar_for_calling_something_causal() -> None:
    strict = StoppingRule(alpha=0.05, max_looks=1, min_effect=0.4)
    assert strict.decide(1, 100, look=1) is StopReason.CLEARED
    assert StoppingRule(alpha=0.05, max_looks=1).decide(1, 100, look=1) is StopReason.CAUSAL


def test_look_must_be_one_based() -> None:
    with pytest.raises(ValueError):
        StoppingRule().decide(1, 2, look=0)
