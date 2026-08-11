"""Wilson intervals and the stopping rule the prober peeks with.

Every number the causal layer reports comes from here, so this module owns the
two decisions that make a probe a measurement instead of an anecdote: how wide
the interval is, and when it is allowed to stop buying rollouts.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum

from harnessgrad._native import load
from harnessgrad.types import DEFAULT_ALPHA, ProbeBudget

# scipy and statsmodels are C extensions, so they go through the loader shim.
norm = load("scipy.stats").norm
proportion_confint = load("statsmodels.stats.proportion").proportion_confint

__all__ = [
    "StopReason",
    "StoppingRule",
    "wilson_interval",
    "z_critical",
]


def z_critical(alpha: float) -> float:
    """Two-sided normal critical value. Public because the stopping rule splits alpha."""
    if not 0.0 < alpha < 1.0:
        raise ValueError("alpha must be in (0, 1)")
    return float(norm.ppf(1.0 - alpha / 2.0))


def wilson_interval(
    successes: int, trials: int, alpha: float = DEFAULT_ALPHA
) -> tuple[float, float]:
    """Score interval for a flip rate.

    Wilson and not Wald because probe counts are small and the interesting
    proportions sit at 0 and 1, where Wald produces bounds outside [0, 1] and
    covers badly. No trials means no information, so the answer is everything.

    One property worth stating out loud, because it changes how the stopping rule
    has to be written: the Wilson lower bound is above zero for any single
    success. "The interval separates from zero" is therefore a claim that at
    least one flip happened, not a strong claim about effect size.
    """
    if trials < 0:
        raise ValueError("trials must be non-negative")
    if not 0 <= successes <= trials:
        raise ValueError(f"successes {successes} out of range for {trials} trials")
    if trials == 0:
        return 0.0, 1.0
    low, high = proportion_confint(successes, trials, alpha=alpha, method="wilson")
    return max(0.0, float(low)), min(1.0, float(high))


class StopReason(StrEnum):
    """Why a probe campaign stopped, which is also what the campaign concluded."""

    CAUSAL = "causal"
    CLEARED = "cleared"
    CONTINUE = "continue"
    EXHAUSTED = "exhausted"


@dataclass(frozen=True)
class StoppingRule:
    """Repeated-look test on a flip rate, with the peeking correction attached.

    Looking after every seed round inflates the false positive rate, so alpha is
    split across the looks the budget allows. Bonferroni is conservative and it
    is exact under no assumptions, which is the right trade while the number of
    looks is three to five. mSPRT is the upgrade once the loop runs long.
    """

    alpha: float = DEFAULT_ALPHA
    max_looks: int = 3
    min_effect: float = 0.0
    futility: float = 0.5

    def __post_init__(self) -> None:
        if not 0.0 < self.alpha < 1.0:
            raise ValueError("alpha must be in (0, 1)")
        if self.max_looks < 1:
            raise ValueError("max_looks must be at least 1")
        if not 0.0 <= self.min_effect < self.futility <= 1.0:
            raise ValueError("need 0 <= min_effect < futility <= 1")

    @classmethod
    def from_budget(
        cls, budget: ProbeBudget, *, min_effect: float = 0.0, futility: float = 0.5
    ) -> StoppingRule:
        looks = budget.max_seeds_per_intervention - budget.min_seeds + 1
        return cls(
            alpha=budget.alpha, max_looks=max(1, looks), min_effect=min_effect, futility=futility
        )

    @property
    def look_alpha(self) -> float:
        return self.alpha / self.max_looks

    def interval(self, successes: int, trials: int) -> tuple[float, float]:
        return wilson_interval(successes, trials, self.look_alpha)

    def decide(self, successes: int, trials: int, look: int) -> StopReason:
        """Verdict after `look` rounds, 1-based.

        Cleared is the exoneration branch and it needs its own threshold: an
        interval whose upper bound is under `futility` rules out an effect big
        enough to be worth an edit, which is a real conclusion, while "we saw no
        flips" on its own is not.
        """
        if look < 1:
            raise ValueError("look is 1-based")
        low, high = self.interval(successes, trials)
        if low > self.min_effect:
            return StopReason.CAUSAL
        if high < self.futility:
            return StopReason.CLEARED
        if look >= self.max_looks:
            return StopReason.EXHAUSTED
        return StopReason.CONTINUE
