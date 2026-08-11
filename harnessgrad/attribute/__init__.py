"""Credit assignment: a free prior, one diagnoser call, and a measured counterfactual."""

from harnessgrad.attribute.engine import AttributionEngine, AttributionReport, EngineWeights
from harnessgrad.attribute.probe import (
    BaselineOutcome,
    BaselineStore,
    CounterfactualProber,
    ProbeCampaign,
    expected_replay_cost,
    required_baseline_pass,
)
from harnessgrad.attribute.reflective import (
    Hypothesis,
    HypothesisParseError,
    LiteLLMClient,
    LLMClient,
    RankerOutput,
    ReflectiveRanker,
    parse_hypotheses,
)
from harnessgrad.attribute.stats import StoppingRule, StopReason, wilson_interval, z_critical
from harnessgrad.attribute.structural import StructuralAttributor, focus_span_id

__all__ = [
    "AttributionEngine",
    "AttributionReport",
    "BaselineOutcome",
    "BaselineStore",
    "CounterfactualProber",
    "EngineWeights",
    "Hypothesis",
    "HypothesisParseError",
    "LLMClient",
    "LiteLLMClient",
    "ProbeCampaign",
    "RankerOutput",
    "ReflectiveRanker",
    "StopReason",
    "StoppingRule",
    "StructuralAttributor",
    "expected_replay_cost",
    "focus_span_id",
    "parse_hypotheses",
    "required_baseline_pass",
    "wilson_interval",
    "z_critical",
]
