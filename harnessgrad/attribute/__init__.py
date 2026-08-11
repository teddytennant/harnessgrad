"""Credit assignment: a free prior, one diagnoser call, and a measured counterfactual."""

from harnessgrad.attribute.engine import (
    AttributionEngine,
    AttributionReport,
    DamageProbe,
    EngineWeights,
    ProbeStrategy,
    RestoreProbe,
)
from harnessgrad.attribute.probe import (
    BaselineOutcome,
    BaselineStore,
    CheckOutcome,
    CounterfactualProber,
    ProbeCampaign,
    ProbeObjective,
    TaskOutcome,
    expected_replay_cost,
    reference_harness,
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
from harnessgrad.attribute.stats import (
    MIN_CAUSAL_EFFECT,
    MIN_CAUSAL_TRIALS,
    StoppingRule,
    StopReason,
    wilson_interval,
    z_critical,
)
from harnessgrad.attribute.structural import StructuralAttributor, focus_span_id

__all__ = [
    "MIN_CAUSAL_EFFECT",
    "MIN_CAUSAL_TRIALS",
    "AttributionEngine",
    "AttributionReport",
    "BaselineOutcome",
    "BaselineStore",
    "CheckOutcome",
    "CounterfactualProber",
    "DamageProbe",
    "EngineWeights",
    "Hypothesis",
    "HypothesisParseError",
    "LLMClient",
    "LiteLLMClient",
    "ProbeCampaign",
    "ProbeObjective",
    "ProbeStrategy",
    "RankerOutput",
    "ReflectiveRanker",
    "RestoreProbe",
    "StopReason",
    "StoppingRule",
    "StructuralAttributor",
    "TaskOutcome",
    "expected_replay_cost",
    "focus_span_id",
    "parse_hypotheses",
    "reference_harness",
    "required_baseline_pass",
    "wilson_interval",
    "z_critical",
]
