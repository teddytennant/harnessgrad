"""The M1 deliverable: attribution measured against injected ground truth.

`run_campaign()` produces the numbers, `render()` prints them. Both run offline
against the mock environment, which is what makes the whole thing a test.
"""

from harnessgrad.report.attribution import (
    ARMS,
    INJECTION_KIND,
    INVERSE_PROBE,
    LOCALIZER,
    ArmMetrics,
    ArmResult,
    CampaignConfig,
    Caveat,
    ConfusionRow,
    CoverageRow,
    ExonerationAudit,
    M1Result,
    RuleOutAudit,
    decisive_span,
    localize_span,
    run_campaign,
)
from harnessgrad.report.render import (
    caveat_table,
    confusion_table,
    coverage_table,
    exoneration_table,
    headline,
    kind_table,
    probe_table,
    render,
    rule_out_table,
    summary_table,
    to_text,
    top_confusions_table,
)
from harnessgrad.report.standin import CallCounter, KeywordDiagnoser

__all__ = [
    "ARMS",
    "INJECTION_KIND",
    "INVERSE_PROBE",
    "LOCALIZER",
    "ArmMetrics",
    "ArmResult",
    "CallCounter",
    "CampaignConfig",
    "Caveat",
    "ConfusionRow",
    "CoverageRow",
    "ExonerationAudit",
    "KeywordDiagnoser",
    "M1Result",
    "RuleOutAudit",
    "caveat_table",
    "confusion_table",
    "coverage_table",
    "decisive_span",
    "exoneration_table",
    "headline",
    "kind_table",
    "localize_span",
    "probe_table",
    "render",
    "rule_out_table",
    "run_campaign",
    "summary_table",
    "to_text",
    "top_confusions_table",
]
