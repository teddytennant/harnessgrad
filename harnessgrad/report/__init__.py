"""The M1 deliverable: attribution measured against injected ground truth.

`run_campaign()` produces the numbers, `render()` prints them. Both run offline
against the mock environment, which is what makes the whole thing a test.
"""

from harnessgrad.report.attribution import (
    ARMS,
    ArmMetrics,
    ArmResult,
    CampaignConfig,
    ConfusionRow,
    ExonerationAudit,
    M1Result,
    decisive_span,
    run_campaign,
)
from harnessgrad.report.render import (
    confusion_table,
    exoneration_table,
    headline,
    render,
    summary_table,
    to_text,
)
from harnessgrad.report.standin import CallCounter, KeywordDiagnoser

__all__ = [
    "ARMS",
    "ArmMetrics",
    "ArmResult",
    "CallCounter",
    "CampaignConfig",
    "ConfusionRow",
    "ExonerationAudit",
    "KeywordDiagnoser",
    "M1Result",
    "confusion_table",
    "decisive_span",
    "exoneration_table",
    "headline",
    "render",
    "run_campaign",
    "summary_table",
    "to_text",
]
