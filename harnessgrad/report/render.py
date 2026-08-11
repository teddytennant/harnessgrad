"""Terminal rendering for the M1 result. Numbers only, no interpretation."""

from __future__ import annotations

from collections.abc import Sequence

from rich.console import Console
from rich.table import Table

from harnessgrad.report.attribution import M1Result

__all__ = ["confusion_table", "headline", "render", "summary_table", "to_text"]

_ARM_LABEL = {
    "structural": "structural only",
    "reflective": "reflective only",
    "causal": "full causal probe",
}


def headline(result: M1Result) -> str:
    m = result.metrics
    if not m:
        return "no arms ran"
    parts = [f"{_ARM_LABEL.get(a.arm, a.arm)} {a.component_accuracy:.1%}" for a in m]
    return "component level: " + ", ".join(parts)


def summary_table(result: M1Result) -> Table:
    table = Table(
        title="Attribution against injected ground truth",
        caption=(
            "component level: the arm's top suspect is the component that was damaged. "
            "step level: that, and the span it localized to is the span where the damage "
            "first changed behaviour. Who&When measures 53.5% and 14.2% for LLM attribution."
        ),
        caption_justify="left",
    )
    table.add_column("arm", style="bold")
    table.add_column("component", justify="right")
    table.add_column("top 3", justify="right")
    table.add_column("MRR", justify="right")
    table.add_column("span", justify="right")
    table.add_column("step", justify="right")
    table.add_column("rollouts/cluster", justify="right")
    table.add_column("calls", justify="right")
    table.add_column("false exon.", justify="right")

    for arm in result.metrics:
        table.add_row(
            _ARM_LABEL.get(arm.arm, arm.arm),
            f"{arm.component_accuracy:.1%}",
            f"{arm.top3_accuracy:.1%}",
            f"{arm.mrr:.3f}",
            f"{arm.span_accuracy:.1%}",
            f"{arm.step_accuracy:.1%}",
            f"{arm.rollouts_per_cluster:.1f}",
            str(arm.llm_calls),
            str(arm.false_exonerations),
        )
    return table


def _short(cid: str) -> str:
    kind, _, name = cid.partition(":")
    initials = "".join(part[0] for part in kind.split("_"))
    return f"{initials}:{name}"


def confusion_table(result: M1Result, arm: str) -> Table:
    rows = result.confusion_for(arm)
    truths = sorted({row.truth for row in rows})
    blames = sorted({row.blamed for row in rows})
    counts = {(row.truth, row.blamed): row.count for row in rows}

    table = Table(
        title=f"Confusion matrix, {_ARM_LABEL.get(arm, arm)}",
        caption="rows are the component that was damaged, columns are the component blamed",
        caption_justify="left",
    )
    table.add_column("damaged \\ blamed", style="bold")
    for blamed in blames:
        table.add_column(_short(blamed), justify="right")
    for truth in truths:
        cells = []
        for blamed in blames:
            n = counts.get((truth, blamed), 0)
            style = "green" if truth == blamed else "red"
            cells.append(f"[{style}]{n}[/{style}]" if n else "-")
        table.add_row(_short(truth), *cells)
    return table


def exoneration_table(result: M1Result) -> Table | None:
    audit = result.exoneration
    if audit is None:
        return None
    table = Table(
        title=f"Exonerations, {_ARM_LABEL.get(audit.arm, audit.arm)}",
        caption="a false exoneration is the probe clearing the component that was damaged",
        caption_justify="left",
    )
    table.add_column("cleared", justify="right")
    table.add_column("correctly cleared", justify="right")
    table.add_column("false exonerations", justify="right")
    table.add_column("precision", justify="right")
    table.add_row(
        str(audit.cleared),
        str(audit.correctly_cleared),
        str(audit.false_exonerations),
        f"{audit.precision:.1%}",
    )
    return table


def _preamble(result: M1Result) -> Sequence[str]:
    return [
        f"environment      {result.environment}",
        f"diagnoser        {result.diagnoser}",
        f"damage seeds     {result.damage_seeds}",
        f"faults planned   {result.faults_planned}",
        f"faults built     {result.faults_built} "
        f"({result.faults_declined} declined by their mutator)",
        f"faults live      {result.faults_live} "
        f"({result.faults_inert} changed no outcome and produced no cluster)",
        f"clusters         {result.clusters} over {len(result.components_damaged)} components "
        f"({result.clusters_gated} cleared the consensus gate)",
        f"probe budget     top {result.top_k} suspects per cluster",
        f"wall clock       {result.seconds:.1f}s",
    ]


def render(result: M1Result, console: Console | None = None) -> None:
    out = console or Console()
    for line in _preamble(result):
        out.print(line)
    out.print()
    out.print(summary_table(result))
    for arm in result.metrics:
        out.print()
        out.print(confusion_table(result, arm.arm))
    audit = exoneration_table(result)
    if audit is not None:
        out.print()
        out.print(audit)


def to_text(result: M1Result, width: int = 160) -> str:
    """The same output as a string, which is what a test can assert on."""
    console = Console(width=width, record=True, no_color=True, force_terminal=False)
    render(result, console)
    return console.export_text()
