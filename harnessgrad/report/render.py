"""Terminal rendering for the M1 result.

Numbers only. No cross-benchmark comparison lives here: putting another paper's
score under a row of this table invites reading the two as commensurable, and
they are not, because the conditions differ and a caption has no room to say how.

Every rate is printed next to the count it divides by, and coverage comes before
accuracy, because accuracy over the faults a campaign happened to build is a
different claim from accuracy over the faults it planned.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from rich.console import Console
from rich.table import Table

from harnessgrad.report.attribution import BASIS_LABEL, M1Result
from harnessgrad.types import BlameBasis, ComponentKind

__all__ = [
    "abbreviations",
    "basis_table",
    "caveat_table",
    "confusion_table",
    "coverage_table",
    "decisions_table",
    "exoneration_table",
    "headline",
    "kind_table",
    "probe_table",
    "render",
    "rule_out_table",
    "summary_table",
    "to_text",
    "top_confusions_table",
]

_ARM_LABEL = {
    "structural": "structural only",
    "reflective": "reflective only",
    "causal": "full causal probe",
}


def headline(result: M1Result) -> str:
    """The three denominators, strictest first, each with its count attached.

    Strictest first because the campaign asks the same question many times and a
    per-pair average is weighted by how often each question came round rather
    than by how many questions there were. The per-pair line is still printed
    directly under it, and a probing arm still gets quoted on the blames its own
    probe separated, so all three are readable together and none of them can be
    lifted out of the report on its own.
    """
    m = result.metrics
    if not m:
        return "no arms ran"

    situations = [
        f"{_ARM_LABEL.get(arm.arm, arm.arm)} {arm.situation_accuracy:.1%} of {arm.situations}"
        for arm in m
    ]
    pairs = [
        f"{_ARM_LABEL.get(arm.arm, arm.arm)} {arm.component_accuracy:.1%} of {arm.n_pairs}"
        for arm in m
    ]
    lines = ["component level, one score per situation: " + ", ".join(situations)]
    if any(arm.situations < arm.n_pairs for arm in m):
        lines.append(
            "the same blames per cluster-task pair: "
            + ", ".join(pairs)
            + f". A situation is one (cluster, damaged component); the {m[0].n_pairs} pairs are "
            f"those {m[0].situations} situations recurring, so this line weights a decision by "
            "how many faults landed on it."
        )
    else:
        lines = ["component level: " + ", ".join(pairs)]

    for arm in m:
        decided = result.decided_by_probe(arm.arm)
        if decided is None or decided.pairs == arm.n_pairs:
            continue
        rest = [
            f"{BASIS_LABEL[row.basis]} {row.hits}/{row.pairs}"
            for row in result.basis_for(arm.arm)
            if row.basis != BlameBasis.PROBE.value
        ]
        label = _ARM_LABEL.get(arm.arm, arm.arm)
        # Both units again, and the situation one first. This line carries the
        # largest number in the report, so it is the one most likely to be lifted
        # out of it, and a per-pair figure on its own is the thing this report
        # refuses to hand anybody.
        lines.append(
            f"{label} is {decided.situation_accuracy:.1%} of the {decided.situations} situations "
            f"its probe decided, {decided.accuracy:.1%} of the {decided.pairs} pairs those recur "
            f"over; the rest went to the free prior, " + ", ".join(rest)
        )
    return "\n".join(lines)


def decisions_table(result: M1Result) -> Table | None:
    """The pair denominator taken apart, because it is mostly repetition.

    Printed before the accuracy table rather than after it. A reader who stops
    here has the strict number and knows what the wide one is made of, which is
    the opposite of the failure mode this table exists for.
    """
    if not result.metrics:
        return None
    table = Table(
        title="How many decisions the accuracy below is averaging",
        caption=(
            "a situation is one (cluster, damaged component). The campaign re-presents it once "
            "per fault that produced it, and an arm reading the same inputs answers the same "
            "way, so situations count decisions and pairs count how often each decision came "
            "round. A situation scores as a hit only if the arm was right every time it "
            "recurred. mixed counts the situations answered both ways, which is the evidence "
            "for whether the repeats carried anything: at mixed 0 the pair column is one "
            "decision per situation, multiplied."
        ),
        caption_justify="left",
    )
    table.add_column("arm", style="bold")
    table.add_column("situations", justify="right")
    table.add_column("per situation", justify="right")
    table.add_column("mixed", justify="right")
    table.add_column("pairs", justify="right")
    table.add_column("per pair", justify="right")
    for arm in result.metrics:
        table.add_row(
            _ARM_LABEL.get(arm.arm, arm.arm),
            str(arm.situations),
            f"{arm.situation_accuracy:.1%}",
            str(arm.situation_mixed),
            str(arm.n_pairs),
            f"{arm.component_accuracy:.1%}",
        )
    return table


def summary_table(result: M1Result) -> Table:
    table = Table(
        title="Attribution against injected ground truth",
        caption=(
            "situation: the arm named the damaged component every time this (cluster, damaged "
            "component) came round, over the distinct situations, which is one score per "
            "decision. component: the same, over cluster-task pairs, so a situation many "
            "faults reproduced counts many times. Both are over every blame however it was "
            "settled, which for a probing arm is not its causal number; see what settled each "
            "blame below. gated: the pair score over clusters with three or more distinct "
            "tasks. reachable: the damaged component was on the candidate list at all, which "
            "is this arm's ceiling. span: the shared localizer named the span where the damage "
            "first changed behaviour. step: component and span both right. n is cluster-task "
            "pairs; span n drops the pairs whose failing check is tied to no span, since "
            f"there is no span there to predict. The confusion matrices below count neither "
            f"unit: their cells are clustered failures, {result.clusters} of them."
        ),
        caption_justify="left",
    )
    table.add_column("arm", style="bold")
    table.add_column("situations", justify="right")
    table.add_column("situation", justify="right")
    table.add_column("n", justify="right")
    table.add_column("component", justify="right")
    table.add_column("gated", justify="right")
    table.add_column("gated n", justify="right")
    table.add_column("top 3", justify="right")
    table.add_column("MRR", justify="right")
    table.add_column("reachable", justify="right")
    table.add_column("span", justify="right")
    table.add_column("step", justify="right")
    table.add_column("span n", justify="right")
    table.add_column("rollouts/cluster", justify="right")
    table.add_column("calls", justify="right")

    for arm in result.metrics:
        table.add_row(
            _ARM_LABEL.get(arm.arm, arm.arm),
            str(arm.situations),
            f"{arm.situation_accuracy:.1%}",
            str(arm.n_pairs),
            f"{arm.component_accuracy:.1%}",
            f"{arm.gated_component_accuracy:.1%}" if arm.gated_pairs else "-",
            str(arm.gated_pairs),
            f"{arm.top3_accuracy:.1%}",
            f"{arm.mrr:.3f}",
            f"{arm.reachable:.1%}",
            f"{arm.span_accuracy:.1%}" if arm.span_labeled else "-",
            f"{arm.step_accuracy:.1%}" if arm.span_labeled else "-",
            str(arm.span_labeled),
            f"{arm.rollouts_per_cluster:.1f}",
            str(arm.llm_calls),
        )
    return table


def coverage_table(result: M1Result) -> Table:
    """Per mutator. Declined and inert are different failures and are kept apart."""
    table = Table(
        title="Coverage by mutator",
        caption=(
            "declined: the mutator read the component text and had nothing to change. "
            "inert: it changed the text and no task noticed. live: at least one task failed "
            "under it, which is the only kind of fault the table above is scored on."
        ),
        caption_justify="left",
    )
    table.add_column("mutator", style="bold")
    table.add_column("planned", justify="right")
    table.add_column("declined", justify="right")
    table.add_column("built", justify="right")
    table.add_column("inert", justify="right")
    table.add_column("live", justify="right")
    table.add_column("live rate", justify="right")
    table.add_column("components hit", justify="right")

    for row in result.mutator_coverage:
        style = "" if row.live else "dim"
        cells = [
            row.label,
            str(row.planned),
            str(row.declined),
            str(row.built),
            str(row.inert),
            str(row.live),
            f"{row.live_rate:.0%}",
            f"{row.components_live}/{row.components}",
        ]
        table.add_row(*cells, style=style)
    return table


def kind_table(result: M1Result) -> Table:
    table = Table(
        title="Coverage by component kind",
        caption=(
            f"{result.kinds_live} of {result.kinds_total} kinds in this harness took a live "
            f"fault, out of {result.taxonomy_kinds} kinds in the taxonomy. A kind with no "
            f"live fault contributes nothing to the accuracy table."
        ),
        caption_justify="left",
    )
    table.add_column("kind", style="bold")
    table.add_column("planned", justify="right")
    table.add_column("declined", justify="right")
    table.add_column("built", justify="right")
    table.add_column("inert", justify="right")
    table.add_column("live", justify="right")
    table.add_column("components hit", justify="right")

    for row in result.kind_coverage:
        style = "" if row.live else "dim"
        table.add_row(
            row.label,
            str(row.planned),
            str(row.declined),
            str(row.built),
            str(row.inert),
            str(row.live),
            f"{row.components_live}/{row.components}",
            style=style,
        )
    return table


def rule_out_table(result: M1Result) -> Table | None:
    """The structural prior scored on what SPEC section 5 claims for it."""
    audit = result.rule_out
    if audit is None:
        return None
    table = Table(
        title="Structural prior, rule-out and working set",
        caption=(
            "a claim is one component the mask says provably could not have caused the spans "
            "on the causal path. Exactly one component per cluster is guilty, so claim-level "
            "precision is generous and the violation rate is the number that bites. "
            "unreachable counts clusters where the damaged component never became a candidate."
        ),
        caption_justify="left",
    )
    table.add_column("clusters", justify="right")
    table.add_column("universe", justify="right")
    table.add_column("working set", justify="right")
    table.add_column("reduction", justify="right")
    table.add_column("claims", justify="right")
    table.add_column("false claims", justify="right")
    table.add_column("claim precision", justify="right")
    table.add_column("violation rate", justify="right")
    table.add_column("unreachable", justify="right")
    table.add_row(
        str(audit.clusters),
        f"{audit.mean_universe:.1f}",
        f"{audit.mean_working_set:.1f}",
        f"{audit.reduction:.1%}",
        str(audit.claims),
        str(audit.false_claims),
        f"{audit.precision:.2%}",
        f"{audit.violation_rate:.1%}",
        f"{audit.truth_unranked}/{audit.clusters}",
    )
    return table


def probe_table(result: M1Result) -> Table | None:
    """What the causal arm bought. Trials sit next to the attribution they support."""
    rows = [m for m in result.metrics if m.trials or m.rollouts]
    if not rows:
        return None
    table = Table(
        title="Probe spend, and how much of the arm it actually paid for",
        caption=(
            "trials/blame is the number of counterfactual trials bought on the component the "
            "arm went on to blame, averaged over the clusters where it bought any. Trials are "
            "what the arm spent, not what it learned: the table below splits the same clusters "
            "by whether those trials settled anything."
        ),
        caption_justify="left",
    )
    table.add_column("arm", style="bold")
    table.add_column("clusters", justify="right")
    table.add_column("trials", justify="right")
    table.add_column("blame measured", justify="right")
    table.add_column("trials/blame", justify="right")
    table.add_column("rollouts", justify="right")
    for arm in rows:
        table.add_row(
            _ARM_LABEL.get(arm.arm, arm.arm),
            str(arm.clusters),
            str(arm.trials),
            f"{arm.blame_measured}/{arm.clusters}",
            f"{arm.trials_per_blame:.1f}",
            f"{arm.rollouts:.1f}",
        )
    return table


def basis_table(result: M1Result) -> Table | None:
    """Accuracy split by what settled the blame, which is the causal number's fine print."""
    if not result.blame_basis:
        return None
    table = Table(
        title="What settled each blame",
        caption=(
            "a blame is causal only on the first row. On the second, two or more candidates "
            "flipped at the identical top rate, which is one measurement and not a ranking, so "
            "the free structural prior chose between them. The third is the clusters where no "
            "intervention reproduced the failure at all and the fourth is the blames no trial "
            "was ever bought on. Only the first row's accuracy is the probe's, and it is the "
            "largest number in this report, so it carries both denominators like every other "
            "score here: per situation counts the decisions, per pair counts how often each one "
            "came round."
        ),
        caption_justify="left",
    )
    table.add_column("arm", style="bold")
    table.add_column("settled by")
    table.add_column("clusters", justify="right")
    table.add_column("situations", justify="right")
    table.add_column("per situation", justify="right")
    table.add_column("pairs", justify="right")
    table.add_column("per pair", justify="right")
    for row in result.blame_basis:
        table.add_row(
            _ARM_LABEL.get(row.arm, row.arm),
            BASIS_LABEL.get(row.basis, row.basis),
            str(row.clusters),
            str(row.situations),
            _share(row.situation_accuracy, row.situations),
            str(row.pairs),
            _share(row.accuracy, row.pairs),
        )
    return table


def _share(rate: float, n: int) -> str:
    """A percentage of nothing is not zero percent, it is nothing."""
    return f"{rate:.1%} of {n}" if n else "-"


def _stem(kind: str, width: int) -> str:
    """First `width` letters of the leading word, then one letter per word after it."""
    head, *rest = kind.split("_")
    return head[:width] + "".join(part[0] for part in rest)


def abbreviations(kinds: Sequence[str]) -> dict[str, str]:
    """A short form per component kind, widened until no two collide.

    Initials alone are not enough: `meta` and `middleware` both start with m,
    `skill` and `subagent` both with s, and a matrix that renders both as `m:`
    tells a reader to look at the wrong row. Colliding kinds take one more letter
    of their first word until they separate, and the input is the whole taxonomy
    rather than the kinds this run happened to damage, so the same kind gets the
    same abbreviation in every run.
    """
    short = {kind: _stem(kind, 1) for kind in kinds}
    for width in range(2, 1 + max((len(k) for k in kinds), default=1)):
        seen: dict[str, int] = {}
        for form in short.values():
            seen[form] = seen.get(form, 0) + 1
        clashing = {form for form, n in seen.items() if n > 1}
        if not clashing:
            break
        short = {
            kind: _stem(kind, width) if form in clashing else form for kind, form in short.items()
        }
    return short


def _abbreviations(result: M1Result) -> dict[str, str]:
    kinds = {kind.value for kind in ComponentKind}
    for row in result.confusion:
        kinds.add(row.truth.partition(":")[0])
        kinds.add(row.blamed.partition(":")[0])
    return abbreviations(sorted(kinds))


def _short(cid: str, short: Mapping[str, str]) -> str:
    kind, _, name = cid.partition(":")
    return f"{short.get(kind, kind)}:{name}"


def _key(cids: Sequence[str], short: Mapping[str, str]) -> str:
    """Spell out the abbreviations a table actually used."""
    kinds = sorted({cid.partition(":")[0] for cid in cids})
    return ", ".join(f"{short.get(kind, kind)} is {kind}" for kind in kinds)


def confusion_table(result: M1Result, arm: str) -> Table:
    rows = result.confusion_for(arm)
    truths = sorted({row.truth for row in rows})
    blames = sorted({row.blamed for row in rows})
    counts = {(row.truth, row.blamed): row.count for row in rows}
    short = _abbreviations(result)
    metrics = next((m for m in result.metrics if m.arm == arm), None)

    unit = f"cells count clustered failures, {sum(row.count for row in rows)} of them"
    if metrics is not None:
        unit += (
            f", not the {metrics.n_pairs} cluster-task pairs in the accuracy table and not the "
            f"{metrics.situations} situations beside them"
        )
    table = Table(
        title=f"Confusion matrix, {_ARM_LABEL.get(arm, arm)}",
        caption=(
            f"rows are the component that was damaged, columns are the component blamed; "
            f"{unit}. Kinds: {_key(truths + blames, short)}."
        ),
        caption_justify="left",
    )
    table.add_column("damaged \\ blamed", style="bold")
    for blamed in blames:
        table.add_column(_short(blamed, short), justify="right")
    for truth in truths:
        cells = []
        for blamed in blames:
            n = counts.get((truth, blamed), 0)
            style = "green" if truth == blamed else "red"
            cells.append(f"[{style}]{n}[/{style}]" if n else "-")
        table.add_row(_short(truth, short), *cells)
    return table


def top_confusions_table(result: M1Result, limit: int = 6) -> Table | None:
    """The matrix is unreadable in an eighty column terminal once a harness has
    fifteen components, so the largest mistakes also get a list."""
    rows = [row for row in result.confusion if row.truth != row.blamed]
    if not rows:
        return None
    short = _abbreviations(result)
    table = Table(
        title=f"Largest confusions, top {limit} per arm",
        caption=(
            "the same numbers as the matrices below, in the shape a narrow terminal can read. "
            "n counts clustered failures, not the cluster-task pairs the accuracy table divides "
            "by."
        ),
        caption_justify="left",
    )
    table.add_column("arm", style="bold")
    table.add_column("damaged")
    table.add_column("blamed")
    table.add_column("n", justify="right")
    for metrics in result.metrics:
        worst = sorted(
            (r for r in rows if r.arm == metrics.arm),
            key=lambda r: (-r.count, r.truth, r.blamed),
        )
        for row in worst[:limit]:
            table.add_row(
                _ARM_LABEL.get(row.arm, row.arm),
                _short(row.truth, short),
                _short(row.blamed, short),
                str(row.count),
            )
    return table


def exoneration_table(result: M1Result) -> Table | None:
    audit = result.exoneration
    if audit is None:
        return None
    table = Table(
        title=f"Exonerations, {_ARM_LABEL.get(audit.arm, audit.arm)}",
        caption=(
            "precision divides over every clearance, most of which name a component that was "
            "never a suspect, so it flatters. The rate on the right is the one that can be "
            "wrong: it only counts clusters where the probe actually bought trials on the "
            "component that was damaged."
        ),
        caption_justify="left",
    )
    table.add_column("clusters", justify="right")
    table.add_column("clusters clearing", justify="right")
    table.add_column("cleared", justify="right")
    table.add_column("precision", justify="right")
    table.add_column("culprit probed", justify="right")
    table.add_column("culprit cleared", justify="right")
    table.add_row(
        str(audit.clusters),
        str(audit.clusters_clearing),
        str(audit.cleared),
        _share(audit.precision, audit.cleared),
        str(audit.clusters_probing_truth),
        f"{audit.false_exonerations}/{audit.clusters_probing_truth}",
    )
    return table


def caveat_table(result: M1Result) -> Table | None:
    """Advantages and defects the run detected in itself, one row each."""
    if not result.caveats:
        return None
    table = Table(
        title="Read these before the numbers",
        caption="each row is derived from the run, not written down alongside it",
        caption_justify="left",
    )
    table.add_column("arm", style="bold")
    table.add_column("caveat", style="bold")
    table.add_column("detail")
    for caveat in result.caveats:
        table.add_row(_ARM_LABEL.get(caveat.arm, caveat.arm), caveat.label, caveat.detail)
    return table


def _preamble(result: M1Result) -> Sequence[str]:
    oracle = " (oracle, so its arm is a ceiling)" if result.oracle_probe else ""
    return [
        f"environment      {result.environment}",
        f"diagnoser        {result.diagnoser}",
        f"probe strategy   {result.probe_strategy or 'none, no arm bought a trial'}{oracle}",
        f"localizer        {result.localizer}, shared by every arm",
        f"damage seeds     {result.damage_seeds}",
        f"faults planned   {result.faults_planned}",
        f"faults built     {result.faults_built} "
        f"({result.faults_declined} declined by their mutator)",
        f"faults live      {result.faults_live} "
        f"({result.faults_inert} changed the text and no task noticed)",
        f"mutators         {result.mutators_live} of {result.mutators_total} landed a live fault",
        f"components       {len(result.components_damaged)} of {result.components_total} damaged, "
        f"{result.kinds_live} of {result.kinds_total} kinds",
        f"clusters         {result.clusters} scored, {result.clusters_distinct} of them distinct "
        f"({result.clusters_gated} cleared the consensus gate)",
        f"situations       {result.situations} distinct (cluster, damaged component) pairs, "
        f"which is how many separate decisions the accuracy table averages",
        f"probe budget     top {result.top_k} suspects per cluster",
        f"wall clock       {result.seconds:.1f}s",
    ]


def render(result: M1Result, console: Console | None = None) -> None:
    out = console or Console()
    out.print(headline(result))
    out.print()
    for line in _preamble(result):
        out.print(line)
    for coverage in (coverage_table(result), kind_table(result)):
        out.print()
        out.print(coverage)
    caveats = caveat_table(result)
    if caveats is not None:
        out.print()
        out.print(caveats)
    decisions = decisions_table(result)
    if decisions is not None:
        out.print()
        out.print(decisions)
    out.print()
    out.print(summary_table(result))
    optional: tuple[Table | None, ...] = (
        rule_out_table(result),
        probe_table(result),
        basis_table(result),
        exoneration_table(result),
        top_confusions_table(result),
    )
    for extra in optional:
        if extra is not None:
            out.print()
            out.print(extra)
    for arm in result.metrics:
        out.print()
        out.print(confusion_table(result, arm.arm))


def to_text(result: M1Result, width: int = 160) -> str:
    """The same output as a string, which is what a test can assert on."""
    console = Console(width=width, record=True, no_color=True, force_terminal=False)
    render(result, console)
    return console.export_text()
