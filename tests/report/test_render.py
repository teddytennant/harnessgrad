from __future__ import annotations

import re

from harnessgrad.report import (
    M1Result,
    abbreviations,
    basis_table,
    caveat_table,
    confusion_table,
    coverage_table,
    decisions_table,
    exoneration_table,
    headline,
    kind_table,
    probe_table,
    rule_out_table,
    summary_table,
    to_text,
    top_confusions_table,
)
from harnessgrad.types import ComponentKind


def test_the_table_reads_in_a_terminal(campaign: M1Result) -> None:
    text = to_text(campaign, width=150)
    assert "Attribution against injected ground truth" in text
    assert "structural only" in text
    assert "full causal probe" in text
    assert "Confusion matrix" in text
    assert "Exonerations" in text
    # Nothing wider than the console it was told to use.
    assert max(len(line) for line in text.splitlines()) <= 150


def test_coverage_is_printed_before_accuracy(campaign: M1Result) -> None:
    """A reader who stops after the first table should still know what was damaged."""
    text = to_text(campaign, width=150)
    assert text.index("Coverage by mutator") < text.index(
        "Attribution against injected ground truth"
    )
    assert "Coverage by component kind" in text
    for row in campaign.mutator_coverage:
        assert row.label in text


def test_declines_and_inert_faults_are_separate_columns(campaign: M1Result) -> None:
    table = coverage_table(campaign)
    headers = [str(col.header) for col in table.columns]
    assert "declined" in headers
    assert "inert" in headers
    assert table.row_count == len(campaign.mutator_coverage)
    assert kind_table(campaign).row_count == len(campaign.kind_coverage)


def test_no_cross_benchmark_comparison_anywhere_in_the_output(campaign: M1Result) -> None:
    """Another paper's score under a row of this table reads as a like-for-like win.

    It is not one. The conditions differ, a caption has no room to say how, and a
    comparison that needs a paragraph of conditions belongs in a document that has
    the paragraph. Names are checked against the whole render; the borrowed
    figures are checked against the captions only, since a measured value is free
    to land on 14.2 by itself.
    """
    text = to_text(campaign, width=150)
    for name in ("Who&When", "Who and When", "AHE", "GEPA", "Harbor"):
        assert name not in text

    captions = [str(t.caption) for t in (summary_table(campaign), coverage_table(campaign))]
    captions += [
        str(t.caption) for t in (kind_table(campaign), confusion_table(campaign, "causal"))
    ]
    for figure in ("53.5", "14.2", "11.1", "5.4"):
        assert not any(figure in caption for caption in captions)


def test_every_rate_in_the_summary_has_its_count_beside_it(campaign: M1Result) -> None:
    table = summary_table(campaign)
    headers = [str(col.header) for col in table.columns]
    # Each accuracy sits immediately to the right of the count it divides by.
    assert headers[1:5] == ["situations", "situation", "n", "component"]
    assert "gated n" in headers
    assert "reachable" in headers
    assert table.row_count == len(campaign.metrics)


def test_the_summary_carries_the_strict_score_next_to_the_wide_one(
    campaign: M1Result,
) -> None:
    """Measured 16.7% / 25.0% / 66.7% over 24 situations, against 38.8% / 47.5% / 84.5%.

    The pair column is a fault-multiplicity-weighted average. Printing it without
    the count of decisions under it lets a reader quote 84.5% as if the campaign
    had asked 394 questions, and it asked 24.
    """
    text = to_text(campaign, width=150)
    for arm in campaign.metrics:
        assert f"{arm.situation_accuracy:.1%}" in text
        assert f"{arm.component_accuracy:.1%}" in text
        assert arm.situations < arm.n_pairs


def test_the_decisions_table_states_both_denominators_and_the_mixed_count(
    campaign: M1Result,
) -> None:
    """Measured 24 situations against 394 pairs, mixed 0 / 2 / 0 by arm.

    mixed is the evidence for the collapse. At zero the arm answered a recurring
    situation the same way every time, so the extra pairs carried no decision, and
    the pair denominator is repetition rather than support.
    """
    table = decisions_table(campaign)
    assert table is not None
    headers = [str(col.header) for col in table.columns]
    assert headers == ["arm", "situations", "per situation", "mixed", "pairs", "per pair"]
    assert table.row_count == len(campaign.metrics)

    text = to_text(campaign, width=150)
    assert text.index("How many decisions") < text.index("Attribution against injected ground")
    for arm in campaign.metrics:
        assert arm.situation_mixed <= arm.situations
    assert campaign.metrics_for("causal").situation_mixed == 0


def test_the_structural_arm_is_scored_on_its_rule_out(campaign: M1Result) -> None:
    table = rule_out_table(campaign)
    assert table is not None
    headers = [str(col.header) for col in table.columns]
    assert "claim precision" in headers
    assert "violation rate" in headers
    assert "working set" in headers
    text = to_text(campaign, width=150)
    assert "Structural prior, rule-out and working set" in text


def test_the_probe_spend_table_reports_trials(campaign: M1Result) -> None:
    table = probe_table(campaign)
    assert table is not None
    headers = [str(col.header) for col in table.columns]
    assert "trials" in headers
    assert "trials/blame" in headers


def test_the_basis_table_separates_the_probe_from_the_prior(campaign: M1Result) -> None:
    table = basis_table(campaign)
    assert table is not None
    assert table.row_count == len(campaign.blame_basis)
    text = to_text(campaign, width=150)
    assert "What settled each blame" in text
    assert "prior broke a tie among equal flippers" in text


def test_the_exoneration_table_states_what_it_rests_on(campaign: M1Result) -> None:
    table = exoneration_table(campaign)
    assert table is not None
    headers = [str(col.header) for col in table.columns]
    assert "clusters" in headers
    assert "culprit probed" in headers
    text = to_text(campaign, width=150)
    audit = campaign.exoneration
    assert audit is not None
    assert f"{audit.false_exonerations}/{audit.clusters_probing_truth}" in text


def test_the_caveats_print_before_the_numbers(campaign: M1Result) -> None:
    table = caveat_table(campaign)
    assert table is not None
    assert table.row_count == len(campaign.caveats)
    text = to_text(campaign, width=150)
    assert text.index("Read these before the numbers") < text.index(
        "Attribution against injected ground truth"
    )


def test_the_confusion_matrix_has_one_table_per_arm(campaign: M1Result) -> None:
    for arm in ("structural", "reflective", "causal"):
        table = confusion_table(campaign, arm)
        assert table.row_count == len({row.truth for row in campaign.confusion_for(arm)})


def test_no_two_component_kinds_share_an_abbreviation() -> None:
    """meta and middleware both used to render as `m:`, skill and subagent as `s:`.

    The README tells a reader to read the causal arm's misses off this matrix, so
    two kinds under one label sends them to the wrong row. The map covers the
    whole taxonomy rather than the kinds one run damaged, so a kind keeps its
    abbreviation between runs.
    """
    short = abbreviations([kind.value for kind in ComponentKind])
    assert len(set(short.values())) == len(short)
    assert short["meta"] != short["middleware"]
    assert short["skill"] != short["subagent"]
    assert short["memory_policy"] == "mp"


def test_the_matrix_labels_and_spells_out_its_own_abbreviations(campaign: M1Result) -> None:
    table = confusion_table(campaign, "causal")
    caption = str(table.caption)
    short = abbreviations([kind.value for kind in ComponentKind])
    kinds = {row.truth.partition(":")[0] for row in campaign.confusion_for("causal")}
    for kind in kinds:
        assert f"{short[kind]} is {kind}" in caption
    headers = [str(col.header) for col in table.columns][1:]
    assert len(set(headers)) == len(headers)


def test_the_matrix_says_which_unit_its_cells_count(campaign: M1Result) -> None:
    """The accuracy table divides by 394 pairs and the matrix cells sum to 241 clusters.

    Two units, printed one under the other, and neither caption used to name its
    own. A reader adding up a matrix row and comparing it to the accuracy
    denominator was comparing different things.
    """
    causal = campaign.metrics_for("causal")
    caption = str(confusion_table(campaign, "causal").caption)
    total = sum(row.count for row in campaign.confusion_for("causal"))
    assert total == causal.clusters != causal.n_pairs
    assert f"cells count clustered failures, {total} of them" in caption
    assert f"{causal.n_pairs} cluster-task pairs" in caption
    assert f"{causal.situations} situations" in caption
    assert f"clustered failures, {campaign.clusters} of them" in str(
        summary_table(campaign).caption
    )


def test_the_largest_confusions_are_listed_for_a_narrow_terminal(campaign: M1Result) -> None:
    """A fifteen component matrix is unreadable at eighty columns, so the list exists."""
    table = top_confusions_table(campaign, limit=3)
    assert table is not None
    assert table.row_count <= 3 * len(campaign.metrics)
    text = to_text(campaign, width=80)
    assert "Largest confusions" in text
    assert max(len(line) for line in text.splitlines()) <= 80


def test_the_headline_quotes_a_probing_arm_on_what_its_probe_decided(
    campaign: M1Result,
) -> None:
    text = headline(campaign)
    assert "structural only" in text and "full causal probe" in text
    decided = campaign.decided_by_probe("causal")
    causal = campaign.metrics_for("causal")
    assert decided is not None
    assert (
        f"{decided.situation_accuracy:.1%} of the {decided.situations} situations "
        f"its probe decided" in text
    )
    assert f"{decided.accuracy:.1%} of the {decided.pairs} pairs those recur over" in text
    assert f"full causal probe {causal.component_accuracy:.1%} of {causal.n_pairs}" in text
    assert f"structural only {campaign.metrics_for('structural').component_accuracy:.1%}" in text


def test_no_percentage_in_the_headline_is_printed_without_its_denominator(
    campaign: M1Result,
) -> None:
    """The whole point of the headline, asserted against the text rather than trusted.

    Every score this report prints is per situation or per pair, and the two are
    17 points apart on the probe-decided row. So the rule is that a percentage
    never appears without the count it is over, which is what stops any one number
    being lifted out of the report and quoted on its own.
    """
    text = headline(campaign)
    percentages = re.findall(r"\d+\.\d%(?: of (?:the )?\d+)?", text)
    assert percentages
    for quoted in percentages:
        assert " of " in quoted, f"{quoted!r} has no denominator in: {text}"

    # And the largest number in the report is on the same line as its strict twin.
    decided = campaign.decided_by_probe("causal")
    assert decided is not None
    assert decided.situations < decided.pairs
    line = next(ln for ln in text.splitlines() if f"of the {decided.pairs} pairs" in ln)
    assert f"of the {decided.situations} situations" in line
    assert decided.situation_accuracy < decided.accuracy


def test_the_basis_table_carries_both_denominators(campaign: M1Result) -> None:
    """The probe-decided row is the causal number, so it gets the same two units.

    It used to be pairs only, which made the largest percentage in the report the
    only one a reader could quote without an independent-decision count beside it.
    """
    table = basis_table(campaign)
    assert table is not None
    headers = [str(col.header) for col in table.columns]
    assert headers.index("situations") < headers.index("pairs")
    assert headers.index("per situation") < headers.index("per pair")

    rows = campaign.basis_for("causal")
    # The bases partition the arm's situations, same as they partition its pairs.
    causal = campaign.metrics_for("causal")
    assert sum(r.situations for r in rows) == causal.situations
    assert sum(r.situation_hits for r in rows) == causal.situation_hits

    text = to_text(campaign, width=150)
    for row in rows:
        assert f"{row.situation_accuracy:.1%} of {row.situations}" in text


def test_the_headline_leads_with_the_stricter_denominator(campaign: M1Result) -> None:
    """Measured 66.7% of 24 situations on the first line, 84.5% of 394 pairs on the second.

    Both are legitimate and neither can be lifted out alone: the strict one leads,
    the wide one follows with the sentence that says what its denominator is made
    of. An earlier version printed only the wide one.
    """
    lines = headline(campaign).splitlines()
    causal = campaign.metrics_for("causal")
    assert lines[0].startswith("component level, one score per situation:")
    assert f"full causal probe {causal.situation_accuracy:.1%} of {causal.situations}" in lines[0]
    assert f"{causal.component_accuracy:.1%} of {causal.n_pairs}" in lines[1]
    assert f"those {causal.situations} situations recurring" in lines[1]
    assert f"{causal.component_accuracy:.1%}" not in lines[0]


def test_the_headline_leads_the_rendered_report(campaign: M1Result) -> None:
    text = to_text(campaign, width=150)
    assert text.startswith("component level, one score per situation:")


def test_an_empty_result_still_renders() -> None:
    empty = M1Result(environment="none", diagnoser="none")
    assert headline(empty) == "no arms ran"
    assert to_text(empty)
    assert rule_out_table(empty) is None
    assert probe_table(empty) is None
    assert caveat_table(empty) is None
    assert decisions_table(empty) is None
