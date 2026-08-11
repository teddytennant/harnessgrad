from __future__ import annotations

import re

from harnessgrad.report import (
    M1Result,
    caveat_table,
    confusion_table,
    coverage_table,
    exoneration_table,
    headline,
    kind_table,
    probe_table,
    rule_out_table,
    summary_table,
    to_text,
    top_confusions_table,
)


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
    assert headers[1] == "n"
    assert "gated n" in headers
    assert "reachable" in headers
    assert table.row_count == len(campaign.metrics)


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
    assert "measured blame" in headers
    assert "guessed blame" in headers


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


def test_the_largest_confusions_are_listed_for_a_narrow_terminal(campaign: M1Result) -> None:
    """A fifteen component matrix is unreadable at eighty columns, so the list exists."""
    table = top_confusions_table(campaign, limit=3)
    assert table is not None
    assert table.row_count <= 3 * len(campaign.metrics)
    text = to_text(campaign, width=80)
    assert "Largest confusions" in text
    assert max(len(line) for line in text.splitlines()) <= 80


def test_the_headline_names_every_arm_and_its_sample_size(campaign: M1Result) -> None:
    line = headline(campaign)
    assert "structural only" in line and "full causal probe" in line
    assert re.search(r"over \d+ cluster-task pairs", line)


def test_an_empty_result_still_renders() -> None:
    empty = M1Result(environment="none", diagnoser="none")
    assert headline(empty) == "no arms ran"
    assert to_text(empty)
    assert rule_out_table(empty) is None
    assert probe_table(empty) is None
    assert caveat_table(empty) is None
