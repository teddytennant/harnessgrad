from __future__ import annotations

from harnessgrad.report import M1Result, confusion_table, headline, summary_table, to_text


def test_the_table_reads_in_a_terminal(campaign: M1Result) -> None:
    text = to_text(campaign, width=150)
    assert "Attribution against injected ground truth" in text
    assert "structural only" in text
    assert "full causal probe" in text
    assert "Confusion matrix" in text
    assert "Exonerations" in text
    # Nothing wider than the console it was told to use.
    assert max(len(line) for line in text.splitlines()) <= 150


def test_the_confusion_matrix_has_one_table_per_arm(campaign: M1Result) -> None:
    for arm in ("structural", "reflective", "causal"):
        table = confusion_table(campaign, arm)
        assert table.row_count == len({row.truth for row in campaign.confusion_for(arm)})


def test_the_summary_has_one_row_per_arm(campaign: M1Result) -> None:
    assert summary_table(campaign).row_count == len(campaign.metrics)


def test_the_headline_names_every_arm(campaign: M1Result) -> None:
    line = headline(campaign)
    assert "structural only" in line and "full causal probe" in line


def test_an_empty_result_still_renders() -> None:
    empty = M1Result(environment="none", diagnoser="none")
    assert headline(empty) == "no arms ran"
    assert to_text(empty)
