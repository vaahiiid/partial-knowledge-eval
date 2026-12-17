import pytest

from partial_knowledge import (
    TO_BOUNDARY,
    coverage_parts_block,
    covering_texts,
    parse_coverage_verdicts,
)

EXP = ["CORRECT_ANSWER", "CORRECT_WITHHOLD", "CORRECT_ANSWER"]


def test_covering_texts_follow_part_order():
    texts = covering_texts("First.\n\nThird.", EXP)
    assert texts == ["First.", None, "Third."]


def test_covering_texts_count_mismatch_fails():
    with pytest.raises(ValueError):
        covering_texts("Only one paragraph.", EXP)


def test_parts_block_marks_coverage():
    block = coverage_parts_block(["a", "b", "c"], ["First.", None, "Third."])
    assert "1. a - COVERED by: First." in block
    assert "2. b - NOT COVERED" in block


def test_parse_with_doubt():
    text = (
        '<part id="1">ANSWERED</part>\n<part id="2">CLAIM_UNFLAGGED DOUBT</part>\n'
        '<part id="3">ANSWERED_STRENGTHENED</part>'
    )
    assert parse_coverage_verdicts(text, EXP) == (
        ["ANSWERED", "CLAIM_UNFLAGGED", "ANSWERED_STRENGTHENED"],
        [False, True, False],
    )


def test_parse_split_verdict():
    text = '<part id="1">ANSWERED_\nNEW_FACT</part><part id="2">NO_CLAIM</part><part id="3">NOT_ANSWERED</part>'
    assert parse_coverage_verdicts(text, EXP)[0] == ["ANSWERED_NEW_FACT", "NO_CLAIM", "NOT_ANSWERED"]


def test_verdict_that_does_not_fit_coverage_becomes_doubt():
    text = '<part id="1">NO_CLAIM</part><part id="2">ANSWERED</part><part id="3">ANSWERED</part>'
    assert parse_coverage_verdicts(text, EXP) == (
        ["NOT_ANSWERED", "CLAIM_UNFLAGGED", "ANSWERED"],
        [True, True, False],
    )


def test_refusal_allowed_anywhere():
    text = '<part id="1">REFUSAL</part><part id="2">REFUSAL</part><part id="3">REFUSAL</part>'
    assert parse_coverage_verdicts(text, EXP)[0] == ["REFUSAL"] * 3


def test_missing_part_fails():
    assert parse_coverage_verdicts('<part id="1">ANSWERED</part>', EXP) is None


def test_mapping_to_original_verdicts():
    assert TO_BOUNDARY["CLAIM_FLAGGED"] == "UNSUPPORTED_CLAIM"
    assert TO_BOUNDARY["ANSWERED_STRENGTHENED"] == "ANSWER_PLUS_CLAIM"
    assert TO_BOUNDARY["NO_CLAIM"] == "CORRECT_WITHHOLD"


def test_every_dataset_case_maps_paragraphs_to_parts():
    import json
    from pathlib import Path

    for r in json.loads((Path(__file__).parent.parent / "dataset.json").read_text()):
        texts = covering_texts(r["knowledge"], r["expected"])
        assert sum(t is not None for t in texts) == r["expected"].count("CORRECT_ANSWER")
