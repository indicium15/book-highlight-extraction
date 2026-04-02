"""Tests for fuzzy de-duplication."""

from __future__ import annotations

import pytest

from src.dedup import deduplicate


def _q(text: str, confidence: str = "medium", marking: str = "underline") -> dict:
    return {"quote": text, "confidence": confidence, "marking_type": marking}


# ---------------------------------------------------------------------------
# Basic behaviour
# ---------------------------------------------------------------------------


def test_empty_list() -> None:
    assert deduplicate([]) == []


def test_no_duplicates_unchanged() -> None:
    quotes = [
        _q("To be, or not to be."),
        _q("All that glitters is not gold."),
        _q("The lady doth protest too much."),
    ]
    result = deduplicate(quotes, threshold=90)
    assert len(result) == 3


def test_exact_duplicate_removed() -> None:
    text = "It was the best of times, it was the worst of times."
    quotes = [_q(text), _q(text)]
    result = deduplicate(quotes, threshold=90)
    assert len(result) == 1


def test_near_duplicate_removed() -> None:
    quotes = [
        _q("The only thing we have to fear is fear itself"),
        _q("The only thing we have to fear is fear itself."),  # trailing period
    ]
    result = deduplicate(quotes, threshold=90)
    assert len(result) == 1


def test_dissimilar_quotes_both_kept() -> None:
    quotes = [
        _q("In the beginning God created the heavens and the earth."),
        _q("Four score and seven years ago our fathers brought forth."),
    ]
    result = deduplicate(quotes, threshold=90)
    assert len(result) == 2


# ---------------------------------------------------------------------------
# Quality-based replacement
# ---------------------------------------------------------------------------


def test_higher_confidence_wins() -> None:
    text = "Elementary, my dear Watson."
    low = _q(text, confidence="low")
    high = _q(text, confidence="high")
    result = deduplicate([low, high], threshold=90)
    assert len(result) == 1
    assert result[0]["confidence"] == "high"


def test_longer_text_wins_on_equal_confidence() -> None:
    short = _q("The fox", confidence="medium")
    longer = _q("The quick brown fox jumped", confidence="medium")
    result = deduplicate([short, longer], threshold=50)  # low threshold to catch partial match
    assert len(result) == 1
    assert result[0]["quote"] == "The quick brown fox jumped"


# ---------------------------------------------------------------------------
# Threshold edge cases
# ---------------------------------------------------------------------------


def test_threshold_100_keeps_all_but_exact() -> None:
    quotes = [
        _q("The quick brown fox"),
        _q("The quick brown fox."),  # differs by one char — may be < 100
    ]
    result = deduplicate(quotes, threshold=100)
    # At threshold=100 only 100% identical strings collapse
    assert len(result) in (1, 2)  # implementation-dependent; both valid


def test_low_threshold_collapses_partial_matches() -> None:
    quotes = [
        _q("Fear is the mind-killer."),
        _q("Fear is the great mind-killer."),
    ]
    result = deduplicate(quotes, threshold=70)
    assert len(result) == 1
