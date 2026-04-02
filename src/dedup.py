"""
Fuzzy de-duplication of extracted quotes.

Uses RapidFuzz token-sort ratio so that minor transcription variations or
partial overlaps are caught.  Quotes above the configured similarity
threshold are merged — the one with higher confidence (or longer text) is
kept as the canonical version.
"""

from __future__ import annotations

import logging
from typing import Sequence

from rapidfuzz import fuzz

logger = logging.getLogger(__name__)

_CONFIDENCE_RANK = {"high": 2, "medium": 1, "low": 0}


def _rank(quote: dict) -> tuple[int, int]:
    """Return (confidence_rank, text_length) for comparison."""
    return (_CONFIDENCE_RANK.get(quote.get("confidence", "low"), 0), len(quote.get("quote", "")))


def deduplicate(
    quotes: list[dict],
    threshold: int = 90,
) -> list[dict]:
    """
    Remove near-duplicate quotes from *quotes*.

    Parameters
    ----------
    quotes:
        List of quote dicts (as produced by extract_highlights).
    threshold:
        Integer 0–100.  Pairs scoring >= this value are considered duplicates.
        The higher-quality quote (higher confidence, then longer text) is kept.

    Returns
    -------
    list[dict]
        De-duplicated list preserving original order of surviving quotes.
    """
    if not quotes:
        return []

    kept: list[dict] = []

    for candidate in quotes:
        candidate_text = candidate.get("quote", "")
        is_dup = False

        for i, existing in enumerate(kept):
            existing_text = existing.get("quote", "")
            score = fuzz.token_sort_ratio(candidate_text, existing_text)

            if score >= threshold:
                is_dup = True
                # Replace with the higher-quality version
                if _rank(candidate) > _rank(existing):
                    kept[i] = candidate
                    logger.debug(
                        "Replaced duplicate (score=%d): %r → %r",
                        score,
                        existing_text[:60],
                        candidate_text[:60],
                    )
                else:
                    logger.debug(
                        "Dropped duplicate (score=%d): %r",
                        score,
                        candidate_text[:60],
                    )
                break

        if not is_dup:
            kept.append(candidate)

    logger.info("Deduplication: %d → %d quotes", len(quotes), len(kept))
    return kept
