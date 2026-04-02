"""
Prompt templates for highlight extraction.

Keeping prompts in a dedicated module makes iteration easy without
touching extraction logic.
"""

from __future__ import annotations

# ---------------------------------------------------------------------------
# System prompt
# ---------------------------------------------------------------------------

SYSTEM_PROMPT = """You are an expert at reading photographs of book pages and
identifying text that has been marked by a reader. Marked text includes:
  - Underlined text (a line drawn beneath words)
  - Highlighted text (coloured overlay — yellow, pink, green, blue, etc.)
  - Margin lines (a vertical line drawn alongside a paragraph in the margin)

Your job is to extract ONLY the marked passages — do not invent or paraphrase.
Return the exact words as they appear on the page."""


# ---------------------------------------------------------------------------
# Main extraction prompt
# ---------------------------------------------------------------------------

EXTRACTION_PROMPT = """Examine this photograph of a book page carefully.

Find every passage that is underlined, highlighted, or has a vertical line in
the margin beside it.

For each marked passage return a JSON array where every element has these keys:
  - "quote":             the exact text of the marked passage (string)
  - "marking_type":     one of "underline", "highlight", or "margin_line"
  - "highlight_colour": for highlights, one of "yellow", "pink", "green",
                         "blue", or "unknown"; otherwise null
  - "page_number":      the page number if visible anywhere on the page,
                         otherwise null (integer or null)
  - "confidence":       your confidence in the extraction:
                         "high"   — marking is clear and text is legible
                         "medium" — marking is somewhat unclear or text is
                                    partially obscured
                         "low"    — marking is faint or text is hard to read

If no marked text is found, return an empty array: []

Respond with ONLY valid JSON — no markdown fences, no explanation text."""


# ---------------------------------------------------------------------------
# Few-shot refinement prompt (used in a follow-up if the first pass is poor)
# ---------------------------------------------------------------------------

REFINEMENT_PROMPT = """The previous extraction may have missed some marked
passages or included unmarked text.

Look again at the image and check:
1. Are there any underlines that were missed?
2. Are there any highlighted regions that were missed?
3. Are there any vertical margin lines beside paragraphs?

Return the same JSON array format, correcting and completing the list.
Respond with ONLY valid JSON."""


def build_extraction_messages(image_b64: str) -> list[dict]:
    """Return the Ollama `messages` payload for a single-image extraction."""
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {
            "role": "user",
            "content": EXTRACTION_PROMPT,
            "images": [image_b64],
        },
    ]


def build_refinement_messages(
    image_b64: str, previous_result: str
) -> list[dict]:
    """Return messages for a refinement pass given the first-pass result."""
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {
            "role": "user",
            "content": EXTRACTION_PROMPT,
            "images": [image_b64],
        },
        {"role": "assistant", "content": previous_result},
        {"role": "user", "content": REFINEMENT_PROMPT},
    ]
