"""
Prompt templates for highlight extraction.

Ollama is called with user messages only so each model uses its default system
prompt. Task instructions live entirely in the user prompts below.
"""

from __future__ import annotations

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
        {
            "role": "user",
            "content": EXTRACTION_PROMPT,
            "images": [image_b64],
        },
        {"role": "assistant", "content": previous_result},
        {"role": "user", "content": REFINEMENT_PROMPT},
    ]
