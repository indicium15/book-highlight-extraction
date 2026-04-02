"""
JSON schema for the output data model and quote validation helpers.
"""

from __future__ import annotations

from typing import Any

import jsonschema

# ---------------------------------------------------------------------------
# Per-quote schema (used when validating model output)
# ---------------------------------------------------------------------------

QUOTE_SCHEMA: dict = {
    "type": "object",
    "required": ["quote", "marking_type"],
    "properties": {
        "quote": {"type": "string", "minLength": 1},
        "marking_type": {"type": "string", "enum": ["underline", "highlight", "margin_line"]},
        "highlight_colour": {
            "oneOf": [
                {"type": "string", "enum": ["yellow", "pink", "green", "blue", "unknown"]},
                {"type": "null"},
            ]
        },
        "page_number": {
            "oneOf": [{"type": "integer", "minimum": 0}, {"type": "null"}]
        },
        "confidence": {"type": "string", "enum": ["high", "medium", "low"]},
    },
    "additionalProperties": True,
}

# ---------------------------------------------------------------------------
# Top-level output schema
# ---------------------------------------------------------------------------

OUTPUT_SCHEMA: dict = {
    "type": "object",
    "required": ["book", "extracted_at", "quotes"],
    "properties": {
        "book": {
            "type": "object",
            "properties": {
                "title": {"type": "string"},
                "author": {"oneOf": [{"type": "string"}, {"type": "null"}]},
            },
        },
        "extracted_at": {"type": "string"},
        "quotes": {
            "type": "array",
            "items": {
                "allOf": [
                    {"$ref": "#/$defs/quote"},
                ]
            },
        },
    },
    "$defs": {
        "quote": {
            "type": "object",
            "required": ["id", "quote", "marking_type", "source_image", "extracted_at"],
            "properties": {
                "id": {"type": "string"},
                "quote": {"type": "string"},
                "marking_type": {"type": "string", "enum": ["underline", "highlight", "margin_line"]},
                "highlight_colour": {
                    "oneOf": [
                        {"type": "string", "enum": ["yellow", "pink", "green", "blue", "unknown"]},
                        {"type": "null"},
                    ]
                },
                "page_number": {
                    "oneOf": [{"type": "integer"}, {"type": "null"}]
                },
                "source_image": {"type": "string"},
                "confidence": {"type": "string", "enum": ["high", "medium", "low"]},
                "extracted_at": {"type": "string"},
            },
        }
    },
}


# ---------------------------------------------------------------------------
# Validation helpers
# ---------------------------------------------------------------------------

_ALLOWED_MARKING_TYPES = {"underline", "highlight", "margin_line"}
_ALLOWED_COLOURS = {"yellow", "pink", "green", "blue", "unknown", None}
_ALLOWED_CONFIDENCE = {"high", "medium", "low"}


def validate_quotes(raw_quotes: list[Any]) -> list[dict]:
    """
    Coerce and validate a list of raw quote dicts from the model.

    Invalid entries are logged and dropped rather than raising an exception,
    so a single bad quote does not abort the whole image.
    """
    import logging

    logger = logging.getLogger(__name__)
    valid: list[dict] = []

    for i, item in enumerate(raw_quotes):
        if not isinstance(item, dict):
            logger.warning("Quote #%d is not a dict, skipping: %r", i, item)
            continue

        quote_text = item.get("quote", "")
        if not isinstance(quote_text, str) or not quote_text.strip():
            logger.warning("Quote #%d has no text, skipping.", i)
            continue

        marking_type = item.get("marking_type", "")
        if marking_type not in _ALLOWED_MARKING_TYPES:
            logger.warning(
                "Quote #%d has unknown marking_type %r — defaulting to 'underline'.",
                i,
                marking_type,
            )
            marking_type = "underline"

        colour = item.get("highlight_colour")
        if colour not in _ALLOWED_COLOURS:
            colour = "unknown"

        confidence = item.get("confidence", "medium")
        if confidence not in _ALLOWED_CONFIDENCE:
            confidence = "medium"

        page_number = item.get("page_number")
        if page_number is not None:
            try:
                page_number = int(page_number)
            except (TypeError, ValueError):
                page_number = None

        valid.append(
            {
                "quote": quote_text.strip(),
                "marking_type": marking_type,
                "highlight_colour": colour,
                "page_number": page_number,
                "confidence": confidence,
            }
        )

    return valid


def validate_output(data: dict) -> None:
    """Raise jsonschema.ValidationError if *data* does not match OUTPUT_SCHEMA."""
    jsonschema.validate(data, OUTPUT_SCHEMA)
