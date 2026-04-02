"""Tests for the export layer (JSON, Markdown, CSV, HTML)."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest

from src.extract import ExtractionResult
from src.output import export


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture()
def sample_result() -> ExtractionResult:
    return ExtractionResult(
        book={"title": "Dune", "author": "Frank Herbert"},
        quotes=[
            {
                "id": "aaa-111",
                "quote": "I must not fear. Fear is the mind-killer.",
                "marking_type": "underline",
                "highlight_colour": None,
                "page_number": 8,
                "source_image": "page_001.jpg",
                "confidence": "high",
                "extracted_at": "2026-04-02T10:00:00+00:00",
            },
            {
                "id": "bbb-222",
                "quote": "The mystery of life isn't a problem to solve.",
                "marking_type": "highlight",
                "highlight_colour": "yellow",
                "page_number": None,
                "source_image": "page_002.jpg",
                "confidence": "medium",
                "extracted_at": "2026-04-02T10:00:01+00:00",
            },
        ],
        errors=[],
        extracted_at="2026-04-02T10:00:00+00:00",
    )


# ---------------------------------------------------------------------------
# JSON
# ---------------------------------------------------------------------------


def test_export_json(tmp_path: Path, sample_result: ExtractionResult) -> None:
    out = export(sample_result, tmp_path / "quotes.json", "json")
    assert out.exists()
    data = json.loads(out.read_text())

    assert data["book"]["title"] == "Dune"
    assert data["book"]["author"] == "Frank Herbert"
    assert len(data["quotes"]) == 2
    assert data["quotes"][0]["quote"] == "I must not fear. Fear is the mind-killer."


def test_export_json_extension_corrected(tmp_path: Path, sample_result: ExtractionResult) -> None:
    out = export(sample_result, tmp_path / "quotes", "json")
    assert out.suffix == ".json"


# ---------------------------------------------------------------------------
# Markdown
# ---------------------------------------------------------------------------


def test_export_markdown(tmp_path: Path, sample_result: ExtractionResult) -> None:
    out = export(sample_result, tmp_path / "quotes.md", "markdown")
    assert out.exists()
    content = out.read_text()

    assert "# Highlights — Dune" in content
    assert "Frank Herbert" in content
    assert "> I must not fear." in content
    assert "underline" in content
    assert "yellow" in content


# ---------------------------------------------------------------------------
# CSV
# ---------------------------------------------------------------------------


def test_export_csv(tmp_path: Path, sample_result: ExtractionResult) -> None:
    out = export(sample_result, tmp_path / "quotes.csv", "csv")
    assert out.exists()

    with out.open(newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        rows = list(reader)

    assert len(rows) == 2
    assert rows[0]["quote"] == "I must not fear. Fear is the mind-killer."
    assert rows[0]["book_title"] == "Dune"
    assert rows[0]["book_author"] == "Frank Herbert"
    assert rows[1]["highlight_colour"] == "yellow"


def test_export_csv_has_expected_columns(tmp_path: Path, sample_result: ExtractionResult) -> None:
    out = export(sample_result, tmp_path / "quotes.csv", "csv")
    with out.open(newline="") as fh:
        reader = csv.DictReader(fh)
        fieldnames = reader.fieldnames or []

    for col in ("id", "quote", "marking_type", "page_number", "book_title"):
        assert col in fieldnames


# ---------------------------------------------------------------------------
# HTML
# ---------------------------------------------------------------------------


def test_export_html(tmp_path: Path, sample_result: ExtractionResult) -> None:
    out = export(sample_result, tmp_path / "quotes.html", "html")
    assert out.exists()
    content = out.read_text()

    assert "<!DOCTYPE html>" in content
    assert "Dune" in content
    assert "I must not fear" in content
    assert "underline" in content
    assert "highlight" in content


def test_export_html_escapes_special_chars(tmp_path: Path) -> None:
    result = ExtractionResult(
        book={"title": "<Script> & 'Danger'", "author": None},
        quotes=[
            {
                "id": "x",
                "quote": "<b>Bold</b> & \"quoted\"",
                "marking_type": "underline",
                "highlight_colour": None,
                "page_number": None,
                "source_image": "img.jpg",
                "confidence": "high",
                "extracted_at": "2026-04-02T00:00:00+00:00",
            }
        ],
        errors=[],
        extracted_at="2026-04-02T00:00:00+00:00",
    )
    out = export(result, tmp_path / "out.html", "html")
    content = out.read_text()
    assert "<script>" not in content.lower() or "&lt;script&gt;" in content.lower()
    assert "&amp;" in content or "&quot;" in content


# ---------------------------------------------------------------------------
# Unknown format
# ---------------------------------------------------------------------------


def test_export_unknown_format_raises(tmp_path: Path, sample_result: ExtractionResult) -> None:
    with pytest.raises(ValueError, match="Unknown format"):
        export(sample_result, tmp_path / "out.txt", "txt")
