"""
Integration tests for the extraction pipeline.

These tests mock the llama.cpp call so they run fully offline.
"""

from __future__ import annotations

import base64
import io
import json
import textwrap
from pathlib import Path
from unittest.mock import patch

import pytest
from PIL import Image

from src.extract import extract_highlights, process_folder, _load_image_b64
from src.schema import validate_quotes

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture()
def sample_image(tmp_path: Path) -> Path:
    """Create a minimal RGB JPEG for testing."""
    img_path = tmp_path / "page.jpg"
    img = Image.new("RGB", (200, 300), color=(240, 240, 230))
    img.save(img_path, format="JPEG")
    return img_path


@pytest.fixture()
def sample_png(tmp_path: Path) -> Path:
    img_path = tmp_path / "page.png"
    img = Image.new("RGB", (200, 300), color=(250, 250, 240))
    img.save(img_path, format="PNG")
    return img_path


@pytest.fixture()
def cfg() -> dict:
    return {
        "model": {
            "label": "test",
            "gguf_path": "/tmp/fake-model.gguf",
            "mmproj_path": "/tmp/fake-mmproj.gguf",
            "chat_handler": "qwen25vl",
            "n_ctx": 4096,
            "n_gpu_layers": -1,
            "n_batch": 512,
            "n_threads": None,
            "max_tokens": 4096,
            "timeout": 10,
            "max_retries": 1,
        },
        "extraction": {"image_extensions": [".jpg", ".jpeg", ".png", ".heic", ".webp"]},
        "deduplication": {"enabled": True, "similarity_threshold": 90},
        "output": {"default_format": "json", "output_dir": "output/"},
        "database": {"path": ":memory:"},
        "watch": {"poll_interval": 5},
        "book": {"title": "", "author": ""},
    }


# ---------------------------------------------------------------------------
# _load_image_b64
# ---------------------------------------------------------------------------


def test_load_image_b64_jpeg(sample_image: Path) -> None:
    b64 = _load_image_b64(sample_image)
    assert isinstance(b64, str)
    # Should be decodable
    raw = base64.b64decode(b64)
    assert raw[:2] == b"\xff\xd8"  # JPEG magic bytes


def test_load_image_b64_png(sample_png: Path) -> None:
    b64 = _load_image_b64(sample_png)
    raw = base64.b64decode(b64)
    assert raw[:4] == b"\x89PNG"


def test_load_image_b64_missing_file(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="Cannot read image"):
        _load_image_b64(tmp_path / "nonexistent.jpg")


def test_load_image_b64_downsizes_long_edge(tmp_path: Path) -> None:
    img_path = tmp_path / "big.jpg"
    img = Image.new("RGB", (3000, 1200), color=(10, 20, 30))
    img.save(img_path, format="JPEG")
    b64 = _load_image_b64(img_path, max_long_edge=1000)
    raw = base64.b64decode(b64)
    decoded = Image.open(io.BytesIO(raw))
    assert decoded.size == (1000, 400)


def test_load_image_b64_no_upscale(tmp_path: Path) -> None:
    img_path = tmp_path / "small.jpg"
    img = Image.new("RGB", (400, 300), color=(1, 2, 3))
    img.save(img_path, format="JPEG")
    b64 = _load_image_b64(img_path, max_long_edge=2000)
    raw = base64.b64decode(b64)
    decoded = Image.open(io.BytesIO(raw))
    assert decoded.size == (400, 300)


# ---------------------------------------------------------------------------
# extract_highlights — underline
# ---------------------------------------------------------------------------


def test_extract_highlights_underline(sample_image: Path, cfg: dict) -> None:
    payload = [
        {
            "quote": "The quick brown fox jumps over the lazy dog.",
            "marking_type": "underline",
            "highlight_colour": None,
            "page_number": 42,
            "confidence": "high",
        }
    ]
    with patch("src.extract._call_model", return_value=json.dumps(payload)):
        quotes = extract_highlights(sample_image, cfg)

    assert len(quotes) == 1
    assert quotes[0]["quote"] == "The quick brown fox jumps over the lazy dog."
    assert quotes[0]["marking_type"] == "underline"
    assert quotes[0]["page_number"] == 42
    assert quotes[0]["confidence"] == "high"


# ---------------------------------------------------------------------------
# extract_highlights — highlight (yellow)
# ---------------------------------------------------------------------------


def test_extract_highlights_yellow_highlight(sample_image: Path, cfg: dict) -> None:
    payload = [
        {
            "quote": "In the beginning was the Word.",
            "marking_type": "highlight",
            "highlight_colour": "yellow",
            "page_number": None,
            "confidence": "high",
        }
    ]
    with patch("src.extract._call_model", return_value=json.dumps(payload)):
        quotes = extract_highlights(sample_image, cfg)

    assert quotes[0]["highlight_colour"] == "yellow"
    assert quotes[0]["marking_type"] == "highlight"


# ---------------------------------------------------------------------------
# extract_highlights — highlight (pink)
# ---------------------------------------------------------------------------


def test_extract_highlights_pink_highlight(sample_image: Path, cfg: dict) -> None:
    payload = [
        {
            "quote": "To be, or not to be, that is the question.",
            "marking_type": "highlight",
            "highlight_colour": "pink",
            "page_number": 3,
            "confidence": "medium",
        }
    ]
    with patch("src.extract._call_model", return_value=json.dumps(payload)):
        quotes = extract_highlights(sample_image, cfg)

    assert quotes[0]["highlight_colour"] == "pink"


# ---------------------------------------------------------------------------
# extract_highlights — margin line
# ---------------------------------------------------------------------------


def test_extract_highlights_margin_line(sample_image: Path, cfg: dict) -> None:
    payload = [
        {
            "quote": "All animals are equal, but some animals are more equal than others.",
            "marking_type": "margin_line",
            "highlight_colour": None,
            "page_number": 112,
            "confidence": "medium",
        }
    ]
    with patch("src.extract._call_model", return_value=json.dumps(payload)):
        quotes = extract_highlights(sample_image, cfg)

    assert quotes[0]["marking_type"] == "margin_line"


# ---------------------------------------------------------------------------
# extract_highlights — empty page (no marks)
# ---------------------------------------------------------------------------


def test_extract_highlights_empty_page(sample_image: Path, cfg: dict) -> None:
    with patch("src.extract._call_model", return_value=json.dumps([])):
        quotes = extract_highlights(sample_image, cfg)

    assert quotes == []


# ---------------------------------------------------------------------------
# extract_highlights — malformed JSON response with recovery
# ---------------------------------------------------------------------------


def test_extract_highlights_recovers_from_markdown_fence(sample_image: Path, cfg: dict) -> None:
    raw_response = textwrap.dedent("""
        Here are the highlights I found:
        ```json
        [{"quote": "It was the best of times.", "marking_type": "underline", "confidence": "high"}]
        ```
    """)
    with patch("src.extract._call_model", return_value=raw_response.strip()):
        quotes = extract_highlights(sample_image, cfg)

    assert len(quotes) == 1
    assert "best of times" in quotes[0]["quote"]


# ---------------------------------------------------------------------------
# process_folder
# ---------------------------------------------------------------------------


def test_process_folder_batch(tmp_path: Path, cfg: dict) -> None:
    for i in range(3):
        img = Image.new("RGB", (100, 150), color=(200, 200, 200))
        img.save(tmp_path / f"page_{i}.jpg")

    payload = [{"quote": f"Quote {i}", "marking_type": "underline", "confidence": "high"}]
    with patch("src.extract._call_model", return_value=json.dumps(payload)):
        result = process_folder(tmp_path, cfg, book_title="Test Book")

    assert result.book["title"] == "Test Book"
    assert len(result.quotes) == 3  # one quote per image from the mock
    assert all("source_image" in q for q in result.quotes)
    assert all("id" in q for q in result.quotes)


def test_process_folder_handles_bad_image(tmp_path: Path, cfg: dict) -> None:
    # Write a corrupt 'image'
    (tmp_path / "corrupt.jpg").write_bytes(b"not an image")
    # Write a valid image
    img = Image.new("RGB", (100, 150))
    img.save(tmp_path / "good.jpg")

    payload = [{"quote": "Valid quote.", "marking_type": "underline", "confidence": "high"}]
    with patch("src.extract._call_model", return_value=json.dumps(payload)):
        result = process_folder(tmp_path, cfg)

    assert len(result.errors) == 1
    assert result.errors[0]["image"] == "corrupt.jpg"
    assert len(result.quotes) == 1
