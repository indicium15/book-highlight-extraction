"""
Core extraction logic.

Public API
----------
extract_highlights(image_path, cfg) -> list[dict]
    Process a single image and return a list of raw quote dicts.

process_folder(folder_path, cfg, book_meta) -> ExtractionResult
    Batch-process all supported images in a folder.

CLI entry-point: `python -m src.extract ./pages/ -o quotes.json`
"""

from __future__ import annotations

import base64
import io
import json
import logging
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import click
from PIL import Image, UnidentifiedImageError
from rich.console import Console
from rich.progress import (
    BarColumn,
    Progress,
    SpinnerColumn,
    TaskProgressColumn,
    TextColumn,
    TimeElapsedColumn,
)

from src.config import load_config
from src.llamacpp_client import chat_completion
from src.prompt import build_extraction_messages
from src.schema import QUOTE_SCHEMA, validate_quotes

logger = logging.getLogger(__name__)
console = Console()

SUPPORTED_EXTENSIONS: frozenset[str] = frozenset(
    {".jpg", ".jpeg", ".png", ".heic", ".webp"}
)


# ---------------------------------------------------------------------------
# Image helpers
# ---------------------------------------------------------------------------


def _downsize_long_edge(img: Image.Image, max_long_edge: int) -> Image.Image:
    """Resize *img* so its longest side is at most *max_long_edge* pixels."""
    w, h = img.size
    long_edge = max(w, h)
    if long_edge <= max_long_edge:
        return img
    scale = max_long_edge / long_edge
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    return img.resize((new_w, new_h), Image.Resampling.LANCZOS)


def _load_image_b64(
    image_path: Path,
    *,
    max_long_edge: int | None = None,
) -> str:
    """Load an image file and return its base-64 encoded bytes."""
    try:
        with Image.open(image_path) as img:
            # Convert to RGB so HEIC / palette images encode cleanly as JPEG
            if img.mode not in ("RGB", "L"):
                img = img.convert("RGB")

            if max_long_edge is not None and max_long_edge > 0:
                img = _downsize_long_edge(img, max_long_edge)

            buf = io.BytesIO()
            fmt = "JPEG" if image_path.suffix.lower() in {".heic", ".webp"} else image_path.suffix.lstrip(".").upper()
            if fmt == "JPG":
                fmt = "JPEG"
            img.save(buf, format=fmt)
            return base64.b64encode(buf.getvalue()).decode()
    except (UnidentifiedImageError, OSError) as exc:
        raise ValueError(f"Cannot read image '{image_path}': {exc}") from exc


# ---------------------------------------------------------------------------
# LLM call
# ---------------------------------------------------------------------------


def _call_model(
    messages: list[dict],
    cfg: dict,
) -> str:
    """Call llama.cpp (llama-cpp-python) and return the raw text response."""
    max_retries: int = cfg["model"]["max_retries"]
    delay = 2
    last_exc: Exception | None = None

    for attempt in range(1, max_retries + 1):
        try:
            return chat_completion(cfg, messages)
        except Exception as exc:  # noqa: BLE001
            last_exc = exc
            logger.warning(
                "Model call failed (attempt %d/%d): %s", attempt, max_retries, exc
            )
            if attempt < max_retries:
                time.sleep(delay)
                delay *= 2

    raise RuntimeError(
        f"Model call failed after {max_retries} attempts"
    ) from last_exc


# ---------------------------------------------------------------------------
# JSON parsing
# ---------------------------------------------------------------------------


def _parse_quotes(raw: str) -> list[dict]:
    """Extract a JSON array from raw model output."""
    # Strip any accidental markdown code fences
    text = raw.strip()
    if text.startswith("```"):
        lines = text.splitlines()
        text = "\n".join(
            line for line in lines if not line.startswith("```")
        ).strip()

    try:
        data = json.loads(text)
    except json.JSONDecodeError as exc:
        # Try to find the first '[' and last ']' and parse that slice
        start = text.find("[")
        end = text.rfind("]")
        if start != -1 and end != -1 and end > start:
            try:
                data = json.loads(text[start : end + 1])
            except json.JSONDecodeError:
                raise ValueError(f"Cannot parse model output as JSON: {exc}") from exc
        else:
            raise ValueError(f"No JSON array found in model output: {exc}") from exc

    if not isinstance(data, list):
        raise ValueError(f"Expected a JSON array, got {type(data).__name__}")

    return data


# ---------------------------------------------------------------------------
# Single-image extraction
# ---------------------------------------------------------------------------


def extract_highlights(
    image_path: str | Path,
    cfg: dict | None = None,
) -> list[dict]:
    """
    Extract marked passages from a single book-page image.

    Parameters
    ----------
    image_path:
        Path to the image file.
    cfg:
        Loaded config dict (from load_config()). If None, defaults are used.

    Returns
    -------
    list[dict]
        Each dict contains keys: quote, marking_type, highlight_colour,
        page_number, confidence.  Additional metadata (id, source_image,
        extracted_at) is injected by process_folder().
    """
    cfg = cfg or load_config()
    image_path = Path(image_path)

    if not (cfg["model"].get("gguf_path") and cfg["model"].get("mmproj_path")):
        raise ValueError(
            "Set model.gguf_path and model.mmproj_path in config.yaml "
            "(paths to your vision-language GGUF and mmproj files)."
        )

    raw_max = cfg["extraction"].get("max_image_long_edge")
    max_long_edge: int | None
    if raw_max is None:
        max_long_edge = None
    else:
        try:
            max_long_edge = int(raw_max)
        except (TypeError, ValueError):
            max_long_edge = None
    if max_long_edge is not None and max_long_edge <= 0:
        max_long_edge = None

    image_b64 = _load_image_b64(image_path, max_long_edge=max_long_edge)
    messages = build_extraction_messages(image_b64)

    raw = _call_model(messages, cfg)
    quotes = _parse_quotes(raw)

    # Validate and coerce each quote against the schema
    validated = validate_quotes(quotes)
    return validated


# ---------------------------------------------------------------------------
# Batch processing
# ---------------------------------------------------------------------------


class ExtractionResult:
    """Container for a completed batch extraction run."""

    def __init__(
        self,
        book: dict,
        quotes: list[dict],
        errors: list[dict],
        extracted_at: str,
    ) -> None:
        self.book = book
        self.quotes = quotes
        self.errors = errors
        self.extracted_at = extracted_at

    def to_dict(self) -> dict:
        return {
            "book": self.book,
            "extracted_at": self.extracted_at,
            "quotes": self.quotes,
            "errors": self.errors,
        }


def process_folder(
    folder_path: str | Path,
    cfg: dict | None = None,
    book_title: str = "",
    book_author: str = "",
) -> ExtractionResult:
    """
    Process all supported images in *folder_path*.

    Returns an ExtractionResult with all discovered quotes and any
    per-image errors.
    """
    cfg = cfg or load_config()
    folder = Path(folder_path)
    if not folder.is_dir():
        raise NotADirectoryError(f"'{folder}' is not a directory")

    exts = {e.lower() for e in cfg["extraction"]["image_extensions"]}
    images = sorted(
        p for p in folder.iterdir() if p.suffix.lower() in exts
    )

    if not images:
        console.print(f"[yellow]No supported images found in {folder}[/yellow]")
        return ExtractionResult(
            book={"title": book_title, "author": book_author},
            quotes=[],
            errors=[],
            extracted_at=_now_iso(),
        )

    all_quotes: list[dict] = []
    errors: list[dict] = []
    extracted_at = _now_iso()

    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        TaskProgressColumn(),
        TimeElapsedColumn(),
        console=console,
    ) as progress:
        task = progress.add_task("Extracting highlights…", total=len(images))

        for image_path in images:
            progress.update(task, description=f"Processing {image_path.name}")
            try:
                quotes = extract_highlights(image_path, cfg)
                stamp = _now_iso()
                for q in quotes:
                    q.setdefault("id", str(uuid.uuid4()))
                    q["source_image"] = image_path.name
                    q["extracted_at"] = stamp
                all_quotes.extend(quotes)
                logger.info("  %s → %d quote(s)", image_path.name, len(quotes))
            except Exception as exc:  # noqa: BLE001
                logger.error("  Error processing %s: %s", image_path.name, exc)
                errors.append({"image": image_path.name, "error": str(exc)})
            finally:
                progress.advance(task)

    return ExtractionResult(
        book={"title": book_title, "author": book_author or None},
        quotes=all_quotes,
        errors=errors,
        extracted_at=extracted_at,
    )


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _now_iso() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


@click.command()
@click.argument("folder", type=click.Path(exists=True, file_okay=False))
@click.option("-o", "--output", default="output/quotes.json", show_default=True, help="Output file path.")
@click.option("--format", "fmt", default="json", type=click.Choice(["json", "markdown", "csv", "html"]), show_default=True)
@click.option("--title", default="", help="Book title.")
@click.option("--author", default="", help="Book author.")
@click.option("--config", "config_path", default="config.yaml", show_default=True, help="Path to config.yaml.")
@click.option("--save-db/--no-save-db", default=True, show_default=True, help="Persist to SQLite database.")
def cli(
    folder: str,
    output: str,
    fmt: str,
    title: str,
    author: str,
    config_path: str,
    save_db: bool,
) -> None:
    """Extract highlighted passages from book-page images in FOLDER."""
    from src.output import export
    from src.db import QuoteDatabase

    cfg = load_config(config_path)

    console.rule("[bold blue]Book Highlight Extractor")
    result = process_folder(folder, cfg, book_title=title, book_author=author)

    out_path = Path(output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    export(result, out_path, fmt)
    console.print(f"\n[green]✓[/green] {len(result.quotes)} quote(s) written to [bold]{out_path}[/bold]")

    if result.errors:
        console.print(f"[yellow]⚠[/yellow]  {len(result.errors)} image(s) had errors — check logs.")

    if save_db:
        db = QuoteDatabase(cfg["database"]["path"])
        db.insert_result(result)
        console.print(f"[green]✓[/green] Saved to database: [bold]{cfg['database']['path']}[/bold]")


if __name__ == "__main__":
    cli()
