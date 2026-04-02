"""
Export helpers — JSON, Markdown, CSV, HTML.

Public API
----------
export(result, path, fmt)
    Write *result* to *path* in the given format.
"""

from __future__ import annotations

import csv
import html as html_module
import json
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from src.extract import ExtractionResult

_FORMATS = ("json", "markdown", "csv", "html")


def export(result: "ExtractionResult", path: str | Path, fmt: str = "json") -> Path:
    """
    Serialize *result* and write to *path*.

    The file extension of *path* is appended / corrected to match *fmt*
    if it does not already match.

    Returns the final Path that was written.
    """
    fmt = fmt.lower()
    if fmt not in _FORMATS:
        raise ValueError(f"Unknown format {fmt!r}. Choose from: {_FORMATS}")

    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)

    writers = {
        "json": _write_json,
        "markdown": _write_markdown,
        "csv": _write_csv,
        "html": _write_html,
    }
    writers[fmt](result, out)
    return out


# ---------------------------------------------------------------------------
# Individual writers
# ---------------------------------------------------------------------------


def _write_json(result: "ExtractionResult", path: Path) -> None:
    path = _ensure_ext(path, ".json")
    with path.open("w", encoding="utf-8") as fh:
        json.dump(result.to_dict(), fh, indent=2, ensure_ascii=False)


def _write_markdown(result: "ExtractionResult", path: Path) -> None:
    path = _ensure_ext(path, ".md")
    lines: list[str] = []

    book = result.book
    title = book.get("title") or "Unknown Book"
    author = book.get("author") or ""

    lines.append(f"# Highlights — {title}")
    if author:
        lines.append(f"*{author}*")
    lines.append(f"\n*Extracted at {result.extracted_at}*\n")
    lines.append("---\n")

    for q in result.quotes:
        marking = q.get("marking_type", "")
        page = q.get("page_number")
        colour = q.get("highlight_colour")
        confidence = q.get("confidence", "")
        source = q.get("source_image", "")

        meta_parts = [f"**{marking}**"]
        if colour:
            meta_parts.append(colour)
        if page is not None:
            meta_parts.append(f"p. {page}")
        meta_parts.append(f"confidence: {confidence}")
        meta_parts.append(f"source: `{source}`")

        lines.append(f"> {q['quote']}\n")
        lines.append(f"*{' · '.join(meta_parts)}*\n")
        lines.append("")

    path.write_text("\n".join(lines), encoding="utf-8")


def _write_csv(result: "ExtractionResult", path: Path) -> None:
    path = _ensure_ext(path, ".csv")
    fieldnames = [
        "id",
        "quote",
        "marking_type",
        "highlight_colour",
        "page_number",
        "source_image",
        "confidence",
        "extracted_at",
        "book_title",
        "book_author",
    ]
    book_title = result.book.get("title", "")
    book_author = result.book.get("author", "") or ""

    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for q in result.quotes:
            row = dict(q)
            row["book_title"] = book_title
            row["book_author"] = book_author
            writer.writerow(row)


def _write_html(result: "ExtractionResult", path: Path) -> None:
    path = _ensure_ext(path, ".html")
    book = result.book
    title = html_module.escape(book.get("title") or "Highlights")
    author = html_module.escape(book.get("author") or "")

    quote_blocks: list[str] = []
    for q in result.quotes:
        quote_text = html_module.escape(q.get("quote", ""))
        marking = html_module.escape(q.get("marking_type", ""))
        colour = html_module.escape(q.get("highlight_colour") or "")
        page = q.get("page_number")
        confidence = html_module.escape(q.get("confidence", ""))
        source = html_module.escape(q.get("source_image", ""))

        colour_tag = f'<span class="colour">{colour}</span>' if colour else ""
        page_tag = f'<span class="page">p.{page}</span>' if page is not None else ""

        quote_blocks.append(
            f"""
  <article class="quote {marking}">
    <blockquote>{quote_text}</blockquote>
    <footer>
      <span class="marking">{marking}</span>{colour_tag}{page_tag}
      <span class="confidence {confidence}">{confidence}</span>
      <span class="source">{source}</span>
    </footer>
  </article>"""
        )

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{title}</title>
<style>
  body {{ font-family: Georgia, serif; max-width: 780px; margin: 2rem auto; padding: 0 1rem; color: #222; }}
  h1 {{ border-bottom: 2px solid #222; padding-bottom: .4rem; }}
  .quote {{ border-left: 4px solid #ccc; margin: 1.5rem 0; padding: .75rem 1rem; background: #fafafa; }}
  .underline {{ border-left-color: #333; }}
  .highlight {{ border-left-color: #f5c518; background: #fffde7; }}
  .margin_line {{ border-left-color: #2196f3; }}
  blockquote {{ margin: 0 0 .5rem; font-size: 1.05rem; line-height: 1.6; }}
  footer {{ font-size: .8rem; color: #666; }}
  footer span {{ margin-right: .75rem; }}
  .confidence.high {{ color: #2e7d32; }}
  .confidence.medium {{ color: #e65100; }}
  .confidence.low {{ color: #b71c1c; }}
</style>
</head>
<body>
<h1>{title}</h1>
{'<p><em>' + author + '</em></p>' if author else ''}
<p><small>Extracted at {html_module.escape(result.extracted_at)}</small></p>
<hr>
{''.join(quote_blocks)}
</body>
</html>
"""
    path.write_text(html, encoding="utf-8")


# ---------------------------------------------------------------------------
# Utility
# ---------------------------------------------------------------------------


def _ensure_ext(path: Path, ext: str) -> Path:
    if path.suffix.lower() != ext:
        return path.with_suffix(ext)
    return path
