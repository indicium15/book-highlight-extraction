"""
SQLite persistence layer.

All extracted quotes are appended to a local database so they accumulate
across sessions and remain searchable.
"""

from __future__ import annotations

import json
import logging
import sqlite3
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from src.extract import ExtractionResult

logger = logging.getLogger(__name__)

_DDL = """
CREATE TABLE IF NOT EXISTS quotes (
    id              TEXT PRIMARY KEY,
    quote           TEXT NOT NULL,
    marking_type    TEXT NOT NULL,
    highlight_colour TEXT,
    page_number     INTEGER,
    source_image    TEXT NOT NULL,
    confidence      TEXT NOT NULL,
    extracted_at    TEXT NOT NULL,
    book_title      TEXT,
    book_author     TEXT
);

CREATE TABLE IF NOT EXISTS runs (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    extracted_at TEXT NOT NULL,
    book_title   TEXT,
    book_author  TEXT,
    quote_count  INTEGER,
    error_count  INTEGER,
    errors_json  TEXT
);

CREATE INDEX IF NOT EXISTS idx_quotes_book  ON quotes(book_title);
CREATE INDEX IF NOT EXISTS idx_quotes_quote ON quotes(quote);
"""


class QuoteDatabase:
    """Thin wrapper around a SQLite database for quote persistence."""

    def __init__(self, db_path: str | Path = "output/highlights.db") -> None:
        self.path = Path(db_path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(self.path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.executescript(_DDL)
        self._conn.commit()

    # ------------------------------------------------------------------
    # Write
    # ------------------------------------------------------------------

    def insert_result(self, result: "ExtractionResult") -> None:
        """Insert all quotes from *result* into the database (upsert by id)."""
        book_title = result.book.get("title", "") or ""
        book_author = result.book.get("author", "") or ""

        with self._conn:
            for q in result.quotes:
                self._conn.execute(
                    """
                    INSERT OR REPLACE INTO quotes
                        (id, quote, marking_type, highlight_colour, page_number,
                         source_image, confidence, extracted_at, book_title, book_author)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        q.get("id"),
                        q.get("quote"),
                        q.get("marking_type"),
                        q.get("highlight_colour"),
                        q.get("page_number"),
                        q.get("source_image"),
                        q.get("confidence"),
                        q.get("extracted_at"),
                        book_title,
                        book_author,
                    ),
                )

            self._conn.execute(
                """
                INSERT INTO runs
                    (extracted_at, book_title, book_author, quote_count, error_count, errors_json)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    result.extracted_at,
                    book_title,
                    book_author,
                    len(result.quotes),
                    len(result.errors),
                    json.dumps(result.errors),
                ),
            )

        logger.info("Saved %d quotes to %s", len(result.quotes), self.path)

    # ------------------------------------------------------------------
    # Read
    # ------------------------------------------------------------------

    def search(
        self,
        keyword: str = "",
        book_title: str = "",
        limit: int = 500,
    ) -> list[dict]:
        """Return quotes matching *keyword* and/or *book_title*."""
        clauses: list[str] = []
        params: list[str | int] = []

        if keyword:
            clauses.append("quote LIKE ?")
            params.append(f"%{keyword}%")
        if book_title:
            clauses.append("book_title LIKE ?")
            params.append(f"%{book_title}%")

        where = ("WHERE " + " AND ".join(clauses)) if clauses else ""
        sql = f"SELECT * FROM quotes {where} ORDER BY extracted_at DESC LIMIT ?"
        params.append(limit)

        rows = self._conn.execute(sql, params).fetchall()
        return [dict(r) for r in rows]

    def all_books(self) -> list[str]:
        """Return a sorted list of distinct book titles in the database."""
        rows = self._conn.execute(
            "SELECT DISTINCT book_title FROM quotes WHERE book_title != '' ORDER BY book_title"
        ).fetchall()
        return [r[0] for r in rows]

    def close(self) -> None:
        self._conn.close()
