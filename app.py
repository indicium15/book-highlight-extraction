"""
Streamlit web UI for Book Highlight Extractor.

Run with:
    streamlit run app.py
"""

from __future__ import annotations

import io
import json
import logging
import tempfile
import uuid
from pathlib import Path

import streamlit as st

from src.config import load_config
from src.db import QuoteDatabase
from src.dedup import deduplicate
from src.extract import extract_highlights, ExtractionResult, _now_iso
from src.output import export

logging.basicConfig(level=logging.INFO)

# ---------------------------------------------------------------------------
# Page config
# ---------------------------------------------------------------------------

st.set_page_config(
    page_title="Book Highlight Extractor",
    page_icon="📖",
    layout="wide",
)

# ---------------------------------------------------------------------------
# Session state initialisation
# ---------------------------------------------------------------------------

if "quotes" not in st.session_state:
    st.session_state["quotes"] = []  # list of quote dicts
if "book_title" not in st.session_state:
    st.session_state["book_title"] = ""
if "book_author" not in st.session_state:
    st.session_state["book_author"] = ""
if "processing" not in st.session_state:
    st.session_state["processing"] = False


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


@st.cache_resource
def get_config() -> dict:
    return load_config()


@st.cache_resource
def get_db() -> QuoteDatabase:
    cfg = get_config()
    return QuoteDatabase(cfg["database"]["path"])


def _build_result() -> ExtractionResult:
    return ExtractionResult(
        book={
            "title": st.session_state["book_title"],
            "author": st.session_state["book_author"] or None,
        },
        quotes=st.session_state["quotes"],
        errors=[],
        extracted_at=_now_iso(),
    )


# ---------------------------------------------------------------------------
# Sidebar — book metadata & settings
# ---------------------------------------------------------------------------

with st.sidebar:
    st.header("📚 Book Details")
    st.session_state["book_title"] = st.text_input(
        "Title",
        value=st.session_state["book_title"],
        placeholder="e.g. Thinking, Fast and Slow",
    )
    st.session_state["book_author"] = st.text_input(
        "Author",
        value=st.session_state["book_author"],
        placeholder="e.g. Daniel Kahneman",
    )

    st.divider()
    st.header("⚙️ Settings")
    cfg = get_config()

    st.caption("Paths to GGUF + mmproj (leave blank to use config.yaml).")
    gguf_default = cfg["model"].get("gguf_path") or ""
    mmproj_default = cfg["model"].get("mmproj_path") or ""
    gguf_path = st.text_input("GGUF path", value=gguf_default)
    mmproj_path = st.text_input("mmproj path", value=mmproj_default)
    _handlers = ["qwen25vl", "llava-1-5"]
    _default_handler = cfg["model"].get("chat_handler", "qwen25vl")
    _handler_idx = (
        _handlers.index(_default_handler)
        if _default_handler in _handlers
        else 0
    )
    chat_handler = st.selectbox(
        "Chat handler",
        _handlers,
        index=_handler_idx,
    )
    dedup_enabled = st.checkbox(
        "De-duplicate quotes",
        value=cfg["deduplication"]["enabled"],
    )
    dedup_threshold = st.slider(
        "Similarity threshold",
        min_value=50,
        max_value=100,
        value=cfg["deduplication"]["similarity_threshold"],
        disabled=not dedup_enabled,
    )

    st.divider()
    st.caption(f"Handler: `{chat_handler}` · GGUF set: `{bool(gguf_path.strip())}`")


# ---------------------------------------------------------------------------
# Main layout
# ---------------------------------------------------------------------------

st.title("📖 Book Highlight Extractor")
st.caption("Upload photographs of book pages to extract all marked passages.")

upload_tab, library_tab = st.tabs(["Extract", "Quote Library"])

# ===========================================================================
# Extract tab
# ===========================================================================

with upload_tab:
    uploaded_files = st.file_uploader(
        "Upload book page photos",
        type=["jpg", "jpeg", "png", "webp"],
        accept_multiple_files=True,
        label_visibility="collapsed",
    )

    col_run, col_clear = st.columns([2, 1])
    run_btn = col_run.button(
        "Extract Highlights",
        type="primary",
        disabled=not uploaded_files,
    )
    clear_btn = col_clear.button("Clear results")

    if clear_btn:
        st.session_state["quotes"] = []
        st.rerun()

    if run_btn and uploaded_files:
        # Override model paths from sidebar when provided
        if gguf_path.strip():
            cfg["model"]["gguf_path"] = gguf_path.strip()
        if mmproj_path.strip():
            cfg["model"]["mmproj_path"] = mmproj_path.strip()
        cfg["model"]["chat_handler"] = chat_handler

        new_quotes: list[dict] = []
        progress_bar = st.progress(0, text="Starting…")
        status_area = st.empty()

        for i, uploaded_file in enumerate(uploaded_files):
            status_area.info(f"Processing **{uploaded_file.name}** ({i + 1}/{len(uploaded_files)})…")

            # Save to a temp file so Pillow can open it
            suffix = Path(uploaded_file.name).suffix
            with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
                tmp.write(uploaded_file.getbuffer())
                tmp_path = Path(tmp.name)

            try:
                quotes = extract_highlights(tmp_path, cfg)
                stamp = _now_iso()
                for q in quotes:
                    q.setdefault("id", str(uuid.uuid4()))
                    q["source_image"] = uploaded_file.name
                    q["extracted_at"] = stamp
                new_quotes.extend(quotes)
            except Exception as exc:  # noqa: BLE001
                st.warning(f"⚠️ Error processing **{uploaded_file.name}**: {exc}")
            finally:
                tmp_path.unlink(missing_ok=True)
                progress_bar.progress((i + 1) / len(uploaded_files), text=f"{i + 1}/{len(uploaded_files)} images processed")

        status_area.empty()
        progress_bar.empty()

        if dedup_enabled:
            combined = st.session_state["quotes"] + new_quotes
            st.session_state["quotes"] = deduplicate(combined, threshold=dedup_threshold)
        else:
            st.session_state["quotes"] += new_quotes

        st.success(f"✅ {len(new_quotes)} quote(s) extracted from {len(uploaded_files)} image(s).")

    # ------------------------------------------------------------------
    # Results display
    # ------------------------------------------------------------------

    quotes = st.session_state["quotes"]

    if quotes:
        st.divider()
        st.subheader(f"Extracted Quotes ({len(quotes)})")

        # Inline editing
        edited_quotes: list[dict] = []
        for idx, q in enumerate(quotes):
            with st.expander(
                f"**{q.get('marking_type', '').replace('_', ' ').title()}** — {q['quote'][:80]}{'…' if len(q['quote']) > 80 else ''}",
                expanded=False,
            ):
                col1, col2 = st.columns([3, 1])
                with col1:
                    new_text = st.text_area(
                        "Quote text",
                        value=q["quote"],
                        key=f"quote_text_{idx}",
                        height=100,
                        label_visibility="collapsed",
                    )
                with col2:
                    new_marking = st.selectbox(
                        "Marking type",
                        ["underline", "highlight", "margin_line"],
                        index=["underline", "highlight", "margin_line"].index(
                            q.get("marking_type", "underline")
                        ),
                        key=f"marking_{idx}",
                    )
                    new_confidence = st.selectbox(
                        "Confidence",
                        ["high", "medium", "low"],
                        index=["high", "medium", "low"].index(
                            q.get("confidence", "medium")
                        ),
                        key=f"confidence_{idx}",
                    )

                meta = {
                    "Page": q.get("page_number", "—"),
                    "Colour": q.get("highlight_colour") or "—",
                    "Source": q.get("source_image", "—"),
                }
                st.caption("  ·  ".join(f"{k}: {v}" for k, v in meta.items()))

                updated = dict(q)
                updated["quote"] = new_text
                updated["marking_type"] = new_marking
                updated["confidence"] = new_confidence
                edited_quotes.append(updated)

        # Persist edits back to session state
        if edited_quotes:
            st.session_state["quotes"] = edited_quotes

        # ------------------------------------------------------------------
        # Export controls
        # ------------------------------------------------------------------

        st.divider()
        st.subheader("Export")
        export_fmt = st.selectbox(
            "Format",
            ["json", "markdown", "csv", "html"],
            horizontal=True,
        )

        col_save, col_db = st.columns(2)

        with col_save:
            if st.button("Download"):
                result = _build_result()
                with tempfile.NamedTemporaryFile(
                    suffix=f".{export_fmt if export_fmt != 'markdown' else 'md'}",
                    delete=False,
                ) as tmp:
                    tmp_path = Path(tmp.name)

                export(result, tmp_path, export_fmt)
                file_bytes = tmp_path.read_bytes()
                tmp_path.unlink(missing_ok=True)

                mime_map = {
                    "json": "application/json",
                    "markdown": "text/markdown",
                    "csv": "text/csv",
                    "html": "text/html",
                }
                ext_map = {"markdown": "md", "json": "json", "csv": "csv", "html": "html"}
                book_slug = (st.session_state["book_title"] or "highlights").replace(" ", "_").lower()
                filename = f"{book_slug}.{ext_map[export_fmt]}"

                st.download_button(
                    label=f"Save {filename}",
                    data=file_bytes,
                    file_name=filename,
                    mime=mime_map[export_fmt],
                )

        with col_db:
            if st.button("Save to Library"):
                result = _build_result()
                db = get_db()
                db.insert_result(result)
                st.success(f"Saved {len(result.quotes)} quote(s) to library.")


# ===========================================================================
# Library tab
# ===========================================================================

with library_tab:
    st.subheader("Quote Library")

    db = get_db()
    all_books = db.all_books()

    search_col, book_col = st.columns([2, 1])
    keyword = search_col.text_input("Search quotes", placeholder="keyword…")
    book_filter = book_col.selectbox(
        "Filter by book",
        ["All books"] + all_books,
    )

    if st.button("Search", key="lib_search"):
        results = db.search(
            keyword=keyword,
            book_title="" if book_filter == "All books" else book_filter,
        )
        if results:
            st.caption(f"{len(results)} quote(s) found.")
            for r in results:
                with st.expander(
                    f"**{r['book_title'] or 'Unknown'}** — {r['quote'][:80]}…"
                ):
                    st.write(r["quote"])
                    st.caption(
                        f"{r['marking_type']} · {r.get('highlight_colour') or '—'} · "
                        f"p.{r.get('page_number') or '—'} · {r['confidence']} confidence · "
                        f"{r['source_image']}"
                    )
        else:
            st.info("No quotes found.")
