# Book Highlight Extractor

Extract underlined, highlighted, and margin-marked passages from book page photographs using a **fully local** vision LLM — no cloud APIs, no data leaving your machine.

## Requirements

| Tool | Version |
|---|---|
| [uv](https://astral.sh/uv) | latest |
| [Ollama](https://ollama.com) | latest |
| Python | 3.11+ |
| macOS (Apple Silicon) | M1 / M2 / M3 |

---

## Quick Start

```bash
# 1. Clone and enter the repo
git clone https://github.com/indicium15/book-highlight-extraction.git
cd book-highlight-extraction

# 2. One-command setup (installs deps, pulls model)
./setup.sh

# 3a. CLI — process a folder of images
uv run python -m src.extract ./my_book_pages/ -o output/quotes.json

# 3b. Web UI
uv run streamlit run app.py
```

---

## CLI Usage

```
Usage: python -m src.extract [OPTIONS] FOLDER

  Extract highlighted passages from book-page images in FOLDER.

Options:
  -o, --output TEXT         Output file path.  [default: output/quotes.json]
  --format [json|markdown|csv|html]
                            [default: json]
  --title TEXT              Book title.
  --author TEXT             Book author.
  --config TEXT             Path to config.yaml.  [default: config.yaml]
  --save-db / --no-save-db  Persist to SQLite database.  [default: save-db]
  --help                    Show this message and exit.
```

### Examples

```bash
# Basic JSON export
uv run python -m src.extract ./pages/ --title "Dune" --author "Frank Herbert"

# Export as Markdown
uv run python -m src.extract ./pages/ --format markdown -o output/dune.md

# Watch a folder for new images (auto-process)
uv run python -m src.extract ./watched/ --watch
```

---

## Web UI

```bash
uv run streamlit run app.py
```

Open [http://localhost:8501](http://localhost:8501).

Features:
- Drag-and-drop single or batch image upload
- Live progress bar during extraction
- Side-by-side quote editing before export
- Download as JSON / Markdown / CSV / HTML
- Persistent quote library with search

---

## Configuration

Edit `config.yaml` to customise behaviour:

```yaml
model:
  name: qwen3.5:9b      # Any Ollama vision model
  timeout: 120
  max_retries: 3

extraction:
  max_long_edge_pixels: 2048   # 0 = full resolution; lower = smaller payloads

deduplication:
  enabled: true
  similarity_threshold: 90

output:
  default_format: json
  output_dir: output/
```

---

## Output Schema

```json
{
  "book": { "title": "Dune", "author": "Frank Herbert" },
  "extracted_at": "2026-04-02T10:00:00+08:00",
  "quotes": [
    {
      "id": "uuid",
      "quote": "I must not fear. Fear is the mind-killer.",
      "marking_type": "underline | highlight | margin_line",
      "highlight_colour": "yellow | pink | green | blue | unknown | null",
      "page_number": 8,
      "source_image": "page_001.jpg",
      "confidence": "high | medium | low",
      "extracted_at": "2026-04-02T10:00:00+08:00"
    }
  ]
}
```

---

## Project Structure

```
book-highlight-extractor/
├── setup.sh              # One-command install
├── config.yaml           # User-configurable settings
├── pyproject.toml
├── app.py                # Streamlit UI
│
├── src/
│   ├── extract.py        # Core extraction + CLI
│   ├── prompt.py         # Prompt templates
│   ├── dedup.py          # Fuzzy de-duplication
│   ├── output.py         # JSON / MD / CSV / HTML exporters
│   ├── db.py             # SQLite persistence
│   ├── schema.py         # Data model + validation
│   ├── config.py         # Config loader
│   └── watcher.py        # Folder watch mode
│
├── tests/
│   ├── test_extract.py
│   ├── test_dedup.py
│   └── test_output.py
│
└── output/               # Default output directory
```

---

## Running Tests

```bash
uv run pytest
# With coverage
uv run pytest --cov=src --cov-report=term-missing
```

---

## Troubleshooting

**`ollama: command not found`**
Install Ollama from [https://ollama.com/download](https://ollama.com/download), then run `ollama serve` in a separate terminal.

**Model times out**
Increase `model.timeout` in `config.yaml`. First run after a cold start is slower.

**Poor extraction quality**
- Ensure photos are well-lit and in focus.
- Try a larger model (e.g. `qwen2.5vl:72b`) if RAM allows.
- Adjust the prompt in `src/prompt.py`.
