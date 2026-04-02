#!/usr/bin/env bash
# setup.sh — one-command install for Book Highlight Extractor
# Tested on macOS (Apple Silicon M1).
set -euo pipefail

GREEN='\033[0;32m'
YELLOW='\033[1;33m'
RED='\033[0;31m'
NC='\033[0m'

info()    { echo -e "${GREEN}[setup]${NC} $*"; }
warn()    { echo -e "${YELLOW}[warn]${NC}  $*"; }
error()   { echo -e "${RED}[error]${NC} $*" >&2; exit 1; }

# ---------------------------------------------------------------------------
# 1. Check for uv
# ---------------------------------------------------------------------------
if ! command -v uv &>/dev/null; then
  warn "uv not found. Installing via the official installer…"
  curl -LsSf https://astral.sh/uv/install.sh | sh
  # Add to PATH for this session
  export PATH="$HOME/.local/bin:$PATH"
fi
info "uv $(uv --version)"

# ---------------------------------------------------------------------------
# 2. Create virtualenv and install dependencies
# ---------------------------------------------------------------------------
info "Creating virtual environment and installing dependencies…"
uv sync --extra dev

# ---------------------------------------------------------------------------
# 3. Check for Ollama
# ---------------------------------------------------------------------------
if ! command -v ollama &>/dev/null; then
  warn "Ollama not found."
  echo ""
  echo "  Install Ollama from: https://ollama.com/download"
  echo "  Then run:  ollama pull qwen2.5vl:7b"
  echo ""
else
  info "Ollama found: $(ollama --version 2>/dev/null || echo 'unknown version')"

  MODEL=$(python -c "import yaml; c=yaml.safe_load(open('config.yaml')); print(c['model']['name'])" 2>/dev/null || echo "qwen2.5vl:7b")
  info "Pulling model '${MODEL}' (this may take a few minutes on first run)…"
  ollama pull "${MODEL}" || warn "Could not pull model — make sure Ollama is running: 'ollama serve'"
fi

# ---------------------------------------------------------------------------
# 4. Create output directory
# ---------------------------------------------------------------------------
mkdir -p output
info "Output directory ready: ./output/"

# ---------------------------------------------------------------------------
# Done
# ---------------------------------------------------------------------------
echo ""
echo -e "${GREEN}✓ Setup complete!${NC}"
echo ""
echo "  CLI:  uv run python -m src.extract ./my_book_pages/ -o output/quotes.json"
echo "  UI:   uv run streamlit run app.py"
echo "  Tests: uv run pytest"
echo ""
