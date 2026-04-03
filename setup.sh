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

# Prefer Apple clang so CMake can link against the system SDK (Metal builds).
export CC="${CC:-/usr/bin/clang}"
export CXX="${CXX:-/usr/bin/clang++}"
export CMAKE_ARGS="${CMAKE_ARGS:--DLLAMA_METAL=on}"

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
# 3. Model files (llama.cpp / GGUF)
# ---------------------------------------------------------------------------
info "Inference uses llama-cpp-python with local GGUF files (no Ollama)."
warn "Set model.gguf_path and model.mmproj_path in config.yaml to your vision-language"
warn "model and projector (e.g. Qwen-VL GGUF + mmproj from Hugging Face)."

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
