#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VENV_DIR="$SCRIPT_DIR/.venv"
LOG_DIR="$SCRIPT_DIR/logs"
LOG_FILE="$LOG_DIR/run_$(date '+%Y-%m-%d_%H-%M-%S').log"

mkdir -p "$LOG_DIR"
exec > >(tee -a "$LOG_FILE") 2>&1

echo "=== Run started: $(date) ==="

# ── Virtual environment ──────────────────────────────────────────────
if [ ! -d "$VENV_DIR" ]; then
    echo "Creating virtual environment..."
    python3 -m venv "$VENV_DIR"
fi

source "$VENV_DIR/bin/activate"

# ── Dependencies ─────────────────────────────────────────────────────
echo "Installing dependencies..."
pip install --quiet --upgrade pip
pip install --quiet -r "$SCRIPT_DIR/requirements.txt"

# ── NLTK data ────────────────────────────────────────────────────────
python3 -c "
import nltk
for pkg in ('punkt', 'punkt_tab', 'stopwords'):
    nltk.download(pkg, quiet=True)
"

# ── spaCy model ──────────────────────────────────────────────────────
if ! python3 -c "import spacy; spacy.load('en_core_web_sm')" 2>/dev/null; then
    echo "Downloading spaCy model..."
    python3 -m spacy download en_core_web_sm --quiet
fi

echo "Environment ready. (venv: $VENV_DIR)"

# ── Run ──────────────────────────────────────────────────────────────
if [ $# -gt 0 ]; then
    echo "Running: $*"
    exec "$@"
else
    echo "Starting Jupyter Notebook..."
    exec jupyter notebook --notebook-dir="$SCRIPT_DIR/notebooks"
fi
