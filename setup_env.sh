#!/usr/bin/env bash
# =============================================================================
# setup_env.sh
# Creates a Python virtual environment and installs all project dependencies.
#
# Usage:
#   chmod +x setup_env.sh
#   ./setup_env.sh            # uses default env name: .venv
#   ./setup_env.sh myenv      # uses custom env name
# =============================================================================

set -euo pipefail

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
ENV_NAME="${1:-.venv}"
PYTHON_MIN="3.10"
REQUIREMENTS="requirements.txt"

# ---------------------------------------------------------------------------
# Colour helpers
# ---------------------------------------------------------------------------
GREEN="\033[0;32m"; YELLOW="\033[1;33m"; RED="\033[0;31m"; RESET="\033[0m"
info()    { echo -e "${GREEN}[INFO]${RESET}  $*"; }
warn()    { echo -e "${YELLOW}[WARN]${RESET}  $*"; }
error()   { echo -e "${RED}[ERROR]${RESET} $*"; exit 1; }

# ---------------------------------------------------------------------------
# 1. Locate a suitable Python interpreter (3.10+)
# ---------------------------------------------------------------------------
info "Looking for Python ${PYTHON_MIN}+ ..."

PYTHON_BIN=""
for candidate in python3.12 python3.11 python3.10 python3 python; do
    if command -v "$candidate" &>/dev/null; then
        version=$("$candidate" -c "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}')" 2>/dev/null || echo "0.0")
        major=$(echo "$version" | cut -d. -f1)
        minor=$(echo "$version" | cut -d. -f2)
        req_major=$(echo "$PYTHON_MIN" | cut -d. -f1)
        req_minor=$(echo "$PYTHON_MIN" | cut -d. -f2)
        if [[ "$major" -gt "$req_major" ]] || { [[ "$major" -eq "$req_major" ]] && [[ "$minor" -ge "$req_minor" ]]; }; then
            PYTHON_BIN="$candidate"
            info "  Found: $(command -v $candidate) (Python $version)"
            break
        fi
    fi
done

[[ -z "$PYTHON_BIN" ]] && error "Python ${PYTHON_MIN}+ not found. Install it first:\n  macOS:  brew install python@3.11\n  Ubuntu: sudo apt install python3.11 python3.11-venv"

# ---------------------------------------------------------------------------
# 2. Create virtual environment
# ---------------------------------------------------------------------------
if [[ -d "$ENV_NAME" ]]; then
    warn "Environment '${ENV_NAME}' already exists — skipping creation."
    warn "To recreate it: rm -rf ${ENV_NAME} && ./setup_env.sh"
else
    info "Creating virtual environment: ${ENV_NAME}/"
    "$PYTHON_BIN" -m venv "$ENV_NAME"
    info "  Done."
fi

# ---------------------------------------------------------------------------
# 3. Activate and upgrade pip / setuptools
# ---------------------------------------------------------------------------
info "Activating environment and upgrading pip ..."
# shellcheck disable=SC1091
source "${ENV_NAME}/bin/activate"

pip install --quiet --upgrade pip setuptools wheel
info "  pip $(pip --version | awk '{print $2}')"

# ---------------------------------------------------------------------------
# 4. Install project requirements
# ---------------------------------------------------------------------------
[[ ! -f "$REQUIREMENTS" ]] && error "'${REQUIREMENTS}' not found. Run this script from the project root."

info "Installing dependencies from ${REQUIREMENTS} ..."
pip install --quiet -r "$REQUIREMENTS"
info "  All packages installed successfully."

# ---------------------------------------------------------------------------
# 5. Create .env from template if it doesn't exist
# ---------------------------------------------------------------------------
if [[ ! -f ".env" ]]; then
    if [[ -f ".env.example" ]]; then
        cp .env.example .env
        info "Created .env from .env.example — fill in your API keys."
    else
        info "Creating blank .env file ..."
        cat > .env <<'EOF'
# ── LLM ────────────────────────────────
OPENAI_API_KEY=

# ── SEC Filings ─────────────────────────
SEC_API_KEY=

# ── News ────────────────────────────────
NEWS_API_KEY=

# ── Phase 2: Vector store ────────────────
# PINECONE_API_KEY=
# PINECONE_ENV=
EOF
        info "  Created .env — add your API keys before running the app."
    fi
else
    warn ".env already exists — skipping."
fi

# ---------------------------------------------------------------------------
# 6. Verify key imports
# ---------------------------------------------------------------------------
info "Verifying key package imports ..."

"${ENV_NAME}/bin/python" - <<'PYCHECK'
import sys
checks = [
    ("langchain",        "langchain"),
    ("langchain_openai", "langchain-openai"),
    ("openai",           "openai"),
    ("yfinance",         "yfinance"),
    ("pandas",           "pandas"),
    ("pydantic",         "pydantic"),
    ("dotenv",           "python-dotenv"),
    ("chainlit",         "chainlit"),
    ("pdfplumber",       "pdfplumber"),
    ("pytest",           "pytest"),
]
failed = []
for module, pkg in checks:
    try:
        __import__(module)
        print(f"  ✔  {pkg}")
    except ImportError:
        print(f"  ✘  {pkg}  ← FAILED")
        failed.append(pkg)

if failed:
    print(f"\n[ERROR] Failed imports: {', '.join(failed)}")
    sys.exit(1)
else:
    print("\nAll imports OK.")
PYCHECK

# ---------------------------------------------------------------------------
# 7. Summary
# ---------------------------------------------------------------------------
echo ""
echo -e "${GREEN}============================================================${RESET}"
echo -e "${GREEN}  Environment ready!${RESET}"
echo -e "${GREEN}============================================================${RESET}"
echo ""
echo "  Activate:   source ${ENV_NAME}/bin/activate"
echo "  Run app:    chainlit run ui/app.py"
echo "  Run tests:  pytest tests/ -v -m 'not integration'"
echo "  Deactivate: deactivate"
echo ""