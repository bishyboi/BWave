#!/usr/bin/env bash
# Creates .venv and installs dependencies. Usage: ./scripts/setup_venv.sh [--dev]
set -euo pipefail

cd "$(dirname "$0")/.."

PYTHON_VERSION="${PYTHON_VERSION:-3.13}"
REQUIREMENTS="requirements.txt"
[[ "${1:-}" == "--dev" ]] && REQUIREMENTS="requirements-dev.txt"

if [[ ! -d .venv ]]; then
    echo "Creating virtual environment with Python ${PYTHON_VERSION}..."
    if command -v py >/dev/null 2>&1; then
        py "-${PYTHON_VERSION}" -m venv .venv
    else
        "python${PYTHON_VERSION}" -m venv .venv
    fi
fi

# Windows venvs use Scripts/, POSIX venvs use bin/
if [[ -x .venv/Scripts/python.exe ]]; then
    VENV_PY=.venv/Scripts/python.exe
    ACTIVATE=.venv/Scripts/activate
else
    VENV_PY=.venv/bin/python
    ACTIVATE=.venv/bin/activate
fi

"$VENV_PY" -m pip install --upgrade pip
"$VENV_PY" -m pip install -r "$REQUIREMENTS"

echo
echo "Done. Activate with:  source $ACTIVATE"
echo "Run the app with:     streamlit run app.py"
