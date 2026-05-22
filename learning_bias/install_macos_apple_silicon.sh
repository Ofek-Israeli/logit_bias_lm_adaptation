#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd -- "${SCRIPT_DIR}/.." && pwd)"
REQ_FILE="${SCRIPT_DIR}/requirements-macos-apple-silicon.txt"

if [[ -n "${PYTHON:-}" ]]; then
  PYTHON_BIN="${PYTHON}"
else
  PYTHON_BIN=""
  for candidate in python3.11 python3.10 python3; do
    if command -v "${candidate}" >/dev/null 2>&1; then
      if "${candidate}" - <<'PY' >/dev/null 2>&1
import sys
raise SystemExit(0 if sys.version_info >= (3, 10) else 1)
PY
      then
        PYTHON_BIN="${candidate}"
        break
      fi
    fi
  done
fi

if [[ "$(uname -s)" != "Darwin" ]]; then
  echo "Warning: this installer is intended for macOS Apple Silicon." >&2
fi

if [[ "$(uname -m)" != "arm64" ]]; then
  echo "Warning: this installer is intended for Apple Silicon Macs (arm64)." >&2
fi

if [[ ! -f "${REPO_ROOT}/pyproject.toml" || ! -d "${REPO_ROOT}/lm_eval" ]]; then
  echo "Could not locate the lm-evaluation-harness repository root." >&2
  exit 1
fi

if [[ ! -f "${REQ_FILE}" ]]; then
  echo "Missing requirements file: ${REQ_FILE}" >&2
  exit 1
fi

if [[ -z "${PYTHON_BIN}" ]]; then
  cat >&2 <<'EOF'
Python 3.10+ is required, but no suitable python was found.

Install Python 3.11, then rerun this script. For example:
  brew install python@3.11
  bash learning_bias/install_macos_apple_silicon.sh

Or pass an explicit interpreter:
  PYTHON=/path/to/python3.11 bash learning_bias/install_macos_apple_silicon.sh
EOF
  exit 1
fi

"${PYTHON_BIN}" - <<'PY'
import sys

if sys.version_info < (3, 10):
    raise SystemExit(
        "Python 3.10+ is required. Install Python 3.11 or rerun with "
        "PYTHON=/path/to/python3.11."
    )

if sys.version_info[:2] != (3, 11):
    print(
        "Note: Python 3.11 is recommended for this project; "
        f"continuing with Python {sys.version.split()[0]}."
    )
PY

cd "${REPO_ROOT}"

echo "Using Python: ${PYTHON_BIN} ($("${PYTHON_BIN}" --version))"
echo "Upgrading pip tooling..."
"${PYTHON_BIN}" -m pip install --upgrade pip setuptools wheel

echo "Installing lm_eval with HuggingFace, math, and IFEval extras..."
"${PYTHON_BIN}" -m pip install -e ".[hf,math,ifeval]"

echo "Installing Apple Silicon learning_bias requirements..."
"${PYTHON_BIN}" -m pip install -r "${REQ_FILE}"

echo "Verifying confirmatory/Pn pipeline imports..."
"${PYTHON_BIN}" - <<'PY'
import importlib

required = ("jsonlines", "yaml", "kconfiglib", "numpy", "pandas")
missing = []
for name in required:
    try:
        importlib.import_module(name)
    except ImportError:
        missing.append(name)
if missing:
    raise SystemExit(f"Missing required packages after install: {', '.join(missing)}")
print("Import check passed:", ", ".join(required))
PY

cat <<EOF

Mac install complete.

Usage notes:
- Use the same Python for make targets, e.g.:
  cd learning_bias
  PYTHON=${PYTHON_BIN} make <target> LB_CONFIG_FILE=...
- Use --device mps for Apple Silicon GPU acceleration when supported.
- Use --device cpu as a fallback.
- CUDA/RAPIDS/vLLM workflows from the Linux requirements are not installed on macOS.
- If you need pdflatex for PDF plots, install a macOS TeX distribution separately.
EOF
