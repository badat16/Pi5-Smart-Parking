#!/usr/bin/env bash
# =============================================================================
# One-Click Desktop Launcher for Pi5 Smart Parking System
# Opens the Unified Single-Window GUI + HTTPS Web Dashboard (mDNS)
# =============================================================================
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${PROJECT_DIR}"

PYTHON_BIN="${PROJECT_DIR}/.venv/bin/python"
if [[ ! -x "${PYTHON_BIN}" ]]; then
    PYTHON_BIN="python3"
fi

exec "${PYTHON_BIN}" "${PROJECT_DIR}/main_parking_system.py" --https --cam-tracking 2 --cam-gate 0 "$@"
