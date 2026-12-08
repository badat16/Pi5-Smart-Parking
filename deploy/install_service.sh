#!/usr/bin/env bash
# =============================================================================
# Install / Manage systemd Background Service for Pi5-Smart-Parking
# Usage:
#   ./deploy/install_service.sh                        # Install & start (HTTPS + Headless)
#   ./deploy/install_service.sh --cam-tracking 2 --cam-gate 0 --port 5000
#   ./deploy/install_service.sh --http                 # Use HTTP instead of HTTPS
#   ./deploy/install_service.sh --dry-run              # Preview unit file without installing
#   ./deploy/install_service.sh --uninstall            # Stop, disable, and remove service
# =============================================================================
set -euo pipefail

SERVICE_NAME="smart-parking"
UNIT_PATH="/etc/systemd/system/${SERVICE_NAME}.service"
PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
RUN_USER="${SUDO_USER:-$(id -un)}"
RUN_GROUP="$(id -gn "${RUN_USER}")"

CAM_TRACKING=2
CAM_GATE=0
WEB_PORT=5000
USE_HTTPS=true
DRY_RUN=false
UNINSTALL=false

while [[ $# -gt 0 ]]; do
    case "$1" in
        --cam-tracking) CAM_TRACKING="$2"; shift 2 ;;
        --cam-gate)     CAM_GATE="$2"; shift 2 ;;
        --port)         WEB_PORT="$2"; shift 2 ;;
        --http)         USE_HTTPS=false; shift ;;
        --https)        USE_HTTPS=true; shift ;;
        --dry-run)      DRY_RUN=true; shift ;;
        --uninstall)    UNINSTALL=true; shift ;;
        -h|--help)
            sed -n '2,10p' "$0"
            exit 0
            ;;
        *)
            echo "[ERROR] Unknown argument: $1" >&2
            exit 1
            ;;
    esac
done

if [[ "${UNINSTALL}" == "true" ]]; then
    echo "[Service] Stopping and removing ${SERVICE_NAME}.service..."
    sudo systemctl stop "${SERVICE_NAME}.service" 2>/dev/null || true
    sudo systemctl disable "${SERVICE_NAME}.service" 2>/dev/null || true
    sudo rm -f "${UNIT_PATH}"
    sudo systemctl daemon-reload
    echo "[OK] ${SERVICE_NAME}.service uninstalled."
    exit 0
fi

PYTHON_BIN="${PROJECT_DIR}/.venv/bin/python"
if [[ ! -x "${PYTHON_BIN}" ]]; then
    PYTHON_BIN="$(command -v python3)"
fi

HTTPS_FLAG=""
if [[ "${USE_HTTPS}" == "true" ]]; then
    HTTPS_FLAG=" --https"
fi

# Build supplementary groups that actually exist on this OS
SUPP_GROUPS=()
for grp in video gpio; do
    if getent group "${grp}" >/dev/null 2>&1; then
        SUPP_GROUPS+=("${grp}")
    fi
done
SUPP_LINE=""
if [[ ${#SUPP_GROUPS[@]} -gt 0 ]]; then
    SUPP_LINE="SupplementaryGroups=${SUPP_GROUPS[*]}"
fi

UNIT_CONTENT="[Unit]
Description=Pi5 Smart Parking Management System (Dual-Camera AI + Web Dashboard)
After=network-online.target avahi-daemon.service
Wants=network-online.target

[Service]
Type=simple
User=${RUN_USER}
Group=${RUN_GROUP}
${SUPP_LINE}
WorkingDirectory=\"${PROJECT_DIR}\"
Environment=PYTHONUNBUFFERED=1
ExecStart=\"${PYTHON_BIN}\" \"${PROJECT_DIR}/main_parking_system.py\" --headless${HTTPS_FLAG} --cam-tracking ${CAM_TRACKING} --cam-gate ${CAM_GATE} --web-port ${WEB_PORT}
Restart=always
RestartSec=5
KillSignal=SIGTERM
TimeoutStopSec=15
StandardOutput=journal
StandardError=journal

[Install]
WantedBy=multi-user.target
"

if [[ "${DRY_RUN}" == "true" ]]; then
    echo "=== Dry Run: Generated ${UNIT_PATH} ==="
    printf "%s" "${UNIT_CONTENT}"
    exit 0
fi

echo "[1/3] Installing systemd unit to ${UNIT_PATH}..."
printf "%s" "${UNIT_CONTENT}" | sudo tee "${UNIT_PATH}" >/dev/null

echo "[2/3] Reloading systemd and enabling ${SERVICE_NAME}.service..."
sudo systemctl daemon-reload
sudo systemctl enable --now "${SERVICE_NAME}.service"

echo "[3/3] Service status:"
sudo systemctl status "${SERVICE_NAME}.service" --no-pager -l || true

echo ""
echo "=================================================================="
echo "  [OK] ${SERVICE_NAME}.service đã được cài đặt và tự chạy khi bật Pi!"
echo "=================================================================="
echo "Các lệnh quản lý nhanh:"
echo "  - Xem log trực tiếp : journalctl -u ${SERVICE_NAME} -f"
echo "  - Khởi động lại     : sudo systemctl restart ${SERVICE_NAME}"
echo "  - Tạm dừng          : sudo systemctl stop ${SERVICE_NAME}"
echo "  - Gỡ cài đặt        : ./deploy/install_service.sh --uninstall"
echo "=================================================================="
