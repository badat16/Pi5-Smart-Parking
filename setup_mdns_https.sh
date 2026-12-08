#!/usr/bin/env bash
# =============================================================================
# Setup Local mDNS (smartparking.local) & Local Root CA HTTPS for Raspberry Pi 5
# =============================================================================
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON_BIN="${PROJECT_DIR}/.venv/bin/python"
if [[ ! -x "${PYTHON_BIN}" ]]; then
    PYTHON_BIN="python3"
fi

echo "=================================================================="
echo "  SMART PARKING - SETUP mDNS (smartparking.local) & LOCAL CA HTTPS"
echo "=================================================================="

# 1. Install zeroconf in virtual environment if missing (enables smartparking.local without root)
if ! "${PYTHON_BIN}" -c "import zeroconf" >/dev/null 2>&1; then
    echo "[1/3] Installing Python 'zeroconf' for automatic .local mDNS broadcasting..."
    if [[ -x "${PROJECT_DIR}/.venv/bin/pip" ]]; then
        "${PROJECT_DIR}/.venv/bin/pip" install --quiet zeroconf
    else
        pip3 install --quiet zeroconf
    fi
else
    echo "[1/3] Python 'zeroconf' is already installed."
fi

# 2. Generate / refresh Local Root CA & SAN-complete Server Certificate
echo "[2/3] Generating/updating Local Root CA and Server TLS certificate..."
"${PYTHON_BIN}" - << 'EOF'
from pathlib import Path
import config
from web.app import ensure_self_signed_cert, _get_local_dns_names, _get_local_ips

cert_path, key_path = ensure_self_signed_cert(
    Path(config.WEB_SSL_CERT),
    Path(config.WEB_SSL_KEY),
    ca_cert_path=Path(config.WEB_SSL_CA_CERT),
    ca_key_path=Path(config.WEB_SSL_CA_KEY),
    local_domain=config.WEB_LOCAL_DOMAIN,
)
print(f"  -> Root CA : {config.WEB_SSL_CA_CERT}")
print(f"  -> Cert    : {cert_path}")
print(f"  -> Key     : {key_path}")
print(f"  -> DNS SANs: {_get_local_dns_names(config.WEB_LOCAL_DOMAIN)}")
print(f"  -> IP  SANs: ['127.0.0.1'] + {_get_local_ips()}")
EOF

# 3. Print quick usage & trust instructions
LAN_IP="$("${PYTHON_BIN}" -c "from core.mdns_service import get_primary_lan_ip; print(get_primary_lan_ip() or '<PI_IP>')")"
SYS_DOMAIN="$("${PYTHON_BIN}" -c "from core.mdns_service import get_system_local_domain; print(get_system_local_domain())")"

echo ""
echo "[3/3] Setup complete! Start the system with HTTPS enabled:"
echo "      ${PYTHON_BIN} main_parking_system.py --https"
echo ""
echo "Access URLs on your LAN:"
echo "  - https://smartparking.local:5000"
echo "  - https://${SYS_DOMAIN}:5000"
echo "  - https://${LAN_IP}:5000"
echo ""
echo "To remove browser HTTPS warnings permanently (install ONCE per device):"
echo "  1. Open https://${LAN_IP}:5000/certs/ca.crt (or open Sidebar -> 'Tải Chứng Chỉ Root CA')."
echo "  2. Install 'SmartParking-RootCA.crt':"
echo "     - Android : Settings -> Security -> Encryption & credentials -> Install a certificate -> CA certificate"
echo "     - iOS/iPad: Install Profile -> Settings -> General -> About -> Certificate Trust Settings -> Enable full trust"
echo "     - Windows : Double-click .crt -> Install Certificate -> Local Machine -> Trusted Root Certification Authorities"
echo "     - macOS   : Open in Keychain Access -> System -> Always Trust"
echo "=================================================================="
