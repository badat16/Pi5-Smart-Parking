#!/usr/bin/env bash
# =============================================================================
# Automated Setup Script for Smart Parking System on Raspberry Pi 5
# Tested on Raspberry Pi OS (64-bit Debian 12/13 Bookworm/Trixie)
# =============================================================================

set -e

echo "=================================================================="
echo "  Setting up Smart Parking Management System on Raspberry Pi 5   "
echo "=================================================================="

# 1. Update system packages & install OS dependencies (CV, WebRTC, mDNS, TLS, GPIO)
echo -e "\n[1/6] Updating system packages and installing OS dependencies..."
sudo apt update && sudo apt upgrade -y
sudo apt install -y \
    python3-pip \
    python3-venv \
    python3-dev \
    python3-opencv \
    python3-gpiozero \
    python3-lgpio \
    libgl1 \
    libglib2.0-0 \
    libcap-dev \
    libssl-dev \
    libffi-dev \
    ffmpeg \
    libopenblas-dev \
    v4l-utils \
    libcamera-tools \
    avahi-daemon \
    avahi-utils \
    git \
    wget \
    unzip

# Enable Avahi mDNS daemon for .local LAN domain discovery
sudo systemctl enable --now avahi-daemon || true

# 2. Setup Python Virtual Environment
echo -e "\n[2/6] Creating Python virtual environment (.venv)..."
if [ ! -d ".venv" ]; then
    python3 -m venv .venv --system-site-packages
    echo "[OK] Virtual environment created."
else
    echo "[INFO] Virtual environment already exists."
fi

# 3. Activate environment & upgrade pip
echo -e "\n[3/6] Activating virtual environment & upgrading pip..."
source .venv/bin/activate
pip install --upgrade pip setuptools wheel

# 4. Install Python dependencies
echo -e "\n[4/6] Installing Python libraries from requirements.txt..."
pip install -r requirements.txt

# 5. Download and verify AI models
echo -e "\n[5/6] Downloading and verifying AI models (InsightFace & YOLO nano)..."
python3 models/download_models.py

# 6. Prepare executable scripts & Local Root CA certificates for LAN HTTPS
echo -e "\n[6/6] Finalizing scripts and generating Local Root CA / HTTPS certificates..."
chmod +x main_parking_system.py demo_face.py demo_plate.py demo_tracking.py test_barrier_hardware.py setup_mdns_https.sh
./setup_mdns_https.sh || true

echo -e "\n=================================================================="
echo "  [SUCCESS] CÀI ĐẶT HOÀN TẤT TRÊN RASPBERRY PI 5!                "
echo "=================================================================="
echo "Để chạy hệ thống, hãy thực hiện:"
echo "  1. Kích hoạt môi trường:  source .venv/bin/activate"
echo "  2. Chạy kèm HTTPS + mDNS: python3 main_parking_system.py --https"
echo "  3. Chạy không màn hình:   python3 main_parking_system.py --headless --https"
echo "  4. Kiểm tra phần cứng:    python3 test_barrier_hardware.py"
echo "  5. Chạy bộ benchmark:     python3 benchmark_tools/run_all.py"
echo "=================================================================="
