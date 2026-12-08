# 🚗 Hệ Thống Quản Lý Bãi Đỗ Xe Thông Minh (Phiên Bản Raspberry Pi 5)
### Smart Parking Management & Vehicle Localization System - Raspberry Pi 5 Edition

<p align="center">
  <b>Tối ưu hóa chuyên biệt cho phần cứng Raspberry Pi 5 (Quad-Core Cortex-A76 @ 2.4GHz, Raspberry Pi OS 64-bit)</b>
</p>

---

## 📌 Giới Thiệu & Kiến Trúc Hệ Thống

Hệ thống được thiết kế cho **Raspberry Pi 5** theo kiến trúc **Dual-Camera** kết hợp Web Dashboard phân quyền, tích hợp trọn vẹn các phân hệ sau:

1. 🔍 **Nhận diện Biển số xe (ALPR) + Bỏ phiếu đa khung hình (Multi-frame OCR Voting)**:
   - Phát hiện vùng biển số bằng YOLOv5 Nano + OCR siêu tốc với **`fast-plate-ocr` (ONNX Runtime)** (tự fallback về Deskew RAM + YOLOv5 OCR nếu cần).
   - Lấy mẫu liên tiếp nhiều khung hình (`GATE_OCR_VOTE_FRAMES = 5`), lọc theo độ tin cậy trung bình ký tự (`PLATE_FAST_OCR_MIN_CONF`) và độ dài tối thiểu (`PLATE_MIN_LENGTH = 4`) — giữ nguyên tính linh hoạt cho cả biển số ngẫu nhiên.
2. 👤 **Nhận diện Khuôn mặt Tài xế (Face Recognition)**:
   - InsightFace `buffalo_sc` trên **ONNX Runtime CPU** (4 luồng Cortex-A76), trích xuất vector 512 chiều và tính Cosine Similarity.
   - Hỗ trợ **quét mặt tìm tất cả các xe trùng khớp** trong trường hợp 1 người gửi nhiều xe cùng lúc.
3. 🚗 **Phát hiện, Theo dõi Xe & Bản đồ 12 Ô Đỗ (Vehicle Tracking)**:
   - YOLOv8 Nano + Lightweight Centroid/Velocity Tracker theo dõi 4 khu (`A`, `B`, `C`, `D`) × 3 ô (`A1..D3`).
   - **Auto-Reconnect `CameraStream`**: Tự động kết nối lại webcam USB / RTSP / Picamera2 nếu mất tín hiệu giữa chừng.
   - **Hoán đổi 2 Camera trực tiếp (`[W]` hoặc nút Web)**: Đổi nhanh giữa Camera Tracking và Camera Cổng mà không cần khởi động lại.
4. 🏗️ **Xác Thực Kép Tại Cổng (Strict Dual Verification)**:
   - **Check-in (Xe Vào)**: Bắt buộc nhận diện được cả **khuôn mặt tài xế** và **biển số hợp lệ** (qua bỏ phiếu đa khung hình) → Lưu phiên vào SQLite → Mở barrier vào (GPIO 5) và tự đóng sau 5 giây.
   - **Check-out (Xe Ra)**: Bắt buộc xác thực **Đúng Biển Số** khớp phiên đang gửi **VÀ Đúng Khuôn Mặt** (`Cosine Similarity >= 0.45`). Nếu thiếu biển số, sai biển số hoặc sai khuôn mặt → Khóa barrier ra và phát cảnh báo.
5. 🌐 **Web Dashboard Phân Quyền (WebRTC UDP + MJPEG Fallback + mDNS + Local CA HTTPS)**:
   - Chuyển trang linh hoạt bằng **Sidebar ẩn/hiện (`☰`)**:
     - **Trang Khách Hàng (`/`)**: Không cần đăng nhập; cung cấp chức năng **Quét mặt tìm xe** trực tiếp từ camera thiết bị (PC/Điện thoại, hỗ trợ chụp từ camera ĐT, kéo thả, dán ảnh `Ctrl+V`) và liệt kê toàn bộ xe trùng khớp (biển số, vị trí ô đỗ, thời gian đã gửi).
     - **Trang Quản Trị (`/admin`)**: Bảo vệ bằng đăng nhập (`admin` / `1`); xem 2 luồng camera trực tiếp (WebRTC/MJPEG), theo dõi FPS/CPU/RAM/Nhiệt độ, điều khiển Check-in/Check-out/Barrier/Đổi 2 Camera, và **xóa xe & dữ liệu xe đang đỗ** (nút `✕` hiện ở góc phải khi hover lên ô đỗ hoặc dòng lịch sử).
     - **Trang Thống Kê & Báo Cáo (`/admin/reports`)**: Xem tổng quan lưu lượng, biểu đồ cột 14 ngày & 24 khung giờ cao điểm, Top biển số, tìm kiếm/lọc lịch sử theo biển số/tài xế/trạng thái/khoảng ngày, và xuất báo cáo **CSV (UTF-8 BOM)** hoặc **Excel (`.xlsx`)** nguyên bản.

---

## 🌐 Truy Cập Web Dashboard, Tên Miền Nội Bộ (mDNS) & HTTPS

### 1. Bật tên miền nội bộ `smartparking.local` & chứng chỉ Root CA (khuyên dùng)
Để trình duyệt trên **cả PC lẫn Điện thoại** mở được camera trực tiếp (`getUserMedia`) mà không bị chặn do HTTP thường:

```bash
# Chạy 1 lần để cài zeroconf và tạo cặp chứng chỉ Local Root CA + Server Cert
chmod +x setup_mdns_https.sh
./setup_mdns_https.sh

# Khởi chạy hệ thống ở chế độ HTTPS + mDNS
source .venv/bin/activate
python3 main_parking_system.py --https
```

Sau khi chạy, truy cập bằng bất kỳ địa chỉ nào trong cùng mạng Wi-Fi / LAN:
- `https://smartparking.local:5000`
- `https://<hostname>.local:5000` (ví dụ `https://badatRaspPi5.local:5000`)
- `https://<IP_LAN_CUA_PI>:5000`

> [!TIP]
> **Xóa cảnh báo HTTPS vĩnh viễn trên điện thoại & PC**: Mở Sidebar (`☰`) → bấm **`📜 Tải Chứng Chỉ Root CA`** (hoặc truy cập `/certs/ca.crt`) để tải `SmartParking-RootCA.crt` và cài tin cậy 1 lần. Khi Pi 5 đổi mạng Wi-Fi / đổi IP LAN, server sẽ tự động ký lại `cert.pem` bằng cùng Root CA đó.

### 2. Phân quyền & Tài khoản mặc định
- **Trang Khách Hàng**: `/` (truy cập tự do).
- **Trang Quản Trị**: `/admin` và **Thống kê & Báo cáo**: `/admin/reports` (tự động chuyển về `/login`).
- **Tài khoản Admin mặc định** (cấu hình trong `config.py`):
  - Tên đăng nhập: `admin`
  - Mật khẩu: `1`

---

## ⚙️ Yêu Cầu Phần Cứng Khuyến Nghị

- **Bo mạch**: Raspberry Pi 5 (bản 4GB hoặc 8GB RAM).
- **Hệ điều hành**: Raspberry Pi OS 64-bit (Debian 12/13 Bookworm/Trixie).
- **Tản nhiệt**: Bắt buộc trang bị **Raspberry Pi Active Cooler** để duy trì xung nhịp 2.4GHz ổn định.
- **Camera**: 2x USB Webcam (1 camera toàn cảnh bãi đỗ cho Tracking, 1 camera đặt tại cổng cho Biển số + Khuôn mặt) hoặc Pi Camera Module.
- **Phần cứng Barrier & Nút Nhấn**:
  - 2x Động cơ Servo 9G SG90 (180°) cho cổng Vào và cổng Ra.
  - 2x Nút nhấn cơ học (Push button NO/COM).
  - Nguồn 5V ngoài cho Servo (nối chung mass GND với Pi).

---

## 🔌 Sơ Đồ Đấu Nối Chân Vật Lý (Raspberry Pi 5 Pinout)

| Thiết bị | Dây / Chân linh kiện | Tên GPIO (BCM) | Số Chân Vật Lý Pi 5 | Mô tả chức năng |
|---|---|---|---|---|
| 🚧 **Servo Vào** | Tín hiệu (Cam/Vàng) | **GPIO 5** | **Chân 29** | Mở/Đóng Barrier Xe Vào (0° - 90°) |
| 🚧 **Servo Ra** | Tín hiệu (Cam/Vàng) | **GPIO 6** | **Chân 31** | Mở/Đóng Barrier Xe Ra (0° - 90°) |
| 🔘 **Nút Nhấn Vào** | Chân NO | **GPIO 23** | **Chân 16** | Ấn nút để Check-in (Khuôn mặt + Biển số) |
| 🔘 **Nút Nhấn Ra** | Chân NO | **GPIO 24** | **Chân 18** | Ấn nút để Check-out (Xác thực kép) |
| ⏚ **GND Servo** | Dây Nâu / Đen | GND | **Chân 30 / 34** | Chân mass cho 2 Servo |
| ⏚ **GND Nút Nhấn** | Chân COM của nút | GND | **Chân 14 / 20** | Kéo GPIO xuống GND khi ấn nút |
| ⚡ **GND Chung Nguồn** | Mass nguồn ngoài 5V | GND | **Chân 39** | **Bắt buộc**: Nối chung GND giữa Pi và nguồn 5V Servo |

> [!TIP]
> **Chống rung rè (Anti-jitter)**: `BarrierController` tự động gọi `detach()` ngắt PWM sau `0.8s` khi servo quay xong, giúp servo SG90 không bị rè, nóng hay sụt áp.

---

## 🚀 Hướng Dẫn Cài Đặt

### Cách 1: Cài đặt tự động 1-Click (Khuyên dùng)
```bash
chmod +x setup_rpi5.sh
./setup_rpi5.sh
```
Script tự động cài đầy đủ gói hệ thống (`opencv`, `ffmpeg`, `avahi-daemon`, `gpiozero/lgpio`, `libssl-dev`), tạo `.venv`, cài toàn bộ `requirements.txt`, tải mô hình AI và khởi tạo chứng chỉ HTTPS/mDNS.

### Cách 2: Cài đặt thủ công
```bash
sudo apt update && sudo apt install -y \
    python3-pip python3-venv python3-dev python3-opencv python3-gpiozero python3-lgpio \
    libgl1 libglib2.0-0 libcap-dev libssl-dev libffi-dev ffmpeg libopenblas-dev \
    v4l-utils libcamera-tools avahi-daemon avahi-utils git wget unzip

python3 -m venv .venv --system-site-packages
source .venv/bin/activate
pip install --upgrade pip setuptools wheel
pip install -r requirements.txt
python3 models/download_models.py
./setup_mdns_https.sh
```

---

## 🖥️ Hướng Dẫn Chạy Chương Trình

Luôn kích hoạt môi trường ảo trước khi chạy:
```bash
source .venv/bin/activate
```

### 1. Chạy Hệ Thống Chính (`main_parking_system.py`)
```bash
# Chạy đầy đủ GUI + Web Dashboard (HTTP)
python3 main_parking_system.py --cam-tracking 2 --cam-gate 0

# Chạy kèm HTTPS + mDNS (khuyên dùng để mở camera trên điện thoại/PC)
python3 main_parking_system.py --cam-tracking 2 --cam-gate 0 --https

# Chạy Headless qua SSH (không mở cửa sổ OpenCV, chỉ dùng Web Dashboard)
python3 main_parking_system.py --headless --https
```

**Các tham số dòng lệnh hỗ trợ:**
- `--cam-tracking <index>`: Chỉ số camera toàn cảnh (tracking & bản đồ 12 ô).
- `--cam-gate <index>`: Chỉ số camera cổng (biển số & khuôn mặt).
- `--https`: Bật HTTPS với Local Root CA (`certs/local_ca.pem` & `certs/cert.pem`).
- `--headless`: Tắt cửa sổ GUI OpenCV khi chạy qua SSH.
- `--web-port <port>`: Đổi cổng Web Server (mặc định `5000`).
- `--no-web`: Tắt Web Dashboard.

**Bảng phím tắt trên cửa sổ OpenCV:**
| Phím | Chức năng |
| :---: | :--- |
| `I` hoặc `R` | **Check-in (Xe Vào)** — Quét mặt + bỏ phiếu đa khung hình đọc biển số, lưu DB & mở cổng vào |
| `O` hoặc `X` | **Check-out (Xe Ra)** — Xác thực kép đúng biển số + đúng khuôn mặt, đóng phiên & mở cổng ra |
| `F` hoặc `S` | **Tìm Xe (Camera Cổng)** — Quét mặt tại camera cổng để tìm ô đỗ hiện tại |
| `W` | **Đổi 2 Camera** — Hoán đổi trực tiếp Camera Tracking ↔ Camera Cổng |
| `1` / `E` | Mở thủ công Barrier Vào |
| `2` | Mở thủ công Barrier Ra |
| `C` | Đóng cả 2 Barrier |
| `Q` hoặc `ESC` | Thoát chương trình an toàn |

### 2. Tự Khởi Động & Chạy Nền Khi Bật Nguồn Pi 5 (`systemd` Service)
Để hệ thống tự động chạy ở chế độ `--headless --https` ngay khi cấp nguồn cho Raspberry Pi 5 và tự phục hồi nếu gặp sự cố:

```bash
chmod +x deploy/install_service.sh

# Cài đặt và khởi chạy service ngay (có thể chỉnh --cam-tracking, --cam-gate, --port, --http)
./deploy/install_service.sh --cam-tracking 2 --cam-gate 0 --port 5000

# Xem log hoạt động theo thời gian thực
journalctl -u smart-parking -f

# Quản lý service
sudo systemctl status smart-parking
sudo systemctl restart smart-parking
sudo systemctl stop smart-parking

# Gỡ cài đặt service
./deploy/install_service.sh --uninstall
```

### 3. Công Cụ Test Phần Cứng & Benchmark
```bash
# Kiểm tra & căn chỉnh Servo SG90 + Nút nhấn GPIO
python3 test_barrier_hardware.py

# Chạy bộ kiểm thử Benchmark (Database, Web, ALPR, Face, Tracking, Barrier...)
python3 benchmark_tools/run_all.py
```

---

## 🛠️ Các Tham Số Chính Trong `config.py`

- **Camera & Auto-Reconnect**: `TRACKING_CAMERA_SOURCE`, `GATE_CAMERA_SOURCE`, `USE_PICAMERA2`, `CAMERA_RECONNECT_INTERVAL = 2.0`, `CAMERA_MAX_FAILURES_BEFORE_RECONNECT = 15`.
- **ALPR & Multi-frame Voting**: `GATE_OCR_VOTE_FRAMES = 5`, `GATE_OCR_VOTE_INTERVAL = 0.04`, `PLATE_MIN_LENGTH = 4`, `PLATE_FAST_OCR_MIN_CONF = 0.35`.
- **Face Recognition**: `FACE_MODEL_NAME = "buffalo_sc"`, `FACE_MATCH_THRESHOLD = 0.45`, `ONNX_NUM_THREADS = 4`.
- **Web, Auth, mDNS & HTTPS**: `WEB_PORT = 5000`, `WEB_ADMIN_USERNAME = "admin"`, `WEB_ADMIN_PASSWORD = "1"`, `WEB_ENABLE_HTTPS`, `WEB_ENABLE_MDNS = True`, `WEB_LOCAL_DOMAIN = "smartparking.local"`, `ENABLE_WEBRTC = True`.
- **GPIO Barrier**: `SERVO_ENTRY_PIN = 5`, `SERVO_EXIT_PIN = 6`, `BUTTON_ENTRY_PIN = 23`, `BUTTON_EXIT_PIN = 24`, `BARRIER_AUTO_CLOSE_DELAY = 5.0`.

---

## 📁 Cấu Trúc Thư Mục Dự Án

```text
Pi5-Smart-Parking/
├── README.md                      # Tài liệu hướng dẫn chi tiết
├── requirements.txt               # Danh sách thư viện Python đầy đủ cho Pi 5
├── setup_rpi5.sh                  # Script cài đặt tự động 1-click trên Raspberry Pi 5
├── setup_mdns_https.sh            # Script cấu hình mDNS (smartparking.local) & Local Root CA HTTPS
├── config.py                      # Cấu hình trung tâm (Camera, AI, GPIO, Web, Auth, mDNS)
├── database.py                    # SQLite Manager (sessions, multi-face search, stats, search/filter)
├── main_parking_system.py         # Ứng dụng chính: Dual-Camera AI + Barrier + Web Server
├── test_barrier_hardware.py       # Công cụ kiểm tra & căn chỉnh Servo / Nút nhấn GPIO
│
├── core/                          # Các engine AI, Camera & Phần cứng cốt lõi
│   ├── camera_stream.py           # Camera đa luồng có tự động kết nối lại (Auto-Reconnect)
│   ├── face_engine.py             # InsightFace buffalo_sc (ONNX Runtime CPU)
│   ├── plate_engine.py            # ALPR (YOLOv5 Nano + fast-plate-ocr + Multi-frame Voting)
│   ├── vehicle_tracker.py         # YOLOv8 Nano + Centroid/Velocity Tracker + 12-Slot ROI
│   ├── barrier_controller.py      # Điều khiển 2x Servo SG90 + 2x Nút nhấn vật lý (gpiozero)
│   ├── mdns_service.py            # Phát tên miền nội bộ .local qua zeroconf / Avahi
│   └── utils_rotate.py            # Deskew xoay phẳng ảnh biển số
│
├── web/                           # Web Dashboard phân quyền (Flask + WebRTC + MJPEG)
│   ├── app.py                     # Routes, Auth/RBAC, Local CA HTTPS, Search & Export APIs
│   ├── webrtc.py                  # WebRTC UDP video streaming (aiortc)
│   ├── export_utils.py            # Xuất báo cáo CSV (UTF-8 BOM) & Excel (.xlsx OOXML)
│   ├── templates/
│   │   ├── _sidebar.html          # Sidebar ẩn/hiện chuyển trang Khách / Admin / Báo cáo
│   │   ├── guest.html             # Trang Khách Hàng (Quét mặt tìm 1 hoặc nhiều xe)
│   │   ├── admin.html             # Trang Quản Trị (Live Cam, Barrier, Đổi Cam, Xóa xe)
│   │   ├── reports.html           # Trang Thống kê, Biểu đồ, Tìm kiếm & Xuất CSV/Excel
│   │   └── login.html             # Trang Đăng nhập Quản trị
│   └── static/
│       ├── css/dashboard.css      # Dark Glassmorphism CSS + Sidebar + Biểu đồ
│       └── js/dashboard.js        # Client WebRTC/MJPEG, Web Camera Scan, Reports & Actions
│
├── deploy/                        # Cấu hình tự chạy nền trên Raspberry Pi 5
│   ├── smart-parking.service      # File mẫu systemd unit (Headless + HTTPS + Auto-Restart)
│   └── install_service.sh         # Script cài đặt / gỡ cài đặt systemd service tự động
├── models/                        # Trọng số AI (YOLO & download script cho InsightFace)
├── benchmark_tools/               # Bộ công cụ kiểm thử & đo hiệu năng từng phân hệ
├── yolov5/                        # Mã nguồn YOLOv5 cục bộ
└── demo_*.py                      # Các script chạy thử độc lập từng phân hệ
```

---

## ❓ Xử Lý Sự Cố Thường Gặp

1. **Trình duyệt không mở được camera trên điện thoại / PC qua LAN**:
   - Đảm bảo chạy với cờ `--https` (`python3 main_parking_system.py --https`) và truy cập bằng `https://...`, hoặc dùng nút **`🤳 Chụp Camera ĐT`** / **`🖼️ Chọn / Kéo Thả / Dán Ảnh`** (chạy được cả trên HTTP thường).
2. **Hai camera bị đảo ngược sau khi khởi động lại Pi 5**:
   - Bấm nút **`🔄 Đổi 2 Camera [W]`** trên trang `/admin` hoặc nhấn phím `W` để hoán đổi ngay lập tức.
3. **Không mở được camera `/dev/video0`**:
   - Kiểm tra bằng `v4l2-ctl --list-devices` và cấp quyền: `sudo usermod -a -G video $USER`.
4. **Lỗi `externally-managed-environment` khi chạy `pip`**:
   - Kích hoạt môi trường ảo trước: `source .venv/bin/activate`.

---

## 🙏 Tri Ân Mã Nguồn Mở

- **[fast-plate-ocr](https://github.com/pysolotravel/fast-plate-ocr)** — OCR biển số tốc độ cao trên ONNX Runtime.
- **[InsightFace](https://github.com/deepinsight/insightface)** — Nhận diện khuôn mặt `buffalo_sc`.
- **[Ultralytics YOLOv5 / YOLOv8](https://github.com/ultralytics/ultralytics)** — Phát hiện phương tiện & biển số.
- **[aiortc](https://github.com/aiortc/aiortc)** & **[ONNX Runtime](https://onnxruntime.ai/)** — WebRTC độ trễ thấp và tối ưu suy luận CPU ARM64.
