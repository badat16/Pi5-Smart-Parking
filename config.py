"""
Configuration file for Smart Parking System on Raspberry Pi 5.
Contains hardware settings, AI model paths, detection thresholds, and camera options.
"""

from pathlib import Path
import os

# Base paths
BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"
YOLOV5_DIR = BASE_DIR / "yolov5"
DB_PATH = BASE_DIR / "parking_system.db"
SNAPSHOTS_DIR = BASE_DIR / "snapshots"

# Snapshot Storage & Auto-Cleanup Settings (keeps Raspberry Pi storage bounded)
SNAPSHOT_JPEG_QUALITY = 75         # ~30-50 KB per 640x480 image
SNAPSHOT_MAX_STORAGE_MB = 500      # Auto-delete oldest snapshots if folder exceeds 500 MB
SNAPSHOT_RETENTION_DAYS = 30       # Auto-delete snapshots older than 30 days

# Model weights
PLATE_DETECTOR_MODEL = MODELS_DIR / "LP_detector_nano_61.onnx"
PLATE_OCR_MODEL = MODELS_DIR / "LP_ocr_nano_62.pt"
CAR_TRACKING_MODEL = MODELS_DIR / "best.pt"
FACE_MODEL_NAME = "buffalo_sc"

# =============================================================================
# Hardware Barrier & Push Button Settings (Raspberry Pi 5 GPIO)
# =============================================================================
ENABLE_HARDWARE_BARRIER = True

# GPIO Pin Configuration (Raspberry Pi 5 Pinout)
SERVO_ENTRY_PIN = 5      # Physical Pin 29 (GPIO05) - Servo Vào (SG90 9G 180°)
SERVO_EXIT_PIN = 6       # Physical Pin 31 (GPIO06) - Servo Ra (SG90 9G 180°)
BUTTON_ENTRY_PIN = 23    # Physical Pin 16 (GPIO23) - Nút Nhấn Vào (NO -> Pin 16, COM -> Pin 14 GND)
BUTTON_EXIT_PIN = 24     # Physical Pin 18 (GPIO24) - Nút Nhấn Ra (NO -> Pin 18, COM -> Pin 20 GND)

# SG90 180° Servo Angles (0° - 180°)
# 0°: Thanh barrier hạ ngang (Đóng cổng)
# 90°: Thanh barrier nâng đứng (Mở cổng)
BARRIER_ENTRY_CLOSED_ANGLE = 0
BARRIER_ENTRY_OPEN_ANGLE = 90
BARRIER_EXIT_CLOSED_ANGLE = 0
BARRIER_EXIT_OPEN_ANGLE = 90

# SG90 Pulse Widths (seconds)
SERVO_MIN_PULSE_WIDTH = 0.0005   # 0.5ms (0°)
SERVO_MAX_PULSE_WIDTH = 0.0024   # 2.4ms (180°)

# Timing & Behavior (seconds)
BARRIER_AUTO_CLOSE_DELAY = 5.0   # Tự động đóng barrier sau 5 giây khi vào/ra thành công
BARRIER_MOVE_TIME = 0.40         # Thời gian cấp xung vừa đủ SG90 xoay 90° (~0.25s) rồi ngắt ngay (giảm tối đa rung jitter)
BUTTON_DEBOUNCE_TIME = 0.20      # Thời gian chống dội tiếp điểm nút nhấn (hardware debounce)
BUTTON_COOLDOWN_TIME = 2.0       # Thời gian chờ tối thiểu giữa 2 lần nhấn nút (chống lặp lệnh)

# Camera Settings
# Pinned Linux V4L2 by-id symlinks prevent /dev/video0 <-> /dev/video2 swaps across reboots/USB replugs.
# You can also override with an integer index (0, 2), a /dev/videoN path, or an RTSP/video URL.
TRACKING_CAMERA_SOURCE = "/dev/v4l/by-id/usb-Jieli_Technology_USB_Composite_Device-video-index0"  # Overhead Logitech UVC (046d:081b)
GATE_CAMERA_SOURCE = "/dev/v4l/by-id/usb-046d_081b_A61D0560-video-index0"  # Entry/Exit Gate USB Cam
CAMERA_SOURCE = TRACKING_CAMERA_SOURCE
CAMERA_WIDTH = 640
CAMERA_HEIGHT = 480
TRACKING_CAMERA_FPS = 30
GATE_CAMERA_FPS = 15        # Balanced 15 FPS at hardware level to save CPU/USB bandwidth for tracking
CAMERA_FPS = 30
# Set to True if using the official Raspberry Pi Camera Module (v2, v3, HQ) with libcamera/Picamera2
USE_PICAMERA2 = False
CAMERA_RECONNECT_INTERVAL = 2.0            # Seconds between auto-reconnect attempts
CAMERA_MAX_FAILURES_BEFORE_RECONNECT = 15  # Consecutive read failures before re-opening device

# Face Recognition Settings (InsightFace buffalo_sc)
FACE_DET_THRESHOLD = 0.50
FACE_MATCH_THRESHOLD = 0.45  # Cosine similarity threshold for driver verification
FACE_DET_SIZE = (320, 320)   # Optimal detection resolution for Cortex-A76 CPU
FACE_MIN_SIZE = 45           # Minimum width/height in pixels to reject blurry distant faces

# License Plate Recognition Settings (ALPR)
PLATE_DET_CONF = 0.3  # Lowered threshold to detect plates reliably on webcams/Pi
PLATE_OCR_CONF = 0.5  # Lowered OCR threshold to read all plate characters
PLATE_IMG_SIZE = 640  # Matches 640x480 camera frame natively (~4x faster on Pi 5 CPU than 1280)
ALPR_CAPTURE_WIDTH = 1280
ALPR_CAPTURE_HEIGHT = 720

# Multi-frame OCR Voting & Quality Checks (Format-agnostic, supports random plates)
GATE_OCR_VOTE_FRAMES = 5        # Number of frames sampled for OCR voting at Check-in / Check-out
GATE_OCR_VOTE_INTERVAL = 0.04   # Delay (seconds) between sampled frames
PLATE_MIN_LENGTH = 4            # Minimum characters to accept an OCR reading
PLATE_FAST_OCR_MIN_CONF = 0.35  # Minimum average character confidence for fast-plate-ocr

# Entry & Exit Gate Boxes (2 ô ra vào ở phía trên giữa 2 ô màu xanh): [x1, y1, x2, y2] relative to 640x480
ENTRY_LANE_BOX = [241, 42, 322, 117]   # Ô Vào (↓ - Phía trái): Lật 180° khi chụp ALPR
EXIT_LANE_BOX = [329, 42, 411, 117]    # Ô Ra (↑ - Phía phải): Giữ nguyên (không lật) khi chụp ALPR

# Legacy compatibility
GATE_LANE_ROI_BOX = [235, 10, 400, 110]

# Car Tracking Settings
CAR_CONF_THRESHOLD = 0.45
CAR_IOU_THRESHOLD = 0.60
CAR_TRACKING_IMGSIZE = 320   # 320x320 optimal for Raspberry Pi 5 CPU (10-25 FPS)
TRACK_SCORE_THRESHOLD = 0.20
TRACK_MAX_MISSED = 35

# ROI & Crossing Line Parking Settings
# 1. Crossing Line (Vạch cắt ngang nằm ngay dưới ô màu xanh tại Y = 110)
ENABLE_CROSSING_LINE_FILTER = True
CROSSING_LINE_Y = 141  # Horizontal crossing line right below the top green patches
CROSSING_LINE_COLOR = (0, 255, 255)  # Cyan line

# 2. 4 Parking Zones (Khu A, B, C, D) with 3 slots each
# Zone A: Top-Left (Dưới ô xanh bên trái)
# Zone B: Top-Right (Dưới ô xanh bên phải)
# Zone C: Bottom-Left (Khu C dưới cùng bên trái)
# Zone D: Bottom-Right (Khu D dưới cùng bên phải)
PARKING_ZONES = {
    "A": {
        "name": "Khu A (Trái Trên)",
        "slots": {
            "A1": [[89, 150], [145, 151], [142, 237], [85, 236]],
            "A2": [[145, 151], [201, 151], [198, 237], [142, 237]],
            "A3": [[201, 151], [257, 152], [255, 238], [198, 237]],
        },
    },
    "B": {
        "name": "Khu B (Phải Trên)",
        "slots": {
            "B1": [[387, 152], [444, 153], [445, 238], [387, 239]],
            "B2": [[444, 153], [499, 153], [501, 238], [445, 238]],
            "B3": [[499, 153], [552, 154], [556, 237], [501, 238]],
        },
    },
    "C": {
        "name": "Khu C (Trái Dưới)",
        "slots": {
            "C1": [[76, 341], [136, 342], [136, 439], [77, 438]],
            "C2": [[136, 342], [196, 344], [194, 439], [136, 439]],
            "C3": [[196, 344], [255, 345], [252, 440], [194, 439]],
        },
    },
    "D": {
        "name": "Khu D (Phải Dưới)",
        "slots": {
            "D1": [[386, 344], [445, 344], [445, 438], [387, 438]],
            "D2": [[445, 344], [505, 343], [503, 438], [445, 438]],
            "D3": [[505, 343], [565, 343], [562, 438], [503, 438]],
        },
    },
}

# Parking Lot Capacity & Automatic Service Fee Tariff (VNĐ)
PARKING_MAX_CAPACITY = sum(len(z.get("slots", {})) for z in PARKING_ZONES.values())  # 12 slots total
PARKING_FEE_FREE_MINUTES = 0       # Set > 0 (e.g. 15) to waive fee for brief stays
PARKING_FEE_FIRST_HOUR_VND = 4000  # Phí giờ đầu tiên / lượt vào (VNĐ)
PARKING_FEE_EXTRA_HOUR_VND = 4000  # Phí mỗi giờ tiếp theo (làm tròn lên theo giờ)

# Legacy ROI Filter compatibility (combined area of all parking spaces)
ENABLE_ROI_FILTER = True
ROI_FILTER_TYPE = "centroid"
ROI_DETECT_EXPAND_RATIO = 0.01  # Expand vehicle detection zone outward by 1% beyond drawn edges (slots unchanged)
PARKING_ROI_POLYGONS = [
    [[85, 15], [570, 15], [570, 290], [85, 290]],
]

# Visualization styles
SHOW_ROI_BOUNDARY = True
SHOW_SLOT_LABELS = True
SLOT_VACANT_COLOR = (0, 255, 0)     # Green for empty spot
SLOT_OCCUPIED_COLOR = (0, 0, 255)   # Red for occupied spot
ROI_FILL_ALPHA = 0.00   # 100% transparent interior (bên trong trong suốt, chỉ vẽ viền)

# Performance & Multiprocessing (Raspberry Pi 5 has 4 Cortex-A76 cores)
ONNX_NUM_THREADS = 4
SKIP_FRAMES = 1  # Process every frame (0), or skip frames (1, 2) to reduce CPU load

# GUI / Display
ENABLE_GUI = True  # Set to False when running headless over SSH without X11
ENABLE_FULLSCREEN = True  # Launch unified GUI window in fullscreen mode (press [T] to toggle)

# Web Server Settings (Flask Dashboard for Raspberry Pi 5)
ENABLE_WEB_SERVER = True
WEB_HOST = "0.0.0.0"
WEB_PORT = 5000
WEB_ENABLE_HTTPS = False
WEB_ENABLE_MDNS = True
WEB_LOCAL_DOMAIN = "smartparking.local"
WEB_SSL_CA_CERT = BASE_DIR / "certs" / "local_ca.pem"
WEB_SSL_CA_KEY = BASE_DIR / "certs" / "local_ca_key.pem"
WEB_SSL_CERT = BASE_DIR / "certs" / "cert.pem"
WEB_SSL_KEY = BASE_DIR / "certs" / "key.pem"
WEB_ADMIN_USERNAME = "admin"
WEB_ADMIN_PASSWORD = "1"
WEB_SECRET_KEY = os.environ.get("SMART_PARKING_SECRET_KEY", "pi5-smart-parking-secret-key-2026")
WEB_STREAM_QUALITY = 70  # JPEG Compression Quality (1-100) for MJPEG stream
WEB_STREAM_FPS = 15      # Stream frame rate throttle to minimize CPU / Network load

# WebRTC Stream Settings (Ultra-low latency UDP streaming)
ENABLE_WEBRTC = True
WEBRTC_FPS = 15          # Optimal 15 FPS for minimal CPU load on Pi 5 (3-5% CPU)



