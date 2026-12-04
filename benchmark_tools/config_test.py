"""
Cấu hình trung tâm cho Bộ kiểm thử và Đánh giá hiệu năng (Benchmark & Test Suite).
Hệ thống Bãi đỗ xe thông minh trên Raspberry Pi 5.
"""

from pathlib import Path
import sys

# Thêm thư mục gốc của project vào sys.path nếu chưa có
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

# Import cấu hình sản xuất để tái sử dụng thông số, tuyệt đối không sửa đổi prod_config
try:
    import config as prod_config
except ImportError:
    prod_config = None

# Thư mục cơ sở của benchmark_tools
BENCHMARK_DIR = Path(__file__).resolve().parent
DATASETS_DIR = BENCHMARK_DIR / "datasets"
RESULTS_DIR = BENCHMARK_DIR / "results"

# =============================================================================
# 1. Đường dẫn Dataset & Ground Truth
# =============================================================================
# ALPR
ALPR_DIR = DATASETS_DIR / "alpr"
ALPR_IMAGES_DIR = ALPR_DIR / "images"
ALPR_GROUND_TRUTH_CSV = ALPR_DIR / "ground_truth.csv"

# Face Recognition
FACE_DIR = DATASETS_DIR / "face"
FACE_IMAGES_DIR = FACE_DIR / "images"
FACE_GROUND_TRUTH_CSV = FACE_DIR / "ground_truth.csv"

# Tracking
TRACKING_DIR = DATASETS_DIR / "tracking"
TRACKING_VIDEOS_DIR = TRACKING_DIR / "videos"
TRACKING_GROUND_TRUTH_DIR = TRACKING_DIR / "ground_truth"

# Parking Slots
PARKING_SLOTS_DIR = DATASETS_DIR / "parking_slots"
PARKING_SLOTS_GROUND_TRUTH_CSV = PARKING_SLOTS_DIR / "ground_truth.csv"

# =============================================================================
# 2. Đường dẫn Thư mục Kết quả (Results)
# =============================================================================
RESULTS_ALPR_DIR = RESULTS_DIR / "alpr"
RESULTS_FACE_DIR = RESULTS_DIR / "face"
RESULTS_TRACKING_DIR = RESULTS_DIR / "tracking"
RESULTS_SLOTS_DIR = RESULTS_DIR / "parking_slots"
RESULTS_BARRIER_DIR = RESULTS_DIR / "barrier"
RESULTS_DATABASE_DIR = RESULTS_DIR / "database"
RESULTS_WEB_DIR = RESULTS_DIR / "web"
RESULTS_SYSTEM_DIR = RESULTS_DIR / "system"

# Tự động tạo các thư mục kết quả nếu chưa có
for _dir in [
    RESULTS_ALPR_DIR,
    RESULTS_FACE_DIR,
    RESULTS_TRACKING_DIR,
    RESULTS_SLOTS_DIR,
    RESULTS_BARRIER_DIR,
    RESULTS_DATABASE_DIR,
    RESULTS_WEB_DIR,
    RESULTS_SYSTEM_DIR,
]:
    _dir.mkdir(parents=True, exist_ok=True)

# =============================================================================
# 3. Cấu hình kiểm thử Phần cứng (Hardware Safety)
# =============================================================================
# Mặc định TUYỆT ĐỐI KHÔNG kích hoạt GPIO thật để tránh xung đột và hỏng hóc
ENABLE_HARDWARE_TEST: bool = False

# Số chu kỳ đóng/mở tối thiểu khi kiểm thử phần cứng thật (>= 30 chu kỳ theo yêu cầu)
BARRIER_HW_TEST_CYCLES: int = 30

# Thời gian chờ servo quay xong trước khi đo (giây)
BARRIER_MOVE_TIME_SIM: float = 0.05   # Simulation chạy nhanh để benchmark
BARRIER_MOVE_TIME_HW: float = 0.8    # Hardware cần thời gian cơ học thực tế

# =============================================================================
# 4. Cấu hình kiểm thử Cơ sở dữ liệu (Database)
# =============================================================================
# Đường dẫn file SQLite tạm thời cho test (tuyệt đối KHÔNG dùng parking_system.db)
TEMP_DB_PATH = BENCHMARK_DIR / "test_parking_temporary.db"
DB_TEST_ITERATIONS: int = 100

# =============================================================================
# 5. Cấu hình kiểm thử Web Dashboard
# =============================================================================
WEB_SERVER_URL: str = "http://127.0.0.1:5000"
WEB_TEST_TIMEOUT: float = 5.0
WEB_TEST_ITERATIONS: int = 20

# =============================================================================
# 6. Cấu hình Giám sát Hệ thống (System Performance)
# =============================================================================
SYSTEM_MONITOR_INTERVAL: float = 1.0  # Khoảng thời gian lấy mẫu CPU/RAM/Nhiệt độ (giây)
DEFAULT_MONITOR_DURATION: int = 10   # Thời lượng giám sát mặc định (giây)

# =============================================================================
# 7. Ngưỡng và Tham số tái sử dụng từ Production (hoặc giá trị dự phòng an toàn)
# =============================================================================
FACE_MATCH_THRESHOLD: float = getattr(prod_config, "FACE_MATCH_THRESHOLD", 0.45)
FACE_DET_THRESHOLD: float = getattr(prod_config, "FACE_DET_THRESHOLD", 0.50)
PLATE_DET_CONF: float = getattr(prod_config, "PLATE_DET_CONF", 0.30)
PLATE_OCR_CONF: float = getattr(prod_config, "PLATE_OCR_CONF", 0.50)
CAR_CONF_THRESHOLD: float = getattr(prod_config, "CAR_CONF_THRESHOLD", 0.45)
CAR_IOU_THRESHOLD: float = getattr(prod_config, "CAR_IOU_THRESHOLD", 0.60)
TRACK_SCORE_THRESHOLD: float = getattr(prod_config, "TRACK_SCORE_THRESHOLD", 0.20)
TRACK_MAX_MISSED: int = getattr(prod_config, "TRACK_MAX_MISSED", 35)

PARKING_ZONES: dict = getattr(prod_config, "PARKING_ZONES", {})
