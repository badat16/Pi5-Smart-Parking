# BỘ ĐO LƯỜNG VÀ ĐÁNH GIÁ HIỆU NĂNG HỆ THỐNG BÃI ĐỖ XE THÔNG MINH (BENCHMARK & TEST SUITE)

> **Mục đích**: Thu thập số liệu thực nghiệm định lượng, khách quan và khoa học phục vụ **Chương 4: Thực nghiệm và Đánh giá kết quả** của Luận văn Tốt nghiệp ngành Kỹ thuật / Công nghệ Thông tin.
> Hệ thống được thiết kế hoàn toàn độc lập với mã nguồn sản xuất, tuyệt đối không can thiệp hay sửa đổi cấu hình và mô hình AI của bãi đỗ xe.

---

## 1. Cấu Trúc Thư Mục

```text
benchmark_tools/
│
├── README.md                      # Hướng dẫn chi tiết toàn diện (Tiếng Việt)
├── requirements-test.txt          # Danh sách thư viện phục vụ kiểm thử
├── run_all.py                     # Trình điều phối chạy kiểm thử tổng hợp (CLI)
├── config_test.py                 # Cấu hình trung tâm cho bộ kiểm thử
│
├── tests/                         # Thư mục chứa 8 bài kiểm thử độc lập
│   ├── test_alpr.py               # Kiểm thử Nhận diện Biển số xe (ALPR)
│   ├── test_face.py               # Kiểm thử Nhận diện Khuôn mặt Tài xế (Face Recognition)
│   ├── test_tracking.py           # Kiểm thử Theo dõi Đa phương tiện (Vehicle Tracking)
│   ├── test_parking_slots.py      # Kiểm thử Nhận diện Ô đỗ xe (12 ô A1..D3)
│   ├── test_barrier.py            # Kiểm thử Đóng/Mở Barrier & Nút nhấn (Mô phỏng & Phần cứng)
│   ├── test_database.py           # Kiểm thử Hiệu năng Cơ sở dữ liệu SQLite (DB cô lập)
│   ├── test_web_dashboard.py      # Kiểm thử Web Dashboard, REST APIs, MJPEG & WebRTC
│   └── test_system_performance.py # Giám sát Tài nguyên Phần cứng Raspberry Pi 5 (CPU, RAM, Nhiệt độ)
│
├── utils/                         # Thư viện tiện ích và thuật toán tính toán
│   ├── metrics.py                 # Thuật toán tính chỉ số (P95, Levenshtein, IoU, FAR/FRR, Accuracy)
│   ├── system_monitor.py          # Thu thập tài nguyên CPU/RAM/Nhiệt độ qua psutil
│   ├── result_logger.py           # Ghi xuất kết quả tự động ra CSV, JSON và in console
│   └── test_helpers.py            # Context manager đo thời gian, Database tạm, Safe Mock
│
├── datasets/                      # Thư mục dữ liệu kiểm nghiệm thực tế (Ground Truth)
│   ├── alpr/
│   │   ├── images/                # Chứa ảnh chụp biển số xe
│   │   └── ground_truth.csv       # Nhãn biển số chuẩn (filename, plate)
│   │
│   ├── face/
│   │   ├── images/                # Chứa ảnh chụp khuôn mặt tài xế
│   │   └── ground_truth.csv       # Nhãn danh tính (filename, identity)
│   │
│   ├── tracking/
│   │   └── videos/                # Chứa video quay từ camera trên cao
│   │
│   └── parking_slots/
│       └── ground_truth.csv       # Nhãn ô đỗ mong đợi (filename, vehicle_id, expected_slot)
│
└── results/                       # Thư mục lưu kết quả tự động theo timestamp (YYYYMMDD_HHMMSS)
    ├── alpr/                      # Kết quả kiểm thử ALPR (.csv & .json)
    ├── face/                      # Kết quả kiểm thử Khuôn mặt (.csv & .json)
    ├── tracking/                  # Kết quả kiểm thử Tracking (.csv & .json)
    ├── parking_slots/             # Kết quả kiểm thử Ô đỗ (.csv & .json)
    ├── barrier/                   # Kết quả kiểm thử Barrier (.csv & .json)
    ├── database/                  # Kết quả kiểm thử Database (.csv & .json)
    ├── web/                       # Kết quả kiểm thử Web APIs (.csv & .json)
    ├── system/                    # Kết quả kiểm thử Tài nguyên (.csv & .json)
    └── benchmark_summary.md       # Báo cáo tổng hợp toàn bộ các bài test
```

---

## 2. Hướng Dẫn Cài Đặt Môi Trường

### Trên Raspberry Pi 5 (Raspberry Pi OS 64-bit / Linux)

Kích hoạt môi trường ảo Python đã có của dự án và cài đặt các phụ thuộc kiểm thử:

```bash
# Di chuyển vào thư mục gốc của dự án
cd "/home/badat/Desktop/Final year project/Pi5-Smart-Parking"

# Kích hoạt virtualenv
source .venv/bin/activate

# Cài đặt thư viện kiểm thử (nếu cần)
pip install -r benchmark_tools/requirements-test.txt
```

### Trên Máy Tính Windows (Phát triển / Phân tích dữ liệu)

```powershell
# Kích hoạt venv
.venv\Scripts\activate

# Cài đặt requirements
pip install -r benchmark_tools\requirements-test.txt
```

---

## 3. Hướng Dẫn Chuẩn Bị Dataset & Định Dạng Ground Truth CSV

Để đảm bảo tính khách quan và khoa học, hệ thống **không tự tạo số liệu giả mạo**. Nếu chưa có dataset, bài test sẽ báo trạng thái `SKIPPED`. Dưới đây là hướng dẫn chuẩn bị dữ liệu:

### 3.1. Dataset Biển Số Xe (ALPR)
- Đặt ảnh biển số vào: `benchmark_tools/datasets/alpr/images/`
- Điền nhãn thực tế vào file: `benchmark_tools/datasets/alpr/ground_truth.csv`
- Định dạng CSV:
  ```csv
  filename,plate
  car_01.jpg,29A12345
  car_02.png,30F88888
  bike_01.jpg,59X19999
  ```

### 3.2. Dataset Khuôn Mặt Tài Xế (Face Recognition)
- Đặt ảnh chân dung tài xế vào: `benchmark_tools/datasets/face/images/`
- Điền nhãn vào file: `benchmark_tools/datasets/face/ground_truth.csv`
- Để tính được độ chính xác định danh Rank-1, FAR (Chấp nhận nhầm) và FRR (Từ chối nhầm), mỗi người cần có ít nhất 2 ảnh khác nhau:
  ```csv
  filename,identity
  user1_photo1.jpg,NguyenVanA
  user1_photo2.jpg,NguyenVanA
  user2_photo1.jpg,TranThiB
  user2_photo2.jpg,TranThiB
  ```

### 3.3. Dataset Video Theo Dõi Xe (Vehicle Tracking)
- Đặt file video quay thực tế từ góc nhìn trên cao vào: `benchmark_tools/datasets/tracking/videos/`
- Hỗ trợ định dạng: `.mp4`, `.avi`.

### 3.4. Dataset Ô Đỗ Xe (Parking Slots)
- File ground truth: `benchmark_tools/datasets/parking_slots/ground_truth.csv`
- Định dạng:
  ```csv
  filename,vehicle_id,expected_slot
  frame_001.jpg,1,A1
  frame_001.jpg,2,B2
  frame_002.jpg,1,A1
  ```
- *Lưu ý*: Nếu file CSV rỗng, bài test sẽ tự động chạy bộ **Kiểm tra hình học và độ bền biên (Geometric & Boundary Robustness Verification)** trên toàn bộ 12 ô đỗ đã cấu hình để kiểm chứng tính đúng đắn toán học của thuật toán `pointPolygonTest`.

---

## 4. Hướng Dẫn Thực Thi Từng Bài Kiểm Thử

Bạn có thể chạy độc lập từng script hoặc thông qua trình điều phối `run_all.py`:

### 4.1. Xem danh sách các bài test có sẵn
```bash
python -m benchmark_tools.run_all --list
```

### 4.2. Chạy bài test Biển số xe (ALPR)
```bash
python -m benchmark_tools.run_all --test alpr
# Hoặc chạy trực tiếp module:
python benchmark_tools/tests/test_alpr.py --verbose
```

### 4.3. Chạy bài test Khuôn mặt tài xế (Face Recognition)
```bash
python -m benchmark_tools.run_all --test face
# Tuỳ chỉnh ngưỡng Cosine Similarity (mặc định 0.45):
python benchmark_tools/tests/test_face.py --threshold 0.45 --verbose
```

### 4.4. Chạy bài test Theo dõi xe (Vehicle Tracking)
```bash
# Chế độ đo FPS & ID Tracking trên video:
python -m benchmark_tools.run_all --test tracking
# Tuỳ chọn file video cụ thể và giới hạn số frame:
python benchmark_tools/tests/test_tracking.py --video path/to/demo.mp4 --max-frames 300
```

### 4.5. Chạy bài test Nhận diện ô đỗ xe (Parking Slots)
```bash
python -m benchmark_tools.run_all --test parking_slots
```

### 4.6. Chạy bài test Barrier & Nút nhấn
```bash
# 1. Chế độ Mô phỏng An toàn (Mặc định - Tuyệt đối không động vào GPIO):
python -m benchmark_tools.run_all --test barrier

# 2. Chế độ Phần cứng Thật (Yêu cầu cấp cờ --hardware, chạy trên Raspberry Pi 5):
python -m benchmark_tools.run_all --test barrier --hardware
# Tuỳ chọn số chu kỳ kiểm thử (ví dụ 30 chu kỳ):
python benchmark_tools/tests/test_barrier.py --hardware --cycles 30
```

### 4.7. Chạy bài test Cơ sở dữ liệu SQLite
```bash
python -m benchmark_tools.run_all --test database
# Tuỳ chọn số giao dịch (mặc định 100):
python benchmark_tools/tests/test_database.py --iterations 100
```

### 4.8. Chạy bài test Web Dashboard & REST APIs
```bash
python -m benchmark_tools.run_all --test web
```

### 4.9. Chạy bài test Giám sát Tài nguyên Raspberry Pi 5
```bash
# Chế độ Nghỉ (Idle Baseline Mode - đo 10 giây):
python -m benchmark_tools.run_all --test system --duration 10

# Chế độ Tải đầy đủ (khi main_parking_system.py đang chạy song song):
python benchmark_tools/tests/test_system_performance.py --workload --duration 30
```

### 4.10. Chạy toàn bộ các bài kiểm thử (Master Test Suite)
```bash
python -m benchmark_tools.run_all --all
```

---

## 5. Ý Nghĩa Của Từng Chỉ Số Đánh Giá (Metrics)

| Nhóm Kiểm Thử | Chỉ Số Đo Lường | Đơn Vị | Công Thức & Ý Nghĩa Khoa Học |
|---|---|---|---|
| **ALPR** | **Exact Plate Accuracy** | % | $Acc_{exact} = \frac{N_{dung}}{N_{tong}} \times 100\%$. Khớp chính xác 100% chuỗi ký tự chuẩn hóa. |
| **ALPR** | **Character Accuracy** | % | Dựa trên khoảng cách Levenshtein: $1 - \frac{Levenshtein(pred, gt)}{len(gt)}$. Đo tỷ lệ nhận diện đúng từng ký tự riêng biệt. |
| **ALPR** | **P95 Latency** | ms | 95th Percentile: 95% số ảnh được xử lý dưới thời gian này. Loại bỏ nhiễu đột biến thời gian (outliers). |
| **Face** | **Rank-1 Identity Accuracy** | % | Tỷ lệ ảnh Probe tìm thấy đúng định danh trong Gallery với độ tương đồng $Sim \ge 0.45$. |
| **Face** | **FAR (False Accept Rate)** | % | Tỷ lệ chấp nhận nhầm: Cặp khác người nhưng $CosineSim \ge 0.45$. |
| **Face** | **FRR (False Reject Rate)** | % | Tỷ lệ từ chối nhầm: Cặp cùng một người nhưng $CosineSim < 0.45$. |
| **Tracking**| **Processing FPS** | frame/s | Tốc độ xử lý khung hình liên tục trên Raspberry Pi 5. |
| **Tracking**| **ID Switch** | lần | Số lần Track ID bị thay đổi hoặc đổi chéo cho cùng một phương tiện đang di chuyển. |
| **Tracking**| **Continuity Rate** | % | Tỷ lệ bám vết liên tục không bị gián đoạn quỹ đạo phương tiện. |
| **Slots** | **Occupied Recall** | % | Tỷ lệ phát hiện đúng các ô đang thực sự có xe đỗ: $\frac{TP}{TP + FN}$. |
| **Slots** | **Empty Specificity** | % | Tỷ lệ nhận diện đúng các ô đang còn trống: $\frac{TN}{TN + FP}$. |
| **Slots** | **False Occupancy Rate** | % | Tỷ lệ báo nhầm ô trống thành có xe (Dương tính giả): $\frac{FP}{FP + TN}$. |
| **Barrier** | **Command Latency** | ms | Thời gian phần mềm phát tín hiệu PWM đến khi hàm hoàn tất (phân biệt với 0.8s thời gian servo quay cơ học). |
| **Database**| **Insert / Query Latency**| ms | Thời gian thực thi truy vấn SQLite với chỉ mục (Index) trên ổ thẻ nhớ / NVMe. |
| **Web** | **API Response Time** | ms | Thời gian đáp ứng của Flask server trên từng endpoint REST. |
| **System** | **CPU & Temperature** | % & °C | Tải CPU trung bình 4 nhân Cortex-A76 và nhiệt độ SoC thực tế. |

---

## 6. Định Dạng Kết Quả Xuất Ra (Results)

Mỗi lần chạy kiểm thử sẽ sinh ra cặp file với tên chứa timestamp chuẩn:

Ví dụ: `benchmark_tools/results/alpr/alpr_20261102_100000.json` và `.csv`

### Cấu trúc file JSON tổng hợp mẫu:
```json
{
    "test_name": "alpr",
    "timestamp": "2026-11-02T10:00:00.123456",
    "status": "COMPLETED",
    "total_samples": 100,
    "successful_samples": 98,
    "failed_samples": 2,
    "metrics": {
        "plate_detection_rate_pct": 100.0,
        "exact_recognition_accuracy_pct": 98.0,
        "average_character_accuracy_pct": 99.4,
        "timing": {
            "mean_ms": 112.5,
            "p95_ms": 145.0,
            "min_ms": 95.2,
            "max_ms": 160.8
        }
    },
    "environment": {
        "device": "Raspberry Pi 5 Model B Rev 1.0",
        "platform": "Linux-6.6.20+rpt-rpi-2712-aarch64",
        "python_version": "3.13.5",
        "processor": "aarch64"
    },
    "notes": [
        "Tổng số ảnh kiểm tra: 100",
        "Độ chính xác chuẩn xác yêu cầu khớp 100% chuỗi ký tự đã chuẩn hóa."
    ]
}
```

File CSV đi kèm ghi lại chi tiết từng ảnh hoặc từng chu kỳ, phục vụ vẽ biểu đồ hộp (Boxplot), đồ thị phân bố (Histogram) cho luận văn.

---

## 7. Phân Biệt Giữa Chế Độ Mô Phỏng Và Phần Cứng Thật

| Tiêu Chí | Chế Độ Mô Phỏng (Simulation - Mặc định) | Chế Độ Phần Cứng Thật (Real Hardware - `--hardware`) |
|---|---|---|
| **Mục đích** | Đánh giá thuật toán, logic điều khiển, độ trễ phần mềm. | Đánh giá độ bền cơ khí, chống dội nút nhấn, phản hồi xung PWM thực tế. |
| **Yêu cầu phần cứng**| Có thể chạy trên PC Windows, Mac, Linux hoặc Pi không gắn servo. | Bắt buộc chạy trên Raspberry Pi 5 có nối GPIO 5, 6, 23, 24. |
| **Tác động vật lý** | Hoàn toàn an toàn, không gửi tín hiệu PWM ra chân GPIO. | Servo SG90 quay 90 độ, cấp nguồn 5V, đọc tiếp điểm nút nhấn. |
| **Lệnh chạy** | `python -m benchmark_tools.run_all --test barrier` | `python -m benchmark_tools.run_all --test barrier --hardware` |
| **Cảnh báo** | Không | Hiển thị bảng cảnh báo an toàn màu đỏ trước khi chạy. |

---

## 8. Các Giới Hạn Kỹ Thuật Được Ghi Nhận (Known Limitations)

Trong quá trình xây dựng bộ công cụ kiểm thử độc lập, một số đặc tính kỹ thuật của hệ thống chính đã được làm rõ nhằm phục vụ việc đánh giá luận văn một cách khách quan:

1. **Cơ chế xác nhận đỗ xe (Parking Occupancy Confirmation)**:
   - Hệ thống hiện tại xác định ô đỗ bằng kiểm tra tức thời vị trí tâm xe (Centroid) nằm trong polygon (`cv2.pointPolygonTest`).
   - *Hạn chế*: Chưa có bộ lọc thời gian xác nhận xe dừng đỗ ổn định (temporal stable-parking filter). Nếu một xe di chuyển ngang qua ô đỗ trên đường đi, ô đỗ đó có thể bị báo chiếm dụng tạm thời trong vài frame.
2. **Ngưỡng nhận diện khuôn mặt (Face Recognition Threshold)**:
   - Ngưỡng so khớp Cosine Similarity mặc định là `0.45` (tương ứng khoảng cách góc trong không gian embedding 512 chiều). Giá trị này **không** đồng nghĩa với "45% độ chính xác".
3. **Phần cứng Servo SG90**:
   - Thời gian thực thi lệnh của CPU Linux gửi xung PWM chỉ mất khoảng `0.5 - 2 ms`. Tuy nhiên thời gian cơ học để cần gạt quay hết góc 90 độ mất khoảng `0.8 giây` (được bảo vệ bằng cấu hình `BARRIER_MOVE_TIME = 0.8s` để tránh rung rè servo).
4. **Tránh xung đột GPIO**:
   - Khi chạy kiểm thử phần cứng thật (`--hardware`), cần đảm bảo tiến trình `main_parking_system.py` đang dừng để tránh tình trạng 2 tiến trình cùng điều khiển chân GPIO 5/6/23/24 của Raspberry Pi.
