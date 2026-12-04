"""
Bộ điều phối và Chạy kiểm thử Tổng hợp (Combined Benchmark Runner).
File: benchmark_tools/run_all.py

Hỗ trợ các lệnh:
  python -m benchmark_tools.run_all --list
  python -m benchmark_tools.run_all --test alpr
  python -m benchmark_tools.run_all --test face
  python -m benchmark_tools.run_all --test tracking
  python -m benchmark_tools.run_all --test parking_slots
  python -m benchmark_tools.run_all --test barrier
  python -m benchmark_tools.run_all --test barrier --hardware
  python -m benchmark_tools.run_all --test database
  python -m benchmark_tools.run_all --test web
  python -m benchmark_tools.run_all --test system
  python -m benchmark_tools.run_all --all
"""

import argparse
import os
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, Any, List, Optional

# Thêm thư mục gốc vào sys.path
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from benchmark_tools import config_test
from benchmark_tools.tests.test_alpr import run_alpr_benchmark
from benchmark_tools.tests.test_face import run_face_benchmark
from benchmark_tools.tests.test_tracking import run_tracking_benchmark
from benchmark_tools.tests.test_parking_slots import run_parking_slots_benchmark
from benchmark_tools.tests.test_barrier import run_barrier_benchmark
from benchmark_tools.tests.test_database import run_database_benchmark
from benchmark_tools.tests.test_web_dashboard import run_web_dashboard_benchmark
from benchmark_tools.tests.test_system_performance import run_system_performance_benchmark

# Danh mục các bài kiểm thử có sẵn
TEST_REGISTRY = {
    "alpr": {
        "title": "Nhận diện Biển số xe (ALPR)",
        "module": "tests.test_alpr",
        "requires_dataset": True,
        "requires_hardware": False,
        "runner": run_alpr_benchmark,
        "description": "Đo độ chính xác phát hiện, nhận diện ký tự, thời gian xử lý ALPR (ms, P95).",
    },
    "face": {
        "title": "Nhận diện Khuôn mặt (Driver Face)",
        "module": "tests.test_face",
        "requires_dataset": True,
        "requires_hardware": False,
        "runner": run_face_benchmark,
        "description": "Đo tỷ lệ phát hiện mặt, độ chính xác định danh Rank-1, FAR, FRR, độ trễ.",
    },
    "tracking": {
        "title": "Theo dõi Xe (Vehicle Tracking)",
        "module": "tests.test_tracking",
        "requires_dataset": True,
        "requires_hardware": False,
        "runner": run_tracking_benchmark,
        "description": "Đo FPS, độ trễ frame, số lượng Track ID, ID Switch và phân mảnh bám vết.",
    },
    "parking_slots": {
        "title": "Nhận diện Ô đỗ xe (Parking Slots)",
        "module": "tests.test_parking_slots",
        "requires_dataset": False,
        "requires_hardware": False,
        "runner": run_parking_slots_benchmark,
        "description": "Đo độ chính xác gán ô (12 ô A1..D3), tỷ lệ nhận diện ô trống/có xe, độ trễ.",
    },
    "barrier": {
        "title": "Điều khiển Barrier (Barrier Controller)",
        "module": "tests.test_barrier",
        "requires_dataset": False,
        "requires_hardware": "Optional (--hardware)",
        "runner": run_barrier_benchmark,
        "description": "Đo tỷ lệ mở/đóng thành công, thời gian lệnh, phản hồi nút nhấn (Mô phỏng hoặc Mạch thật).",
    },
    "database": {
        "title": "Cơ sở dữ liệu (SQLite Benchmark)",
        "module": "tests.test_database",
        "requires_dataset": False,
        "requires_hardware": False,
        "runner": run_database_benchmark,
        "description": "Đo thời gian INSERT, QUERY biển số, QUERY khuôn mặt, UPDATE, CLOSE trên DB cô lập.",
    },
    "web": {
        "title": "Web Dashboard & REST APIs (Flask)",
        "module": "tests.test_web_dashboard",
        "requires_dataset": False,
        "requires_hardware": False,
        "runner": run_web_dashboard_benchmark,
        "description": "Đo tính khả dụng API, thời gian phản hồi HTTP (mean, P95), luồng MJPEG, WebRTC.",
    },
    "system": {
        "title": "Tài nguyên Hệ thống (RPi 5 Hardware)",
        "module": "tests.test_system_performance",
        "requires_dataset": False,
        "requires_hardware": False,
        "runner": run_system_performance_benchmark,
        "description": "Đo mức tiêu thụ CPU tổng, CPU từng core, RAM, Nhiệt độ CPU, Bộ nhớ tiến trình.",
    },
}


def print_available_tests():
    """Hiển thị danh sách các bài test có sẵn."""
    sep = "=" * 80
    print(f"\n{sep}")
    print("  DANH MỤC CÁC BÀI KIỂM THỬ BENCHMARK (SMART PARKING SYSTEM - RASPBERRY PI 5)")
    print(f"{sep}")
    print(f"  {'TÊN TEST':<15} | {'YÊU CẦU DATASET':<16} | {'PHẦN CỨNG THẬT':<16} | MÔ TẢ")
    print("-" * 80)
    for test_key, info in TEST_REGISTRY.items():
        ds_req = "Bắt buộc" if info["requires_dataset"] else "Không"
        hw_req = str(info["requires_hardware"])
        print(f"  {test_key:<15} | {ds_req:<16} | {hw_req:<16} | {info['title']}")
    print(f"{sep}\n")


def print_overall_summary(summary_records: List[Dict[str, Any]], total_elapsed: float):
    """In bảng tổng hợp kết quả của toàn bộ các bài test vừa chạy."""
    sep = "=" * 80
    print(f"\n{sep}")
    print(f"  BẢNG TỔNG HỢP KẾT QUẢ BENCHMARK SUITE - THỜI GIAN CHẠY: {total_elapsed:.1f}s")
    print(f"{sep}")
    print(f"  {'STT':<4} | {'BÀI KIỂM THỬ':<25} | {'TRẠNG THÁI':<15} | CHI TIẾT")
    print("-" * 80)

    passed_count = 0
    failed_count = 0
    skipped_count = 0

    for idx, rec in enumerate(summary_records, start=1):
        status = rec["status"]
        if status == "COMPLETED" or status == "PASSED":
            status_str = "\033[92mPASSED\033[0m"
            passed_count += 1
        elif status == "SKIPPED":
            status_str = "\033[93mSKIPPED\033[0m"
            skipped_count += 1
        else:
            status_str = "\033[91mFAILED\033[0m"
            failed_count += 1

        details = rec.get("message", "")
        if not details and "metrics" in rec:
            m = rec["metrics"]
            if "processing_fps" in m:
                details = f"FPS: {m['processing_fps']}"
            elif "exact_recognition_accuracy_pct" in m:
                details = f"Acc: {m['exact_recognition_accuracy_pct']}%"
            elif "overall_accuracy_pct" in m:
                details = f"Acc: {m['overall_accuracy_pct']}%"
            elif "transaction_success_rate_pct" in m:
                details = f"Tx Success: {m['transaction_success_rate_pct']}%"
            elif "api_availability_pct" in m:
                details = f"Availability: {m['api_availability_pct']}%"
            elif "cpu_overall_mean_pct" in m:
                details = f"CPU: {m['cpu_overall_mean_pct']}%"
            elif "open_success_rate_pct" in m:
                details = f"Open: {m['open_success_rate_pct']}%"

        print(f"  {idx:<4} | {rec['name']:<25} | {status_str:<24} | {details}")

    print("-" * 80)
    print(f"  KẾT LUẬN: \033[92m{passed_count} PASSED\033[0m | \033[93m{skipped_count} SKIPPED\033[0m | \033[91m{failed_count} FAILED\033[0m")
    print(f"  (Lưu ý: Các bài SKIPPED tuyệt đối không được tính là PASSED).")
    print(f"{sep}\n")


def save_master_summary_report(summary_records: List[Dict[str, Any]], output_path: Path):
    """Xuất file báo cáo Markdown tổng hợp tất cả bài kiểm thử."""
    now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    lines = [
        "# BÁO CÁO TỔNG HỢP KẾT QUẢ BENCHMARK HỆ THỐNG SMART PARKING (RASPBERRY PI 5)",
        "",
        f"- **Thời gian chạy**: {now_str}",
        f"- **Số lượng bài kiểm thử**: {len(summary_records)}",
        "",
        "## 1. Bảng Trạng Thái Thực Thi",
        "",
        "| STT | Bài Kiểm Thử | Trạng Thái | Chi Tiết / Chỉ Số Chính |",
        "|---|---|---|---|",
    ]

    for idx, rec in enumerate(summary_records, start=1):
        lines.append(f"| {idx} | {rec['name']} | **{rec['status']}** | {rec.get('message', 'Hoàn tất đo lường')} |")

    lines.extend([
        "",
        "## 2. Ghi Chú Phương Pháp Luận",
        "",
        "- Các bài kiểm thử thiếu tập dữ liệu thực nghiệm được đánh dấu minh bạch là **SKIPPED**.",
        "- Không bịa đặt kết quả đo kiểm hoặc giả mạo số liệu.",
        "- Kiểm thử phần cứng mặc định chạy trong chế độ mô phỏng an toàn (Simulation Mode) để bảo vệ GPIO.",
        "",
    ])

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"[Master Report] Đã lưu báo cáo tổng hợp Markdown tại: {output_path}")


def main():
    parser = argparse.ArgumentParser(
        description="Smart Parking System Benchmark & Test Suite Runner (Raspberry Pi 5)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--list", action="store_true", help="Hiển thị danh sách tất cả các bài kiểm thử có sẵn")
    parser.add_argument("--test", type=str, choices=list(TEST_REGISTRY.keys()), help="Tên bài test cụ thể cần chạy")
    parser.add_argument("--all", action="store_true", help="Chạy toàn bộ các bài kiểm thử có sẵn")

    # Tùy chọn chung
    parser.add_argument("--dataset", type=str, default=None, help="Đường dẫn thư mục dataset tùy chỉnh")
    parser.add_argument("--video", type=str, default=None, help="Đường dẫn file video tùy chỉnh cho tracking")
    parser.add_argument("--output", type=str, default=None, help="Đường dẫn thư mục lưu kết quả tùy chỉnh")
    parser.add_argument("--duration", type=int, default=None, help="Thời gian theo dõi (giây) cho system monitor")
    parser.add_argument("--iterations", type=int, default=None, help="Số chu kỳ lặp lại cho database/barrier/web")
    parser.add_argument("--hardware", action="store_true", help="Cho phép kích hoạt phần cứng GPIO thật (Cần cấp quyền)")
    parser.add_argument("--verbose", action="store_true", help="In chi tiết quá trình chạy từng mẫu thử")

    args = parser.parse_args()

    if args.list:
        print_available_tests()
        return

    if not args.test and not args.all:
        parser.print_help()
        print("\n[GỢI Ý] Sử dụng '--list' để xem danh sách hoặc '--test <name>' / '--all' để chạy.")
        return

    tests_to_run: List[str] = []
    if args.all:
        # Nếu chạy all, mặc định không chạy phần cứng thật trừ khi có cờ --hardware
        tests_to_run = list(TEST_REGISTRY.keys())
    elif args.test:
        tests_to_run = [args.test]

    print("\n=======================================================================")
    print("  KHỞI ĐỘNG BỘ ĐO LƯỜNG & BENCHMARK THỰC NGHIỆM (SMART PARKING SYSTEM) ")
    print("=======================================================================")

    summary_records: List[Dict[str, Any]] = []
    t_suite_start = time.perf_counter()

    for test_key in tests_to_run:
        test_info = TEST_REGISTRY[test_key]
        print(f"\n>>> ĐANG CHẠY BÀI TEST: {test_info['title'].upper()} ({test_key}) <<<")

        try:
            if test_key == "alpr":
                res = run_alpr_benchmark(
                    images_dir=Path(args.dataset) if args.dataset else None,
                    output_dir=Path(args.output) if args.output else None,
                    verbose=args.verbose,
                )
            elif test_key == "face":
                res = run_face_benchmark(
                    images_dir=Path(args.dataset) if args.dataset else None,
                    output_dir=Path(args.output) if args.output else None,
                    verbose=args.verbose,
                )
            elif test_key == "tracking":
                res = run_tracking_benchmark(
                    video_path=Path(args.video) if args.video else None,
                    output_dir=Path(args.output) if args.output else None,
                    verbose=args.verbose,
                )
            elif test_key == "parking_slots":
                res = run_parking_slots_benchmark(
                    output_dir=Path(args.output) if args.output else None,
                    verbose=args.verbose,
                )
            elif test_key == "barrier":
                res = run_barrier_benchmark(
                    hardware_mode=args.hardware,
                    cycles=args.iterations,
                    output_dir=Path(args.output) if args.output else None,
                    verbose=args.verbose,
                )
            elif test_key == "database":
                res = run_database_benchmark(
                    iterations=args.iterations,
                    output_dir=Path(args.output) if args.output else None,
                    verbose=args.verbose,
                )
            elif test_key == "web":
                res = run_web_dashboard_benchmark(
                    iterations=args.iterations,
                    output_dir=Path(args.output) if args.output else None,
                    verbose=args.verbose,
                )
            elif test_key == "system":
                res = run_system_performance_benchmark(
                    duration_sec=args.duration,
                    output_dir=Path(args.output) if args.output else None,
                    verbose=args.verbose,
                )
            else:
                res = {"status": "NOT AVAILABLE", "message": "Unknown test"}

            summary_records.append({
                "key": test_key,
                "name": test_info["title"],
                "status": res.get("status", "COMPLETED"),
                "metrics": res.get("metrics", {}),
                "message": res.get("message", ""),
            })

        except Exception as e:
            print(f"[LỖI THỰC THI BÀI TEST {test_key}] {e}")
            summary_records.append({
                "key": test_key,
                "name": test_info["title"],
                "status": "FAILED",
                "message": str(e),
            })

    total_suite_elapsed = time.perf_counter() - t_suite_start
    print_overall_summary(summary_records, total_suite_elapsed)

    # Xuất file báo cáo Markdown tổng
    report_path = config_test.RESULTS_DIR / "benchmark_summary.md"
    save_master_summary_report(summary_records, report_path)


if __name__ == "__main__":
    main()
