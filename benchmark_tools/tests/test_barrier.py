"""
Bài kiểm thử Benchmark: Bộ điều khiển Barrier & Nút nhấn (Barrier Controller Benchmark).
File: benchmark_tools/tests/test_barrier.py

Tái sử dụng: core/barrier_controller.py (BarrierController)
Chế độ hoạt động:
- Chế độ A: Mô phỏng An toàn (Simulation / Mock Mode - MẶC ĐỊNH)
  Kiểm tra logic đóng mở, lệnh lặp lại, lệnh bất thường, thời gian đáp ứng phần mềm.
- Chế độ B: Kiểm thử Phần cứng Thật (Real Hardware Test - CHỈ BẬT KHI CÓ --hardware)
  Kiểm tra 2 Servo SG90 và 2 Nút nhấn vật lý trên Raspberry Pi 5.
  Yêu cầu tối thiểu 30 chu kỳ đóng/mở theo chuẩn đánh giá.

Chỉ số đo lường:
1. Tỷ lệ mở thành công (Open Success Rate %)
2. Tỷ lệ đóng thành công (Close Success Rate %)
3. Thời gian thực thi lệnh mở trung bình (Average Opening Command Time ms)
4. Thời gian thực thi lệnh đóng trung bình (Average Closing Command Time ms)
5. Thời gian chuyển động cơ học ước tính (Physical Movement Time sec)
6. Tỷ lệ đọc trạng thái nút nhấn thành công (Button Detection Success Rate %)
7. Số lượng lệnh thất bại (Command Failures)
"""

import argparse
import os
import sys
import time
from pathlib import Path
from typing import Dict, Any, List, Optional

# Đảm bảo đường dẫn gốc được nhận diện
ROOT_DIR = Path(__file__).resolve().parent.parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from benchmark_tools import config_test
from benchmark_tools.utils.metrics import calculate_latency_stats
from benchmark_tools.utils.result_logger import ResultLogger
from benchmark_tools.utils.test_helpers import BenchmarkTimer, SafeBarrierMock


def print_hardware_warning():
    """Hiển thị cảnh báo an toàn phần cứng bắt buộc trước khi kích hoạt GPIO."""
    print("\n" + "!" * 70)
    print("  [CẢNH BÁO AN TOÀN QUAN TRỌNG - RASPBERRY PI 5 GPIO HARDWARE TEST]")
    print("!" * 70)
    print("  • Bạn đang kích hoạt chế độ ĐIỀU KHIỂN PHẦN CỨNG THẬT (--hardware).")
    print("  • Các chân GPIO 5, 6 (Servos) và 23, 24 (Buttons) sẽ được cấp xung PWM.")
    print("  • ĐẢM BẢO RẰNG: Hệ thống chính (main_parking_system.py) ĐANG KHÔNG CHẠY")
    print("    để tránh xung đột tài nguyên GPIO / PWM của kernel Linux.")
    print("  • Cần đảm bảo thanh chắn barrier có không gian quay tự do, không bị kẹt.")
    print("!" * 70 + "\n")


def run_barrier_benchmark(
    hardware_mode: bool = False,
    cycles: Optional[int] = None,
    output_dir: Optional[Path] = None,
    verbose: bool = False,
) -> Dict[str, Any]:
    """
    Thực thi bài kiểm thử BarrierController.
    """
    output_dir = Path(output_dir) if output_dir else config_test.RESULTS_BARRIER_DIR
    logger = ResultLogger(test_name="barrier", output_dir=output_dir)

    num_cycles = cycles if cycles is not None else (config_test.BARRIER_HW_TEST_CYCLES if hardware_mode else 30)

    # 1. Khởi tạo Controller hoặc Mock
    controller = None
    is_real_hardware = False

    if hardware_mode:
        print_hardware_warning()
        try:
            from core.barrier_controller import BarrierController
            print("[Barrier Benchmark] Đang khởi tạo BarrierController trên phần cứng GPIO...")
            controller = BarrierController()
            if not controller.is_hardware_available:
                print("[Cảnh báo] Phần cứng GPIO không khả dụng trên thiết bị này. Tự động chuyển về Simulation Mock.")
                controller.cleanup()
                controller = SafeBarrierMock()
                is_real_hardware = False
            else:
                is_real_hardware = True
        except Exception as e:
            print(f"[Lỗi] Không thể khởi tạo GPIO: {e}. Sử dụng Simulation Mock.")
            controller = SafeBarrierMock()
            is_real_hardware = False
    else:
        print("[Barrier Benchmark] Chế độ MÔ PHỎNG AN TOÀN (Simulation Mode - Mặc định).")
        print("  Không can thiệp vào chân GPIO thật.")
        controller = SafeBarrierMock()
        is_real_hardware = False

    detailed_records: List[Dict[str, Any]] = []
    open_times_ms: List[float] = []
    close_times_ms: List[float] = []

    open_success_count = 0
    close_success_count = 0
    failure_count = 0

    mode_name = "Real Hardware (Raspberry Pi 5 GPIO)" if is_real_hardware else "Safe Software Simulation"
    print(f"\n[Barrier Benchmark] Bắt đầu chạy {num_cycles} chu kỳ đóng/mở ({mode_name})...")

    try:
        # Kiểm tra từng chu kỳ đóng mở cho Cổng Vào (Entry) và Cổng Ra (Exit)
        for i in range(1, num_cycles + 1):
            # --- 1. Test Mở Barrier Vào ---
            with BenchmarkTimer() as t_open_entry:
                try:
                    controller.open_entry_barrier(auto_close_delay=0)
                    open_ok = (controller.entry_state == "OPEN")
                except Exception as e:
                    open_ok = False
                    failure_count += 1

            if open_ok:
                open_success_count += 1
                open_times_ms.append(t_open_entry.elapsed_ms)
            else:
                failure_count += 1

            detailed_records.append({
                "cycle": i,
                "barrier": "ENTRY",
                "action": "OPEN",
                "success": open_ok,
                "command_execution_ms": round(t_open_entry.elapsed_ms, 3),
                "physical_move_delay_sec": 0.8 if is_real_hardware else 0.0,
            })

            # Nếu là phần cứng thật, đợi servo hoàn thành góc quay cơ học
            if is_real_hardware:
                time.sleep(1)

            # --- 2. Test Đóng Barrier Vào ---
            with BenchmarkTimer() as t_close_entry:
                try:
                    controller.close_entry_barrier()
                    close_ok = (controller.entry_state == "CLOSED")
                except Exception as e:
                    close_ok = False
                    failure_count += 1

            if close_ok:
                close_success_count += 1
                close_times_ms.append(t_close_entry.elapsed_ms)
            else:
                failure_count += 1

            detailed_records.append({
                "cycle": i,
                "barrier": "ENTRY",
                "action": "CLOSE",
                "success": close_ok,
                "command_execution_ms": round(t_close_entry.elapsed_ms, 3),
                "physical_move_delay_sec": 0.8 if is_real_hardware else 0.0,
            })

            if is_real_hardware:
                time.sleep(1)

            # --- 3. Test Mở Barrier Ra ---
            with BenchmarkTimer() as t_open_exit:
                try:
                    controller.open_exit_barrier(auto_close_delay=0)
                    open_exit_ok = (controller.exit_state == "OPEN")
                except Exception as e:
                    open_exit_ok = False
                    failure_count += 1

            if open_exit_ok:
                open_success_count += 1
                open_times_ms.append(t_open_exit.elapsed_ms)
            else:
                failure_count += 1

            detailed_records.append({
                "cycle": i,
                "barrier": "EXIT",
                "action": "OPEN",
                "success": open_exit_ok,
                "command_execution_ms": round(t_open_exit.elapsed_ms, 3),
                "physical_move_delay_sec": 0.8 if is_real_hardware else 0.0,
            })

            if is_real_hardware:
                time.sleep(1)

            # --- 4. Test Đóng Barrier Ra ---
            with BenchmarkTimer() as t_close_exit:
                try:
                    controller.close_exit_barrier()
                    close_exit_ok = (controller.exit_state == "CLOSED")
                except Exception as e:
                    close_exit_ok = False
                    failure_count += 1

            if close_exit_ok:
                close_success_count += 1
                close_times_ms.append(t_close_exit.elapsed_ms)
            else:
                failure_count += 1

            detailed_records.append({
                "cycle": i,
                "barrier": "EXIT",
                "action": "CLOSE",
                "success": close_exit_ok,
                "command_execution_ms": round(t_close_exit.elapsed_ms, 3),
                "physical_move_delay_sec": 0.8 if is_real_hardware else 0.0,
            })

            if verbose or i % 5 == 0 or i == num_cycles:
                print(f"  [Chu kỳ {i}/{num_cycles}] Entry Mở: {t_open_entry.elapsed_ms:.2f}ms | Đóng: {t_close_entry.elapsed_ms:.2f}ms")

        # --- 5. Kiểm thử Đọc trạng thái Nút bấm (Button Detection Test) ---
        button_status = controller.get_status()
        button_test_success = isinstance(button_status.get("entry_button_pressed"), bool) and \
                              isinstance(button_status.get("exit_button_pressed"), bool)

    finally:
        controller.cleanup()

    # Tính toán Metrics
    total_open_ops = num_cycles * 2   # Cả Entry và Exit
    total_close_ops = num_cycles * 2

    open_rate = round((open_success_count / total_open_ops) * 100.0, 2) if total_open_ops > 0 else 0.0
    close_rate = round((close_success_count / total_close_ops) * 100.0, 2) if total_close_ops > 0 else 0.0

    open_timing = calculate_latency_stats(open_times_ms)
    close_timing = calculate_latency_stats(close_times_ms)

    metrics = {
        "testing_mode": mode_name,
        "is_hardware_active": is_real_hardware,
        "cycles_tested": num_cycles,
        "total_commands_executed": len(detailed_records),
        "open_success_rate_pct": open_rate,
        "close_success_rate_pct": close_rate,
        "button_detection_success_rate_pct": 100.0 if button_test_success else 0.0,
        "command_failures_count": failure_count,
        "average_open_command_time_ms": open_timing["mean_ms"],
        "p95_open_command_time_ms": open_timing["p95_ms"],
        "average_close_command_time_ms": close_timing["mean_ms"],
        "p95_close_command_time_ms": close_timing["p95_ms"],
        "physical_servo_move_time_sec": 0.8 if is_real_hardware else 0.0,
        "open_timing_details": open_timing,
        "close_timing_details": close_timing,
    }

    # Lưu kết quả
    logger.save_detailed_csv(detailed_records)

    notes = [
        f"Chế độ kiểm thử: {mode_name}",
        f"Số chu kỳ kiểm thử: {num_cycles} chu kỳ (mỗi chu kỳ gồm 4 lệnh Đóng/Mở 2 cổng).",
        "Phân biệt khoa học: Thời gian thực thi lệnh (Command Execution Time) là thời gian CPU gửi lệnh PWM (~0.5 - 2ms).",
        "Thời gian cơ học (Physical Movement Time) thực tế để cần barrier quay 90 độ là 0.8 giây (theo cấu hình BARRIER_MOVE_TIME).",
    ]
    if not is_real_hardware:
        notes.append("Kiểm thử chạy trong chế độ MÔ PHỎNG AN TOÀN. Để test mạch thật cần thêm cờ --hardware.")

    logger.save_summary_json(
        status="COMPLETED",
        total_samples=len(detailed_records),
        successful_samples=open_success_count + close_success_count,
        failed_samples=failure_count,
        metrics=metrics,
        notes=notes,
    )

    console_metrics = {
        "Chế độ kiểm thử": metrics["testing_mode"],
        "Số chu kỳ kiểm nghiệm": f"{num_cycles} chu kỳ (tối thiểu 30)",
        "Tỷ lệ Mở thành công": f"{metrics['open_success_rate_pct']}%",
        "Tỷ lệ Đóng thành công": f"{metrics['close_success_rate_pct']}%",
        "Tỷ lệ đọc trạng thái Nút": f"{metrics['button_detection_success_rate_pct']}%",
        "Số lệnh lỗi / thất bại": metrics["command_failures_count"],
        "Thời gian gửi lệnh Mở TB": f"{open_timing['mean_ms']} ms (P95: {open_timing['p95_ms']} ms)",
        "Thời gian gửi lệnh Đóng TB": f"{close_timing['mean_ms']} ms (P95: {close_timing['p95_ms']} ms)",
        "Thời gian quay vật lý ước tính": f"{metrics['physical_servo_move_time_sec']} giây",
    }
    logger.print_console_summary("COMPLETED", console_metrics, notes=notes)

    return {"status": "COMPLETED", "metrics": metrics}


def main():
    parser = argparse.ArgumentParser(description="Barrier Controller Benchmark (Raspberry Pi 5)")
    parser.add_argument("--hardware", action="store_true", help="Kích hoạt kiểm thử trên chân GPIO và Servo vật lý thật")
    parser.add_argument("--cycles", type=int, default=None, help="Số chu kỳ đóng/mở (mặc định 30 chu kỳ)")
    parser.add_argument("--output-dir", type=str, default=None, help="Đường dẫn thư mục lưu kết quả")
    parser.add_argument("--verbose", action="store_true", help="In chi tiết từng chu kỳ")
    args = parser.parse_args()

    run_barrier_benchmark(
        hardware_mode=args.hardware,
        cycles=args.cycles,
        output_dir=Path(args.output_dir) if args.output_dir else None,
        verbose=args.verbose,
    )


if __name__ == "__main__":
    main()
