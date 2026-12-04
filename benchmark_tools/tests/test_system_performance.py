"""
Bài kiểm thử Benchmark: Hiệu năng Phần cứng Raspberry Pi 5 (System Performance Benchmark).
File: benchmark_tools/tests/test_system_performance.py

Theo dõi định kỳ (chu kỳ mặc định 1.0s):
- CPU Usage tổng thể và từng core (%)
- RAM Usage (MB, %, Total MB)
- CPU Temperature (°C)
- Process Memory Usage (RSS MB, VMS MB)
- Uptime hệ thống và dung lượng Disk

Hỗ trợ 2 chế độ:
1. Chế độ Nghỉ (Idle Mode - Mặc định):
   Đo mức tiêu thụ tài nguyên nền của Raspberry Pi 5 khi không chạy tải AI.
2. Chế độ Tải đầy đủ (Full Workload Mode):
   Đo tài nguyên khi hệ thống bãi đỗ xe chính (main_parking_system.py) đang hoạt động.
   Tự động tìm kiếm Process ID của hệ thống đang chạy.
   TUYỆT ĐỐI KHÔNG tự động mở bản sao thứ 2 gây quá tải CPU/RAM.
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
from benchmark_tools.utils.result_logger import ResultLogger
from benchmark_tools.utils.system_monitor import SystemMonitor, find_process_by_name


def run_system_performance_benchmark(
    duration_sec: Optional[int] = None,
    interval_sec: Optional[float] = None,
    workload_mode: bool = False,
    output_dir: Optional[Path] = None,
    verbose: bool = False,
) -> Dict[str, Any]:
    """
    Thực thi bài kiểm thử hiệu năng tài nguyên hệ thống Raspberry Pi 5.
    """
    duration = duration_sec if duration_sec is not None else config_test.DEFAULT_MONITOR_DURATION
    interval = interval_sec if interval_sec is not None else config_test.SYSTEM_MONITOR_INTERVAL
    output_dir = Path(output_dir) if output_dir else config_test.RESULTS_SYSTEM_DIR

    logger = ResultLogger(test_name="system", output_dir=output_dir)

    target_pid = None
    target_proc_name = "None"
    actual_mode = "Idle Baseline Mode"

    # Kiểm tra xem hệ thống chính có đang chạy không
    main_proc = find_process_by_name("main_parking_system.py")

    if workload_mode:
        if main_proc is not None:
            target_pid = main_proc.pid
            target_proc_name = f"main_parking_system.py (PID {target_pid})"
            actual_mode = "Full Workload Mode (Live Parking System Active)"
            print(f"[System Benchmark] Phát hiện hệ thống chính đang chạy: {target_proc_name}")
        else:
            actual_mode = "Idle Baseline Mode (Workload not running)"
            print("[System Benchmark] [THÔNG BÁO] Không tìm thấy tiến trình 'main_parking_system.py'.")
            print("  Hệ thống chuyển về đo chế độ Nghỉ (Idle Baseline Mode).")
            print("  (Lưu ý khoa học: Không tự tiện mở bản sao thứ 2 của hệ thống chính để tránh nghẽn CPU).")
    else:
        if main_proc is not None:
            target_pid = main_proc.pid
            target_proc_name = f"main_parking_system.py (PID {target_pid})"
            print(f"[System Benchmark] Chú ý: main_parking_system.py đang chạy nền (PID {target_pid}).")
        else:
            target_proc_name = f"Current Benchmark Process (PID {os.getpid()})"

    print(f"\n[System Benchmark] Bắt đầu theo dõi tài nguyên phần cứng ({actual_mode})...")
    print(f"  • Thời lượng đo: {duration} giây | Chu kỳ lấy mẫu: {interval}s")
    print(f"  • Tiến trình theo dõi: {target_proc_name}")

    monitor = SystemMonitor(target_pid=target_pid)
    detailed_samples: List[Dict[str, Any]] = []

    t_start = time.time()
    sample_idx = 0

    while time.time() - t_start < duration:
        sample_idx += 1
        metrics_now = monitor.get_current_metrics()
        detailed_samples.append(metrics_now)

        if verbose or sample_idx % 2 == 0 or (time.time() - t_start >= duration - interval):
            core_str = "/".join(f"{c:.0f}%" for c in metrics_now["cpu_per_core_pct"][:4])
            temp_str = f"{metrics_now['cpu_temp_c']}°C" if metrics_now['cpu_temp_c'] is not None else "N/A"
            print(
                f"  [{sample_idx:>2}] CPU: {metrics_now['cpu_overall_pct']:>4.1f}% (Cores: {core_str}) | "
                f"RAM: {metrics_now['ram_used_mb']:>5.0f}MB ({metrics_now['ram_pct']:>4.1f}%) | "
                f"Nhiệt độ: {temp_str:>6} | Tiến trình RAM: {metrics_now['process_ram_rss_mb']:>5.1f}MB"
            )

        time.sleep(interval)

    # Tổng hợp thống kê
    summary_stats = {}
    if detailed_samples:
        cpu_vals = [s["cpu_overall_pct"] for s in detailed_samples]
        ram_pct_vals = [s["ram_pct"] for s in detailed_samples]
        ram_mb_vals = [s["ram_used_mb"] for s in detailed_samples]
        temp_vals = [s["cpu_temp_c"] for s in detailed_samples if s["cpu_temp_c"] is not None]
        proc_mem_vals = [s["process_ram_rss_mb"] for s in detailed_samples if s["process_ram_rss_mb"] > 0]

        import numpy as np

        summary_stats = {
            "mode": actual_mode,
            "target_process": target_proc_name,
            "sample_count": len(detailed_samples),
            "monitoring_duration_sec": round(time.time() - t_start, 1),
            "cpu_overall_mean_pct": round(float(np.mean(cpu_vals)), 1),
            "cpu_overall_max_pct": round(float(np.max(cpu_vals)), 1),
            "cpu_overall_min_pct": round(float(np.min(cpu_vals)), 1),
            "ram_used_mean_mb": round(float(np.mean(ram_mb_vals)), 1),
            "ram_used_max_mb": round(float(np.max(ram_mb_vals)), 1),
            "ram_mean_pct": round(float(np.mean(ram_pct_vals)), 1),
            "ram_max_pct": round(float(np.max(ram_pct_vals)), 1),
            "cpu_temperature_mean_c": round(float(np.mean(temp_vals)), 1) if temp_vals else None,
            "cpu_temperature_max_c": round(float(np.max(temp_vals)), 1) if temp_vals else None,
            "process_rss_mean_mb": round(float(np.mean(proc_mem_vals)), 1) if proc_mem_vals else 0.0,
            "process_rss_max_mb": round(float(np.max(proc_mem_vals)), 1) if proc_mem_vals else 0.0,
            "system_uptime_hours": round(detailed_samples[-1]["system_uptime_sec"] / 3600.0, 2),
            "disk_used_gb": detailed_samples[-1]["disk_used_gb"],
            "disk_total_gb": detailed_samples[-1]["disk_total_gb"],
            "disk_percent": detailed_samples[-1]["disk_pct"],
        }

    # Chuyển đổi định dạng chi tiết để lưu CSV (mở rộng list cpu_per_core thành các cột riêng)
    csv_rows = []
    for s in detailed_samples:
        row = dict(s)
        cores = row.pop("cpu_per_core_pct", [])
        for c_idx, c_val in enumerate(cores):
            row[f"cpu_core_{c_idx}_pct"] = c_val
        csv_rows.append(row)

    # Lưu kết quả
    logger.save_detailed_csv(csv_rows)

    notes = [
        f"Chế độ thực thi: {actual_mode}",
        f"Tiến trình theo dõi: {target_proc_name}",
        f"Thời lượng đo: {duration} giây (Tổng cộng {len(detailed_samples)} mẫu số liệu).",
    ]
    if workload_mode and main_proc is None:
        notes.append(
            "CẢNH BÁO MINH BẠCH: Chế độ full workload được yêu cầu nhưng tiến trình main_parking_system.py "
            "không hoạt động vào thời điểm đo. Báo cáo ghi nhận chính xác theo chế độ Idle, "
            "không giả mạo kết quả đầy tải."
        )

    logger.save_summary_json(
        status="COMPLETED",
        total_samples=len(detailed_samples),
        successful_samples=len(detailed_samples),
        failed_samples=0,
        metrics=summary_stats,
        notes=notes,
    )

    console_metrics = {
        "Chế độ kiểm thử": actual_mode,
        "Tiến trình mục tiêu": target_proc_name,
        "CPU trung bình": f"{summary_stats['cpu_overall_mean_pct']}% (Max: {summary_stats['cpu_overall_max_pct']}%)",
        "RAM sử dụng trung bình": f"{summary_stats['ram_used_mean_mb']} MB ({summary_stats['ram_mean_pct']}%)",
        "RAM đỉnh điểm (Max RAM)": f"{summary_stats['ram_used_max_mb']} MB ({summary_stats['ram_max_pct']}%)",
        "Nhiệt độ CPU trung bình": f"{summary_stats['cpu_temperature_mean_c']}°C (Max: {summary_stats['cpu_temperature_max_c']}°C)" if summary_stats['cpu_temperature_mean_c'] else "N/A",
        "Bộ nhớ tiến trình (RSS)": f"{summary_stats['process_rss_mean_mb']} MB",
        "Thời gian hoạt động hệ thống": f"{summary_stats['system_uptime_hours']} giờ",
        "Dung lượng ổ đĩa": f"{summary_stats['disk_used_gb']} GB / {summary_stats['disk_total_gb']} GB ({summary_stats['disk_percent']}%)",
    }
    logger.print_console_summary("COMPLETED", console_metrics, notes=notes)

    return {"status": "COMPLETED", "metrics": summary_stats}


def main():
    parser = argparse.ArgumentParser(description="Raspberry Pi 5 System Performance Benchmark")
    parser.add_argument("--duration", type=int, default=None, help="Thời gian theo dõi (giây, mặc định 10s)")
    parser.add_argument("--interval", type=float, default=None, help="Khoảng thời gian lấy mẫu (giây, mặc định 1.0s)")
    parser.add_argument("--workload", action="store_true", help="Chế độ full workload (theo dõi main_parking_system)")
    parser.add_argument("--output-dir", type=str, default=None, help="Đường dẫn thư mục lưu kết quả")
    parser.add_argument("--verbose", action="store_true", help="In chi tiết từng mẫu thu thập")
    args = parser.parse_args()

    run_system_performance_benchmark(
        duration_sec=args.duration,
        interval_sec=args.interval,
        workload_mode=args.workload,
        output_dir=Path(args.output_dir) if args.output_dir else None,
        verbose=args.verbose,
    )


if __name__ == "__main__":
    main()
