"""
Module giám sát tài nguyên phần cứng hệ thống (Raspberry Pi 5 / Linux / Multi-core CPU).
Sử dụng psutil để ghi nhận định kỳ: CPU tổng thể, CPU từng core, RAM, Nhiệt độ CPU,
Bộ nhớ tiến trình (Process RSS/VMS), Disk và Uptime.
"""

import os
import sys
import time
import threading
from typing import Dict, Any, List, Optional
import psutil


def get_cpu_temperature() -> Optional[float]:
    """Đọc nhiệt độ CPU thực tế trên Raspberry Pi 5 hoặc hệ thống Linux."""
    # Cách 1: Đọc từ thermal_zone0 trên Linux/Raspberry Pi OS
    try:
        with open("/sys/class/thermal/thermal_zone0/temp", "r") as f:
            temp_raw = f.read().strip()
            return round(float(temp_raw) / 1000.0, 1)
    except Exception:
        pass

    # Cách 2: Qua psutil sensors_temperatures
    try:
        if hasattr(psutil, "sensors_temperatures"):
            temps = psutil.sensors_temperatures()
            if "cpu_thermal" in temps and temps["cpu_thermal"]:
                return round(temps["cpu_thermal"][0].current, 1)
            elif "coretemp" in temps and temps["coretemp"]:
                return round(temps["coretemp"][0].current, 1)
            elif "k10temp" in temps and temps["k10temp"]:
                return round(temps["k10temp"][0].current, 1)
            # Lấy cảm biến đầu tiên nếu có
            for sensor_name, entries in temps.items():
                if entries:
                    return round(entries[0].current, 1)
    except Exception:
        pass

    return None


def get_system_uptime() -> float:
    """Thời gian hoạt động của hệ điều hành kể từ lúc boot (giây)."""
    try:
        return round(time.time() - psutil.boot_time(), 1)
    except Exception:
        return 0.0


def find_process_by_name(keyword: str) -> Optional[psutil.Process]:
    """Tìm tiến trình đang chạy theo từ khóa dòng lệnh (ví dụ: 'main_parking_system.py')."""
    for proc in psutil.process_iter(["pid", "name", "cmdline"]):
        try:
            cmdline = proc.info.get("cmdline") or []
            cmd_str = " ".join(cmdline)
            if keyword in cmd_str and proc.pid != os.getpid():
                return proc
        except (psutil.NoSuchProcess, psutil.AccessDenied, psutil.ZombieProcess):
            continue
    return None


class SystemMonitor:
    """Lớp thu thập và theo dõi tài nguyên hệ thống trong quá trình benchmark."""

    def __init__(self, target_pid: Optional[int] = None):
        self.target_pid = target_pid
        self.target_proc = None
        if target_pid:
            try:
                self.target_proc = psutil.Process(target_pid)
            except Exception:
                self.target_proc = None
        else:
            self.target_proc = psutil.Process(os.getpid())

        self._samples: List[Dict[str, Any]] = []
        self._lock = threading.Lock()
        self._running = False
        self._thread: Optional[threading.Thread] = None

    def get_current_metrics(self) -> Dict[str, Any]:
        """Lấy một mẫu số đo tài nguyên tức thời."""
        # CPU
        cpu_overall = psutil.cpu_percent(interval=None)
        cpu_per_core = psutil.cpu_percent(interval=None, percpu=True)

        # RAM
        mem = psutil.virtual_memory()

        # Disk
        disk = psutil.disk_usage("/")

        # Tiến trình mục tiêu (Process Memory & CPU)
        proc_mem_rss_mb = 0.0
        proc_mem_vms_mb = 0.0
        proc_cpu = 0.0
        if self.target_proc and self.target_proc.is_running():
            try:
                p_mem = self.target_proc.memory_info()
                proc_mem_rss_mb = round(p_mem.rss / (1024 * 1024), 2)
                proc_mem_vms_mb = round(p_mem.vms / (1024 * 1024), 2)
                proc_cpu = self.target_proc.cpu_percent(interval=None)
            except Exception:
                pass

        return {
            "timestamp": time.time(),
            "cpu_overall_pct": float(cpu_overall),
            "cpu_per_core_pct": [float(c) for c in cpu_per_core],
            "ram_used_mb": round(mem.used / (1024 * 1024), 1),
            "ram_available_mb": round(mem.available / (1024 * 1024), 1),
            "ram_total_mb": round(mem.total / (1024 * 1024), 1),
            "ram_pct": float(mem.percent),
            "cpu_temp_c": get_cpu_temperature(),
            "process_cpu_pct": float(proc_cpu),
            "process_ram_rss_mb": float(proc_mem_rss_mb),
            "process_ram_vms_mb": float(proc_mem_vms_mb),
            "system_uptime_sec": get_system_uptime(),
            "disk_used_gb": round(disk.used / (1024 ** 3), 2),
            "disk_total_gb": round(disk.total / (1024 ** 3), 2),
            "disk_pct": float(disk.percent),
        }

    def start_background_logging(self, interval: float = 1.0) -> None:
        """Bắt đầu thu thập số liệu nền theo chu kỳ (mặc định 1.0 giây)."""
        if self._running:
            return

        with self._lock:
            self._samples.clear()
            self._running = True

        def _worker():
            # Warm up cpu_percent
            psutil.cpu_percent(interval=None)
            while self._running:
                m = self.get_current_metrics()
                with self._lock:
                    self._samples.append(m)
                time.sleep(interval)

        self._thread = threading.Thread(target=_worker, daemon=True)
        self._thread.start()

    def stop_background_logging(self) -> List[Dict[str, Any]]:
        """Dừng thu thập nền và trả về danh sách toàn bộ các mẫu đã ghi."""
        self._running = False
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=2.0)

        with self._lock:
            return list(self._samples)

    def get_summary(self) -> Dict[str, Any]:
        """Tính toán giá trị trung bình, lớn nhất, nhỏ nhất trong suốt thời gian theo dõi."""
        with self._lock:
            samples = list(self._samples)

        if not samples:
            return {}

        cpu_vals = [s["cpu_overall_pct"] for s in samples]
        ram_vals = [s["ram_pct"] for s in samples]
        ram_mb_vals = [s["ram_used_mb"] for s in samples]
        temp_vals = [s["cpu_temp_c"] for s in samples if s["cpu_temp_c"] is not None]
        proc_rss_vals = [s["process_ram_rss_mb"] for s in samples if s["process_ram_rss_mb"] > 0]

        summary = {
            "sample_count": len(samples),
            "duration_sec": round(samples[-1]["timestamp"] - samples[0]["timestamp"], 1) if len(samples) > 1 else 0.0,
            "cpu_mean_pct": round(float(np.mean(cpu_vals)), 1) if cpu_vals else 0.0,
            "cpu_max_pct": round(float(np.max(cpu_vals)), 1) if cpu_vals else 0.0,
            "cpu_min_pct": round(float(np.min(cpu_vals)), 1) if cpu_vals else 0.0,
            "ram_mean_pct": round(float(np.mean(ram_vals)), 1) if ram_vals else 0.0,
            "ram_max_pct": round(float(np.max(ram_vals)), 1) if ram_vals else 0.0,
            "ram_mean_used_mb": round(float(np.mean(ram_mb_vals)), 1) if ram_mb_vals else 0.0,
            "ram_max_used_mb": round(float(np.max(ram_mb_vals)), 1) if ram_mb_vals else 0.0,
            "temp_mean_c": round(float(np.mean(temp_vals)), 1) if temp_vals else None,
            "temp_max_c": round(float(np.max(temp_vals)), 1) if temp_vals else None,
            "temp_min_c": round(float(np.min(temp_vals)), 1) if temp_vals else None,
            "process_rss_mean_mb": round(float(np.mean(proc_rss_vals)), 1) if proc_rss_vals else 0.0,
            "process_rss_max_mb": round(float(np.max(proc_rss_vals)), 1) if proc_rss_vals else 0.0,
        }
        return summary
