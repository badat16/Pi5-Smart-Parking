"""
Các tiện ích hỗ trợ kiểm thử an toàn (Test Helpers):
- BenchmarkTimer: Đo thời gian thực thi chính xác (ms).
- TemporaryDatabase: Quản lý database SQLite cô lập hoàn toàn với production.
- SafeBarrierMock: Mock điều khiển barrier trong chế độ mô phỏng.
- Kiểm tra tính hợp lệ của dataset và ground truth CSV.
"""

import csv
import os
import time
from pathlib import Path
from typing import Dict, Any, List, Optional, Tuple

import numpy as np


class BenchmarkTimer:
    """Context manager đo thời gian thực thi bằng time.perf_counter()."""

    def __init__(self):
        self.start_time: float = 0.0
        self.end_time: float = 0.0
        self.elapsed_ms: float = 0.0
        self.elapsed_sec: float = 0.0

    def __enter__(self):
        self.start_time = time.perf_counter()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.end_time = time.perf_counter()
        self.elapsed_sec = self.end_time - self.start_time
        self.elapsed_ms = self.elapsed_sec * 1000.0


class TemporaryDatabase:
    """
    Context manager tạo database tạm thời để kiểm thử hàm database.
    Tự động dọn dẹp và xóa file sau khi test hoàn tất, bảo vệ 100% database thật.
    """

    def __init__(self, db_path: Optional[Path] = None):
        if db_path is None:
            from benchmark_tools.config_test import TEMP_DB_PATH
            self.db_path = TEMP_DB_PATH
        else:
            self.db_path = Path(db_path)

        self.db_instance = None

    def __enter__(self):
        # Đảm bảo xóa file cũ nếu còn sót lại
        if self.db_path.exists():
            try:
                self.db_path.unlink()
            except Exception:
                pass

        from database import ParkingDatabase
        self.db_instance = ParkingDatabase(str(self.db_path))
        return self.db_instance

    def __exit__(self, exc_type, exc_val, exc_tb):
        if self.db_instance is not None:
            try:
                self.db_instance.close()
            except Exception:
                pass
            self.db_instance = None

        # Dọn dẹp file db tạm thời
        if self.db_path.exists():
            try:
                self.db_path.unlink()
            except Exception:
                pass


class SafeBarrierMock:
    """
    Bộ giả lập BarrierController phục vụ kiểm thử mô phỏng (Simulation Mode).
    Cung cấp giao diện tương tự BarrierController thực tế nhưng không điều khiển chân GPIO.
    """

    def __init__(self):
        self.entry_state = "CLOSED"
        self.exit_state = "CLOSED"
        self.is_hardware_available = False
        self.action_callback = None
        self._action_queue = []

    def open_entry_barrier(self, auto_close_delay: Optional[float] = None) -> None:
        self.entry_state = "OPEN"

    def close_entry_barrier(self) -> None:
        self.entry_state = "CLOSED"

    def open_exit_barrier(self, auto_close_delay: Optional[float] = None) -> None:
        self.exit_state = "OPEN"

    def close_exit_barrier(self) -> None:
        self.exit_state = "CLOSED"

    def close_all(self) -> None:
        self.close_entry_barrier()
        self.close_exit_barrier()

    def get_status(self) -> Dict[str, Any]:
        return {
            "hardware_enabled": False,
            "entry_barrier": self.entry_state,
            "exit_barrier": self.exit_state,
            "entry_button_pressed": False,
            "exit_button_pressed": False,
        }

    def cleanup(self) -> None:
        self.close_all()


def load_ground_truth_csv(
    csv_path: Path,
    expected_headers: Optional[List[str]] = None,
) -> Tuple[bool, str, List[Dict[str, str]]]:
    """
    Đọc file Ground Truth CSV một cách an toàn.
    Trả về (is_valid, message, rows).
    """
    csv_file = Path(csv_path)
    if not csv_file.exists():
        return False, f"File Ground Truth không tồn tại: {csv_file}", []

    rows: List[Dict[str, str]] = []
    try:
        with open(csv_file, mode="r", encoding="utf-8-sig") as f:
            reader = csv.DictReader(f)
            fieldnames = [fn.strip() for fn in (reader.fieldnames or [])]

            if expected_headers:
                for h in expected_headers:
                    if h not in fieldnames:
                        return False, f"File CSV thiếu cột bắt buộc '{h}'. Các cột hiện có: {fieldnames}", []

            for row in reader:
                # Bỏ qua dòng trống hoặc comment
                cleaned_row = {k.strip(): (v.strip() if v else "") for k, v in row.items() if k}
                if any(cleaned_row.values()):
                    rows.append(cleaned_row)

    except Exception as e:
        return False, f"Lỗi đọc file CSV {csv_file}: {e}", []

    if not rows:
        return False, f"File CSV rỗng hoặc chưa có dữ liệu gán nhãn: {csv_file}", []

    return True, f"Tải thành công {len(rows)} mẫu gán nhãn.", rows
