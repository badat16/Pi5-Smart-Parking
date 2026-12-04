"""
Bộ ghi và xuất kết quả Benchmark (Result Logger).
Tự động lưu trữ chi tiết:
- File CSV chứa kết quả từng mẫu thử nghiệm.
- File JSON chứa báo cáo tổng hợp chỉ số, môi trường thực thi chuẩn ISO-8601.
- In tóm tắt đẹp mắt ra màn hình terminal.
- Đặt tên file theo timestamp (YYYYMMDD_HHMMSS) chống ghi đè kết quả cũ.
"""

import csv
import json
import os
import platform
import sys
from datetime import datetime
from pathlib import Path
from typing import Dict, Any, List, Optional


def get_environment_info() -> Dict[str, str]:
    """Thu thập thông tin môi trường phần cứng và phần mềm thực tế."""
    device_model = "Unknown Device"

    # Kiểm tra model Raspberry Pi nếu có
    model_path = Path("/proc/device-tree/model")
    if model_path.exists():
        try:
            device_model = model_path.read_text().strip().replace("\x00", "")
        except Exception:
            device_model = "Raspberry Pi (Unknown Model)"
    else:
        # Máy tính Linux / Windows
        device_model = f"{platform.system()} ({platform.machine()})"

    return {
        "device": device_model,
        "platform": platform.platform(),
        "python_version": sys.version.split()[0],
        "processor": platform.processor() or platform.machine(),
    }


class ResultLogger:
    """Lớp xử lý lưu trữ file và hiển thị kết quả kiểm thử."""

    def __init__(self, test_name: str, output_dir: Path):
        self.test_name = test_name
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        self.start_time = datetime.now()
        self.timestamp_str = self.start_time.strftime("%Y%m%d_%H%M%S")
        self.iso_timestamp = self.start_time.isoformat()

        self.csv_filename = f"{self.test_name}_{self.timestamp_str}.csv"
        self.json_filename = f"{self.test_name}_{self.timestamp_str}.json"

        self.csv_path = self.output_dir / self.csv_filename
        self.json_path = self.output_dir / self.json_filename

    def save_detailed_csv(self, records: List[Dict[str, Any]]) -> Optional[Path]:
        """Lưu danh sách chi tiết từng mẫu thử vào file CSV."""
        if not records:
            return None

        fieldnames = list(records[0].keys())
        # Đảm bảo các keys đồng nhất
        for r in records:
            for k in r.keys():
                if k not in fieldnames:
                    fieldnames.append(k)

        with open(self.csv_path, mode="w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            for r in records:
                writer.writerow(r)

        return self.csv_path

    def save_summary_json(
        self,
        status: str,
        total_samples: int,
        successful_samples: int,
        failed_samples: int,
        metrics: Dict[str, Any],
        notes: Optional[List[str]] = None,
        extra_data: Optional[Dict[str, Any]] = None,
    ) -> Path:
        """Lưu báo cáo tổng hợp chuẩn JSON."""
        summary = {
            "test_name": self.test_name,
            "timestamp": self.iso_timestamp,
            "status": status,
            "total_samples": total_samples,
            "successful_samples": successful_samples,
            "failed_samples": failed_samples,
            "metrics": metrics,
            "environment": get_environment_info(),
            "notes": notes or [],
        }

        if extra_data:
            summary["details"] = extra_data

        with open(self.json_path, mode="w", encoding="utf-8") as f:
            json.dump(summary, f, indent=4, ensure_ascii=False)

        return self.json_path

    def print_console_summary(
        self,
        status: str,
        key_metrics: Dict[str, Any],
        notes: Optional[List[str]] = None,
    ) -> None:
        """In tóm tắt kết quả kiểm thử ra console."""
        separator = "=" * 68
        sub_sep = "-" * 68

        status_tag = f"[{status}]"
        print(f"\n{separator}")
        print(f"  BÁO CÁO KẾT QUẢ KIỂM THỬ: {self.test_name.upper()} {status_tag:>35}")
        print(separator)
        print(f"  • Thời gian thực hiện: {self.iso_timestamp}")
        print(f"  • File JSON tổng hợp : {self.json_path.name}")
        if self.csv_path.exists():
            print(f"  • File CSV chi tiết  : {self.csv_path.name}")
        print(sub_sep)
        print("  CHỈ SỐ ĐO LƯỜNG (METRICS):")
        for k, v in key_metrics.items():
            if isinstance(v, dict):
                print(f"    - {k}:")
                for sub_k, sub_v in v.items():
                    print(f"        * {sub_k}: {sub_v}")
            elif v is None:
                print(f"    - {k:<36}: KHÔNG KHẢ DỤNG (UNAVAILABLE)")
            else:
                print(f"    - {k:<36}: {v}")

        if notes:
            print(sub_sep)
            print("  GHI CHÚ:")
            for n in notes:
                print(f"    * {n}")
        print(f"{separator}\n")
