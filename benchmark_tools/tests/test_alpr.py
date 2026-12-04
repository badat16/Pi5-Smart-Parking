"""
Bài kiểm thử Benchmark: Nhận diện Biển số xe (ALPR - Automatic License Plate Recognition).
File: benchmark_tools/tests/test_alpr.py

Tái sử dụng: core/plate_engine.py (PlateEngine)
Chỉ số đo lường:
1. Tỷ lệ phát hiện biển số (Plate Detection Rate)
2. Độ chính xác nhận diện biển số chuẩn xác (Exact Plate Recognition Accuracy)
3. Độ chính xác nhận diện ký tự (Character Recognition Accuracy qua Levenshtein)
4. Tỷ lệ nhận diện thất bại (Recognition Failure Rate)
5. Thời gian xử lý trung bình, Min, Max, Std, P95 (ms)
"""

import argparse
import os
import sys
import time
from pathlib import Path
from typing import Dict, Any, List, Optional

import cv2

# Đảm bảo đường dẫn gốc được nhận diện
ROOT_DIR = Path(__file__).resolve().parent.parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from benchmark_tools import config_test
from benchmark_tools.utils.metrics import (
    calculate_alpr_metrics,
    normalize_plate,
    calculate_character_accuracy,
)
from benchmark_tools.utils.result_logger import ResultLogger
from benchmark_tools.utils.test_helpers import BenchmarkTimer, load_ground_truth_csv


def run_alpr_benchmark(
    images_dir: Optional[Path] = None,
    gt_csv_path: Optional[Path] = None,
    output_dir: Optional[Path] = None,
    device: str = "cpu",
    verbose: bool = False,
) -> Dict[str, Any]:
    """
    Thực thi bài đo kiểm thử ALPR trên tập dữ liệu ảnh và file ground-truth.
    """
    images_dir = Path(images_dir) if images_dir else config_test.ALPR_IMAGES_DIR
    gt_csv_path = Path(gt_csv_path) if gt_csv_path else config_test.ALPR_GROUND_TRUTH_CSV
    output_dir = Path(output_dir) if output_dir else config_test.RESULTS_ALPR_DIR

    logger = ResultLogger(test_name="alpr", output_dir=output_dir)

    # 1. Kiểm tra tập dữ liệu
    is_valid, msg, rows = load_ground_truth_csv(gt_csv_path, expected_headers=["filename", "plate"])
    if not is_valid:
        notes = [msg, "Chưa cung cấp dataset hoặc file ground_truth.csv chưa có nhãn mẫu."]
        logger.save_summary_json(
            status="SKIPPED",
            total_samples=0,
            successful_samples=0,
            failed_samples=0,
            metrics={},
            notes=notes,
        )
        logger.print_console_summary("SKIPPED", {}, notes=notes)
        return {"status": "SKIPPED", "message": msg}

    # 2. Khởi tạo PlateEngine từ mã nguồn gốc
    try:
        from core.plate_engine import PlateEngine
        print(f"[ALPR Benchmark] Khởi tạo PlateEngine trên thiết bị '{device}'...")
        engine = PlateEngine(device=device)
    except Exception as e:
        err_msg = f"Lỗi khởi tạo PlateEngine: {e}"
        notes = [err_msg]
        logger.save_summary_json(
            status="FAILED",
            total_samples=len(rows),
            successful_samples=0,
            failed_samples=len(rows),
            metrics={},
            notes=notes,
        )
        logger.print_console_summary("FAILED", {}, notes=notes)
        return {"status": "FAILED", "error": err_msg}

    # 3. Tiến hành đánh giá từng mẫu ảnh
    detailed_records: List[Dict[str, Any]] = []
    print(f"\n[ALPR Benchmark] Bắt đầu đánh giá {len(rows)} mẫu ảnh từ: {images_dir}")

    for idx, row in enumerate(rows, start=1):
        filename = row["filename"]
        gt_plate = row["plate"]
        gt_normalized = normalize_plate(gt_plate)

        img_path = images_dir / filename
        if not img_path.exists():
            # Thử tìm tương đối theo thư mục images_dir
            alt_path = images_dir.parent / filename
            if alt_path.exists():
                img_path = alt_path

        if not img_path.exists():
            detailed_records.append({
                "sample_index": idx,
                "filename": filename,
                "detected": False,
                "predicted_plate": "",
                "ground_truth_plate": gt_plate,
                "is_exact_match": False,
                "char_accuracy_pct": 0.0,
                "processing_time_ms": 0.0,
                "error": f"Không tìm thấy file ảnh: {filename}",
            })
            continue

        frame = cv2.imread(str(img_path))
        if frame is None or frame.size == 0:
            detailed_records.append({
                "sample_index": idx,
                "filename": filename,
                "detected": False,
                "predicted_plate": "",
                "ground_truth_plate": gt_plate,
                "is_exact_match": False,
                "char_accuracy_pct": 0.0,
                "processing_time_ms": 0.0,
                "error": f"Không thể giải mã ảnh: {filename}",
            })
            continue

        # Đo thời gian phát hiện và nhận diện biển số
        with BenchmarkTimer() as timer:
            try:
                detections = engine.detect_and_read(frame)
            except Exception as e:
                detections = []
                det_error = str(e)
            else:
                det_error = None

        detected = len(detections) > 0
        pred_plate = ""
        if detected:
            # Lấy kết quả biển số đầu tiên tìm thấy
            pred_plate = detections[0].get("plate", "")
            if pred_plate == "unknown":
                pred_plate = ""

        pred_normalized = normalize_plate(pred_plate)
        is_exact = (detected and pred_normalized == gt_normalized and len(gt_normalized) > 0)
        char_acc = calculate_character_accuracy(pred_plate, gt_plate) if detected else 0.0

        record = {
            "sample_index": idx,
            "filename": filename,
            "detected": detected,
            "predicted_plate": pred_plate,
            "ground_truth_plate": gt_plate,
            "is_exact_match": is_exact,
            "char_accuracy_pct": char_acc,
            "processing_time_ms": round(timer.elapsed_ms, 2),
            "error": det_error if det_error else ("OK" if is_exact else ("MISMATCH" if detected else "NO_DETECTION")),
        }
        detailed_records.append(record)

        if verbose or idx % 10 == 0 or idx == len(rows):
            status_symbol = "✓" if is_exact else "✗"
            print(f"  [{idx}/{len(rows)}] {status_symbol} {filename:<20} | Pred: {pred_normalized:<10} | GT: {gt_normalized:<10} | {timer.elapsed_ms:.1f}ms")

    # 4. Tính toán toàn bộ chỉ số metrics
    metrics = calculate_alpr_metrics(detailed_records)

    # 5. Lưu kết quả
    logger.save_detailed_csv(detailed_records)
    logger.save_summary_json(
        status="COMPLETED",
        total_samples=len(detailed_records),
        successful_samples=metrics.get("exact_matches", 0),
        failed_samples=len(detailed_records) - metrics.get("exact_matches", 0),
        metrics=metrics,
        notes=[
            f"Tổng số ảnh kiểm tra: {len(detailed_records)}",
            "Độ chính xác chuẩn xác (Exact Accuracy) yêu cầu khớp 100% toàn bộ chuỗi ký tự đã chuẩn hóa.",
            "Chuẩn hóa: Viết hoa, loại bỏ dấu gạch ngang, chấm, khoảng trắng.",
        ],
    )

    logger.print_console_summary(
        status="COMPLETED",
        key_metrics={
            "Tổng số mẫu thử": metrics["total_samples"],
            "Tỷ lệ phát hiện biển số": f"{metrics['plate_detection_rate_pct']}%",
            "Độ chính xác chuẩn xác (Exact)": f"{metrics['exact_recognition_accuracy_pct']}%",
            "Độ chính xác ký tự (Levenshtein)": f"{metrics['average_character_accuracy_pct']}%",
            "Tỷ lệ nhận diện thất bại": f"{metrics['recognition_failure_rate_pct']}%",
            "Thời gian xử lý trung bình": f"{metrics['timing']['mean_ms']} ms",
            "Độ lệch chuẩn (Std)": f"{metrics['timing']['std_ms']} ms",
            "Thời gian P95": f"{metrics['timing']['p95_ms']} ms",
            "Thời gian Min / Max": f"{metrics['timing']['min_ms']} ms / {metrics['timing']['max_ms']} ms",
        },
    )

    return {"status": "COMPLETED", "metrics": metrics}


def main():
    parser = argparse.ArgumentParser(description="ALPR Benchmark for Smart Parking System (Raspberry Pi 5)")
    parser.add_argument("--dataset-dir", type=str, default=None, help="Đường dẫn thư mục chứa ảnh biển số")
    parser.add_argument("--gt-csv", type=str, default=None, help="Đường dẫn file ground_truth.csv")
    parser.add_argument("--output-dir", type=str, default=None, help="Đường dẫn thư mục lưu kết quả")
    parser.add_argument("--device", type=str, default="cpu", help="Thiết bị tính toán (cpu/cuda)")
    parser.add_argument("--verbose", action="store_true", help="In chi tiết từng mẫu thử")
    args = parser.parse_args()

    run_alpr_benchmark(
        images_dir=Path(args.dataset_dir) if args.dataset_dir else None,
        gt_csv_path=Path(args.gt_csv) if args.gt_csv else None,
        output_dir=Path(args.output_dir) if args.output_dir else None,
        device=args.device,
        verbose=args.verbose,
    )


if __name__ == "__main__":
    main()
