"""
Bài kiểm thử Benchmark: Hiệu năng Cơ sở dữ liệu SQLite (Database Benchmark).
File: benchmark_tools/tests/test_database.py

Tái sử dụng: database.py (ParkingDatabase)
BẢO VỆ DỮ LIỆU:
Tuyệt đối KHÔNG sử dụng file production 'parking_system.db'.
Khởi tạo database tạm thời cô lập hoàn toàn, tự động dọn dẹp sau khi kiểm thử kết thúc.

Chỉ số đo lường:
1. Thời gian Thêm mới phiên gửi (Insert Time: mean, p95, min, max ms)
2. Thời gian Truy vấn biển số xe (Query by Plate Time ms)
3. Thời gian Tìm kiếm khuôn mặt tương đồng (Face Embedding Search Time ms)
4. Thời gian Cập nhật phiên gửi (Update Session Time ms)
5. Thời gian Đóng phiên gửi / Check-out (Close Session Time ms)
6. Tỷ lệ giao dịch thành công (Successful Transaction Rate %)
7. Số lượng giao dịch thất bại (Failed Transactions Count)
"""

import argparse
import os
import sys
import time
from pathlib import Path
from typing import Dict, Any, List, Optional

import numpy as np

# Đảm bảo đường dẫn gốc được nhận diện
ROOT_DIR = Path(__file__).resolve().parent.parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from benchmark_tools import config_test
from benchmark_tools.utils.metrics import calculate_latency_stats
from benchmark_tools.utils.result_logger import ResultLogger
from benchmark_tools.utils.test_helpers import BenchmarkTimer, TemporaryDatabase


def run_database_benchmark(
    iterations: Optional[int] = None,
    output_dir: Optional[Path] = None,
    verbose: bool = False,
) -> Dict[str, Any]:
    """
    Thực thi bài kiểm thử hiệu năng cơ sở dữ liệu trên SQLite tạm thời.
    """
    output_dir = Path(output_dir) if output_dir else config_test.RESULTS_DATABASE_DIR
    logger = ResultLogger(test_name="database", output_dir=output_dir)
    num_iterations = iterations if iterations is not None else config_test.DB_TEST_ITERATIONS

    print(f"\n[Database Benchmark] Khởi tạo Database tạm thời an toàn: {config_test.TEMP_DB_PATH.name}...")

    detailed_records: List[Dict[str, Any]] = []
    insert_times: List[float] = []
    query_plate_times: List[float] = []
    query_face_times: List[float] = []
    update_times: List[float] = []
    close_times: List[float] = []

    success_tx = 0
    failed_tx = 0

    with TemporaryDatabase(config_test.TEMP_DB_PATH) as db:
        print(f"[Database Benchmark] Bắt đầu chạy {num_iterations} chu kỳ giao dịch (CRUD)...")

        # Chuẩn bị một số embedding ngẫu nhiên 512 chiều mô phỏng InsightFace
        np.random.seed(42)
        mock_embeddings = [
            (np.random.randn(512).astype(np.float32) / np.linalg.norm(np.random.randn(512)))
            for _ in range(num_iterations)
        ]

        created_sessions: List[Dict[str, Any]] = []

        # 1. Benchmark INSERT (register)
        for i in range(num_iterations):
            plate = f"29A{10000 + i}"
            emb = mock_embeddings[i]
            driver = f"User {i + 1}"

            with BenchmarkTimer() as t_ins:
                try:
                    s_id = db.register(person_name=driver, plate=plate, embedding=emb)
                    created_sessions.append({"id": s_id, "plate": plate, "embedding": emb})
                    success_tx += 1
                    insert_times.append(t_ins.elapsed_ms)
                    ins_ok = True
                except Exception as e:
                    failed_tx += 1
                    ins_ok = False

            detailed_records.append({
                "iteration": i + 1,
                "operation": "INSERT (register)",
                "target": plate,
                "success": ins_ok,
                "latency_ms": round(t_ins.elapsed_ms, 3),
            })

        # 2. Benchmark QUERY BY PLATE (find_active_by_plate)
        for item in created_sessions:
            plate = item["plate"]
            with BenchmarkTimer() as t_q_plate:
                try:
                    found = db.find_active_by_plate(plate)
                    query_ok = (found is not None and found["id"] == item["id"])
                    if query_ok:
                        success_tx += 1
                        query_plate_times.append(t_q_plate.elapsed_ms)
                    else:
                        failed_tx += 1
                except Exception:
                    failed_tx += 1
                    query_ok = False

            detailed_records.append({
                "iteration": item["id"],
                "operation": "QUERY_BY_PLATE",
                "target": plate,
                "success": query_ok,
                "latency_ms": round(t_q_plate.elapsed_ms, 3),
            })

        # 3. Benchmark QUERY BY FACE (find_best_face_active - Cosine Similarity across all active sessions)
        # Kiểm tra với mẫu query là chính embedding đã lưu (cần tìm thấy đúng với sim score ~ 1.0)
        for idx, item in enumerate(created_sessions[: min(20, len(created_sessions))]):
            query_emb = item["embedding"]
            with BenchmarkTimer() as t_q_face:
                try:
                    best = db.find_best_face_active(query_emb)
                    face_ok = (best is not None and best["id"] == item["id"] and best["score"] > 0.99)
                    if face_ok:
                        success_tx += 1
                        query_face_times.append(t_q_face.elapsed_ms)
                    else:
                        failed_tx += 1
                except Exception:
                    failed_tx += 1
                    face_ok = False

            detailed_records.append({
                "iteration": idx + 1,
                "operation": "QUERY_BY_FACE (Cosine Search)",
                "target": f"Session #{item['id']}",
                "success": face_ok,
                "latency_ms": round(t_q_face.elapsed_ms, 3),
            })

        # 4. Benchmark UPDATE (update_person_name)
        for item in created_sessions:
            new_name = f"Updated Driver #{item['id']}"
            with BenchmarkTimer() as t_upd:
                try:
                    db.update_person_name(session_id=item["id"], person_name=new_name)
                    success_tx += 1
                    update_times.append(t_upd.elapsed_ms)
                    upd_ok = True
                except Exception:
                    failed_tx += 1
                    upd_ok = False

            detailed_records.append({
                "iteration": item["id"],
                "operation": "UPDATE (person_name)",
                "target": f"Session #{item['id']}",
                "success": upd_ok,
                "latency_ms": round(t_upd.elapsed_ms, 3),
            })

        # 5. Benchmark CLOSE SESSION (Check-out)
        for item in created_sessions:
            with BenchmarkTimer() as t_close:
                try:
                    res = db.close_session(session_id=item["id"], match_score=0.95)
                    close_ok = (res is not None and res["session_id"] == item["id"])
                    if close_ok:
                        success_tx += 1
                        close_times.append(t_close.elapsed_ms)
                    else:
                        failed_tx += 1
                except Exception:
                    failed_tx += 1
                    close_ok = False

            detailed_records.append({
                "iteration": item["id"],
                "operation": "CLOSE_SESSION (Check-out)",
                "target": f"Session #{item['id']}",
                "success": close_ok,
                "latency_ms": round(t_close.elapsed_ms, 3),
            })

        # 6. Benchmark Edge Cases & Invalid Queries
        # Truy vấn biển số không tồn tại
        with BenchmarkTimer() as t_inv_plate:
            res_inv = db.find_active_by_plate("99Z99999_NON_EXISTENT")
            inv_ok = (res_inv is None)
            if inv_ok:
                success_tx += 1
            else:
                failed_tx += 1
        detailed_records.append({
            "iteration": 9999,
            "operation": "EDGE_CASE (Query Non-existent Plate)",
            "target": "99Z99999",
            "success": inv_ok,
            "latency_ms": round(t_inv_plate.elapsed_ms, 3),
        })

        # Đóng session không tồn tại (mong đợi ném ValueError)
        with BenchmarkTimer() as t_inv_close:
            try:
                db.close_session(session_id=99999999)
                handled_ok = False
                failed_tx += 1
            except ValueError:
                handled_ok = True
                success_tx += 1
        detailed_records.append({
            "iteration": 9999,
            "operation": "EDGE_CASE (Close Non-existent Session -> ValueError)",
            "target": "ID 99999999",
            "success": handled_ok,
            "latency_ms": round(t_inv_close.elapsed_ms, 3),
        })

        # Kiểm tra số lượng phiên gần nhất
        recent = db.get_recent_sessions(limit=10)
        history_ok = (len(recent) == 10)

    print("[Database Benchmark] Đã dọn dẹp và xóa hoàn toàn file SQLite tạm thời.")

    # Tính toán Metrics
    total_tx = len(detailed_records)
    tx_success_rate = round((success_tx / total_tx) * 100.0, 2) if total_tx > 0 else 0.0

    ins_stats = calculate_latency_stats(insert_times)
    query_plate_stats = calculate_latency_stats(query_plate_times)
    query_face_stats = calculate_latency_stats(query_face_times)
    upd_stats = calculate_latency_stats(update_times)
    close_stats = calculate_latency_stats(close_times)

    metrics = {
        "total_transactions": total_tx,
        "successful_transactions": success_tx,
        "failed_transactions": failed_tx,
        "transaction_success_rate_pct": tx_success_rate,
        "insert_timing_ms": ins_stats,
        "query_plate_timing_ms": query_plate_stats,
        "query_face_timing_ms": query_face_stats,
        "update_timing_ms": upd_stats,
        "close_session_timing_ms": close_stats,
    }

    # Lưu kết quả
    logger.save_detailed_csv(detailed_records)

    notes = [
        f"Số vòng lặp kiểm thử: {num_iterations} chu kỳ CRUD.",
        "Toàn bộ kiểm thử được thực thi trên database SQLite cô lập và đã tự động dọn dẹp sạch sẽ.",
        "Database sản xuất (parking_system.db) được bảo toàn 100%, không bị ảnh hưởng.",
    ]

    logger.save_summary_json(
        status="COMPLETED",
        total_samples=total_tx,
        successful_samples=success_tx,
        failed_samples=failed_tx,
        metrics=metrics,
        notes=notes,
    )

    console_metrics = {
        "Tổng số giao dịch kiểm thử": total_tx,
        "Tỷ lệ giao dịch thành công": f"{tx_success_rate}%",
        "Số giao dịch thất bại": failed_tx,
        "Thời gian INSERT TB (Register)": f"{ins_stats['mean_ms']} ms (P95: {ins_stats['p95_ms']} ms)",
        "Thời gian QUERY BIỂN SỐ TB": f"{query_plate_stats['mean_ms']} ms (P95: {query_plate_stats['p95_ms']} ms)",
        "Thời gian QUERY KHUÔN MẶT TB": f"{query_face_stats['mean_ms']} ms (P95: {query_face_stats['p95_ms']} ms)",
        "Thời gian UPDATE TB": f"{upd_stats['mean_ms']} ms (P95: {upd_stats['p95_ms']} ms)",
        "Thời gian CHECK-OUT TB": f"{close_stats['mean_ms']} ms (P95: {close_stats['p95_ms']} ms)",
    }
    logger.print_console_summary("COMPLETED", console_metrics, notes=notes)

    return {"status": "COMPLETED", "metrics": metrics}


def main():
    parser = argparse.ArgumentParser(description="Database Performance Benchmark (SQLite)")
    parser.add_argument("--iterations", type=int, default=None, help="Số lượng mẫu kiểm thử (mặc định 100)")
    parser.add_argument("--output-dir", type=str, default=None, help="Đường dẫn thư mục lưu kết quả")
    parser.add_argument("--verbose", action="store_true", help="In chi tiết từng giao dịch")
    args = parser.parse_args()

    run_database_benchmark(
        iterations=args.iterations,
        output_dir=Path(args.output_dir) if args.output_dir else None,
        verbose=args.verbose,
    )


if __name__ == "__main__":
    main()
