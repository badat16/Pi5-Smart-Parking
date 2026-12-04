"""
Bài kiểm thử Benchmark: Nhận diện Khuôn mặt Tài xế (Driver Face Recognition).
File: benchmark_tools/tests/test_face.py

Tái sử dụng: core/face_engine.py (FaceEngine InsightFace buffalo_sc)
Chỉ số đo lường:
1. Tỷ lệ phát hiện khuôn mặt (Face Detection Rate)
2. Độ chính xác nhận diện danh tính (Correct Identity Recognition Rate)
3. Tỷ lệ chấp nhận nhầm (FAR - False Acceptance Rate) nếu có cặp so sánh
4. Tỷ lệ từ chối nhầm (FRR - False Rejection Rate) nếu có cặp so sánh
5. Thời gian xử lý trung bình và P95 (ms)
6. Số lượng ảnh không có mặt (No face) và ảnh có nhiều mặt (Multiple faces)
"""

import argparse
import os
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, Any, List, Optional, Tuple

import cv2
import numpy as np

# Đảm bảo đường dẫn gốc được nhận diện
ROOT_DIR = Path(__file__).resolve().parent.parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from benchmark_tools import config_test
from benchmark_tools.utils.metrics import calculate_face_metrics, calculate_latency_stats
from benchmark_tools.utils.result_logger import ResultLogger
from benchmark_tools.utils.test_helpers import BenchmarkTimer, load_ground_truth_csv


def cosine_similarity(emb1: np.ndarray, emb2: np.ndarray) -> float:
    """Tính độ tương đồng Cosine Similarity giữa 2 vector embedding đã chuẩn hóa L2."""
    v1 = np.asarray(emb1, dtype=np.float32)
    v2 = np.asarray(emb2, dtype=np.float32)
    n1 = np.linalg.norm(v1)
    n2 = np.linalg.norm(v2)
    if n1 == 0 or n2 == 0 or v1.shape != v2.shape:
        return 0.0
    return float(np.dot(v1 / n1, v2 / n2))


def run_face_benchmark(
    images_dir: Optional[Path] = None,
    gt_csv_path: Optional[Path] = None,
    output_dir: Optional[Path] = None,
    threshold: Optional[float] = None,
    verbose: bool = False,
) -> Dict[str, Any]:
    """
    Thực thi bài đo kiểm thử Face Recognition trên tập dữ liệu ảnh và file ground-truth.
    """
    images_dir = Path(images_dir) if images_dir else config_test.FACE_IMAGES_DIR
    gt_csv_path = Path(gt_csv_path) if gt_csv_path else config_test.FACE_GROUND_TRUTH_CSV
    output_dir = Path(output_dir) if output_dir else config_test.RESULTS_FACE_DIR
    match_threshold = threshold if threshold is not None else config_test.FACE_MATCH_THRESHOLD

    logger = ResultLogger(test_name="face", output_dir=output_dir)

    # 1. Kiểm tra tập dữ liệu
    is_valid, msg, rows = load_ground_truth_csv(gt_csv_path, expected_headers=["filename", "identity"])
    if not is_valid:
        notes = [msg, "Chưa cung cấp dataset hoặc file ground_truth.csv chưa có nhãn mẫu (filename, identity)."]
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

    # 2. Khởi tạo FaceEngine từ core
    try:
        from core.face_engine import FaceEngine
        print(f"[Face Benchmark] Khởi tạo FaceEngine InsightFace...")
        engine = FaceEngine(
            model_name=getattr(config_test.prod_config, "FACE_MODEL_NAME", "buffalo_sc") if config_test.prod_config else "buffalo_sc",
            det_thresh=config_test.FACE_DET_THRESHOLD,
            det_size=getattr(config_test.prod_config, "FACE_DET_SIZE", (320, 320)) if config_test.prod_config else (320, 320),
            min_face_size=getattr(config_test.prod_config, "FACE_MIN_SIZE", 45) if config_test.prod_config else 45,
            num_threads=getattr(config_test.prod_config, "ONNX_NUM_THREADS", 4) if config_test.prod_config else 4,
        )
    except Exception as e:
        err_msg = f"Lỗi khởi tạo FaceEngine: {e}"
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

    # 3. Quá trình 1: Trích xuất embedding cho từng ảnh
    detailed_records: List[Dict[str, Any]] = []
    identity_to_embeddings = defaultdict(list)
    sample_embeddings = []

    print(f"\n[Face Benchmark] Bắt đầu đánh giá {len(rows)} mẫu ảnh từ: {images_dir}")

    for idx, row in enumerate(rows, start=1):
        filename = row["filename"]
        identity = row["identity"].strip()

        img_path = images_dir / filename
        if not img_path.exists():
            alt_path = images_dir.parent / filename
            if alt_path.exists():
                img_path = alt_path

        if not img_path.exists():
            detailed_records.append({
                "sample_index": idx,
                "filename": filename,
                "identity_gt": identity,
                "num_faces": 0,
                "primary_face_found": False,
                "predicted_identity": "NO_IMAGE",
                "similarity_score": 0.0,
                "is_identity_evaluated": False,
                "is_identity_correct": False,
                "processing_time_ms": 0.0,
                "status": f"Không tìm thấy file ảnh: {filename}",
            })
            sample_embeddings.append(None)
            continue

        frame = cv2.imread(str(img_path))
        if frame is None or frame.size == 0:
            detailed_records.append({
                "sample_index": idx,
                "filename": filename,
                "identity_gt": identity,
                "num_faces": 0,
                "primary_face_found": False,
                "predicted_identity": "DECODE_ERROR",
                "similarity_score": 0.0,
                "is_identity_evaluated": False,
                "is_identity_correct": False,
                "processing_time_ms": 0.0,
                "status": f"Không thể giải mã ảnh: {filename}",
            })
            sample_embeddings.append(None)
            continue

        with BenchmarkTimer() as timer:
            try:
                faces = engine.analyze(frame)
                primary_face = engine.choose_primary_face(faces)
                embedding = None
                if primary_face is not None:
                    embedding = engine.get_embedding(primary_face)
            except Exception as e:
                faces = []
                primary_face = None
                embedding = None

        num_faces = len(faces)
        primary_found = (primary_face is not None and embedding is not None)

        if primary_found:
            identity_to_embeddings[identity].append({
                "index": idx - 1,
                "filename": filename,
                "embedding": embedding,
            })
            sample_embeddings.append(embedding)
        else:
            sample_embeddings.append(None)

        detailed_records.append({
            "sample_index": idx,
            "filename": filename,
            "identity_gt": identity,
            "num_faces": num_faces,
            "primary_face_found": primary_found,
            "predicted_identity": "",
            "similarity_score": 0.0,
            "is_identity_evaluated": False,
            "is_identity_correct": False,
            "processing_time_ms": round(timer.elapsed_ms, 2),
            "status": "FACE_EXTRACTED" if primary_found else ("NO_FACE" if num_faces == 0 else "MULTIPLE_OR_INVALID_FACES"),
        })

        if verbose or idx % 10 == 0 or idx == len(rows):
            print(f"  [{idx}/{len(rows)}] {filename:<20} | Faces: {num_faces} | Primary: {primary_found} | {timer.elapsed_ms:.1f}ms")

    # 4. Quá trình 2: Đánh giá nhận diện danh tính và tính cặp Genuine / Impostor
    # Xây dựng Gallery (Bộ tham chiếu tạm thời từ mẫu đầu tiên của mỗi identity có > 1 mẫu, hoặc 1 mẫu tham chiếu)
    gallery = {}
    probes = []

    for id_name, samples_list in identity_to_embeddings.items():
        if len(samples_list) >= 2:
            # Mẫu đầu tiên làm Gallery tham chiếu, các mẫu còn lại làm Probe thử nghiệm
            gallery[id_name] = samples_list[0]["embedding"]
            for probe_item in samples_list[1:]:
                probes.append((id_name, probe_item))
        elif len(samples_list) == 1:
            # Chỉ có 1 ảnh: đưa vào gallery để làm đối chứng impostor
            gallery[id_name] = samples_list[0]["embedding"]

    # Đánh giá Probes với Gallery
    for id_gt, probe_item in probes:
        probe_idx = probe_item["index"]
        probe_emb = probe_item["embedding"]

        best_id = "UNKNOWN"
        best_score = -1.0

        for gal_id, gal_emb in gallery.items():
            sim = cosine_similarity(probe_emb, gal_emb)
            if sim > best_score:
                best_score = sim
                best_id = gal_id

        is_match = (best_score >= match_threshold and best_id == id_gt)
        detailed_records[probe_idx]["predicted_identity"] = best_id if best_score >= match_threshold else "UNKNOWN"
        detailed_records[probe_idx]["similarity_score"] = round(best_score, 4)
        detailed_records[probe_idx]["is_identity_evaluated"] = True
        detailed_records[probe_idx]["is_identity_correct"] = is_match
        detailed_records[probe_idx]["status"] = "MATCH" if is_match else ("MISMATCH" if best_score >= match_threshold else "REJECTED_BELOW_THRESH")

    # 5. Tính toán Genuine Scores và Impostor Scores
    genuine_scores: List[float] = []
    impostor_scores: List[float] = []

    identities = list(identity_to_embeddings.keys())
    for i, id_a in enumerate(identities):
        items_a = identity_to_embeddings[id_a]
        # Cặp Genuine: cùng người (khác ảnh)
        for idx1 in range(len(items_a)):
            for idx2 in range(idx1 + 1, len(items_a)):
                sim = cosine_similarity(items_a[idx1]["embedding"], items_a[idx2]["embedding"])
                genuine_scores.append(sim)

        # Cặp Impostor: khác người
        for j in range(i + 1, len(identities)):
            id_b = identities[j]
            items_b = identity_to_embeddings[id_b]
            for item_a in items_a:
                for item_b in items_b:
                    sim = cosine_similarity(item_a["embedding"], item_b["embedding"])
                    impostor_scores.append(sim)

    # 6. Tổng hợp Metrics
    metrics = calculate_face_metrics(
        detailed_records,
        genuine_scores=genuine_scores if len(genuine_scores) >= 5 else None,
        impostor_scores=impostor_scores if len(impostor_scores) >= 5 else None,
        threshold=match_threshold,
    )

    # 7. Lưu kết quả
    logger.save_detailed_csv(detailed_records)

    notes = [
        f"Tổng số ảnh kiểm tra: {len(detailed_records)}",
        f"Ngưỡng so khớp Cosine Similarity cấu hình: {match_threshold}",
        "Chú ý: Ngưỡng 0.45 là ngưỡng khoảng cách Cosine, không tương đương 45% độ chính xác.",
    ]
    if len(genuine_scores) < 5 or len(impostor_scores) < 5:
        notes.append(
            f"Số lượng cặp Genuine ({len(genuine_scores)}) hoặc Impostor ({len(impostor_scores)}) "
            f"không đủ (cần tối thiểu 5 cặp mỗi loại) để tính FAR/FRR có ý nghĩa thống kê -> Đánh dấu UNAVAILABLE."
        )

    logger.save_summary_json(
        status="COMPLETED",
        total_samples=len(detailed_records),
        successful_samples=metrics.get("detected_faces_count", 0),
        failed_samples=metrics.get("no_face_count", 0),
        metrics=metrics,
        notes=notes,
    )

    console_metrics = {
        "Tổng số mẫu ảnh": metrics["total_samples"],
        "Tỷ lệ phát hiện khuôn mặt": f"{metrics['face_detection_rate_pct']}%",
        "Số ảnh không tìm thấy mặt (No face)": metrics["no_face_count"],
        "Số ảnh có nhiều khuôn mặt": metrics["multiple_faces_count"],
        "Độ chính xác định danh (Rank-1)": (
            f"{metrics['identity_accuracy_pct']}%" if metrics["identity_accuracy_pct"] is not None else "UNAVAILABLE (Cần >= 2 ảnh/người)"
        ),
        "Tỷ lệ chấp nhận nhầm (FAR)": f"{metrics['far_pct']}%" if metrics["far_pct"] is not None else "UNAVAILABLE",
        "Tỷ lệ từ chối nhầm (FRR)": f"{metrics['frr_pct']}%" if metrics["frr_pct"] is not None else "UNAVAILABLE",
        "Ngưỡng Cosine Similarity": metrics["configured_threshold"],
        "Thời gian xử lý trung bình": f"{metrics['timing']['mean_ms']} ms",
        "Thời gian xử lý P95": f"{metrics['timing']['p95_ms']} ms",
    }
    logger.print_console_summary("COMPLETED", console_metrics, notes=notes)

    return {"status": "COMPLETED", "metrics": metrics}


def main():
    parser = argparse.ArgumentParser(description="Face Recognition Benchmark for Smart Parking System")
    parser.add_argument("--dataset-dir", type=str, default=None, help="Đường dẫn thư mục chứa ảnh khuôn mặt")
    parser.add_argument("--gt-csv", type=str, default=None, help="Đường dẫn file ground_truth.csv")
    parser.add_argument("--output-dir", type=str, default=None, help="Đường dẫn thư mục lưu kết quả")
    parser.add_argument("--threshold", type=float, default=None, help="Ngưỡng Cosine Similarity (mặc định 0.45)")
    parser.add_argument("--verbose", action="store_true", help="In chi tiết từng mẫu thử")
    args = parser.parse_args()

    run_face_benchmark(
        images_dir=Path(args.dataset_dir) if args.dataset_dir else None,
        gt_csv_path=Path(args.gt_csv) if args.gt_csv else None,
        output_dir=Path(args.output_dir) if args.output_dir else None,
        threshold=args.threshold,
        verbose=args.verbose,
    )


if __name__ == "__main__":
    main()
