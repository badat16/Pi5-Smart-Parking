"""
Module tính toán các chỉ số đánh giá (Evaluation Metrics) chuẩn xác cho hệ thống.
Bao gồm: Độ trễ (Mean, Min, Max, Std, P95), Tỷ lệ nhận diện biển số (Exact, Character),
Nhận diện khuôn mặt (Detection rate, FAR, FRR, Rank-1), Theo dõi phương tiện (FPS, ID Switch),
và Nhận diện ô đỗ xe (Occupancy, Wrong slot assignment).
"""

from typing import List, Dict, Any, Optional, Tuple
import numpy as np


def calculate_latency_stats(latencies_ms: List[float]) -> Dict[str, float]:
    """
    Tính toán các chỉ số thống kê thời gian xử lý (độ trễ tính bằng ms).
    Trả về dict với: count, mean, std, min, max, p50, p90, p95, p99.
    """
    if not latencies_ms:
        return {
            "count": 0,
            "mean_ms": 0.0,
            "std_ms": 0.0,
            "min_ms": 0.0,
            "max_ms": 0.0,
            "p50_ms": 0.0,
            "p90_ms": 0.0,
            "p95_ms": 0.0,
            "p99_ms": 0.0,
        }

    arr = np.array(latencies_ms, dtype=np.float64)
    return {
        "count": int(len(arr)),
        "mean_ms": round(float(np.mean(arr)), 2),
        "std_ms": round(float(np.std(arr)), 2),
        "min_ms": round(float(np.min(arr)), 2),
        "max_ms": round(float(np.max(arr)), 2),
        "p50_ms": round(float(np.percentile(arr, 50)), 2),
        "p90_ms": round(float(np.percentile(arr, 90)), 2),
        "p95_ms": round(float(np.percentile(arr, 95)), 2),
        "p99_ms": round(float(np.percentile(arr, 99)), 2),
    }


def normalize_plate(plate_str: Optional[str]) -> str:
    """
    Chuẩn hóa chuỗi biển số xe:
    - Loại bỏ dấu cách, gạch ngang, chấm, ký tự đặc biệt.
    - Chuyển thành chữ in hoa.
    - KHÔNG tự tiện sửa đổi ký tự để đảm bảo tính khách quan của phép đo.
    """
    if plate_str is None:
        return ""
    cleaned = str(plate_str).strip().upper()
    for char in [" ", "-", ".", "_", ":", "\n", "\t", "\r"]:
        cleaned = cleaned.replace(char, "")
    return cleaned


def levenshtein_distance(s1: str, s2: str) -> int:
    """
    Tính khoảng cách chỉnh sửa Levenshtein giữa hai chuỗi ký tự.
    """
    m, n = len(s1), len(s2)
    dp = [[0] * (n + 1) for _ in range(m + 1)]

    for i in range(m + 1):
        dp[i][0] = i
    for j in range(n + 1):
        dp[0][j] = j

    for i in range(1, m + 1):
        for j in range(1, n + 1):
            if s1[i - 1] == s2[j - 1]:
                cost = 0
            else:
                cost = 1
            dp[i][j] = min(
                dp[i - 1][j] + 1,      # Deletion
                dp[i][j - 1] + 1,      # Insertion
                dp[i - 1][j - 1] + cost  # Substitution
            )

    return dp[m][n]


def calculate_character_accuracy(pred_plate: str, gt_plate: str) -> float:
    """
    Tính độ chính xác nhận diện ký tự (Character Accuracy %) dựa trên Levenshtein distance:
    Acc = max(0.0, 1.0 - (Levenshtein(pred, gt) / len(gt))) * 100.
    """
    pred_clean = normalize_plate(pred_plate)
    gt_clean = normalize_plate(gt_plate)

    if not gt_clean:
        return 100.0 if not pred_clean else 0.0

    dist = levenshtein_distance(pred_clean, gt_clean)
    accuracy = max(0.0, 1.0 - (dist / float(len(gt_clean)))) * 100.0
    return round(accuracy, 2)


def calculate_alpr_metrics(results: List[Dict[str, Any]]) -> Dict[str, Any]:
    """
    Tổng hợp các chỉ số ALPR từ danh sách kết quả từng ảnh.
    Mỗi phần tử kết quả gồm:
    - filename: str
    - detected: bool
    - predicted_plate: str
    - ground_truth_plate: str
    - is_exact_match: bool
    - processing_time_ms: float
    - error: Optional[str]
    """
    total = len(results)
    if total == 0:
        return {
            "total_samples": 0,
            "plate_detection_rate_pct": 0.0,
            "exact_recognition_accuracy_pct": 0.0,
            "average_character_accuracy_pct": 0.0,
            "recognition_failure_rate_pct": 0.0,
            "timing": calculate_latency_stats([]),
        }

    detected_count = sum(1 for r in results if r.get("detected", False))
    exact_match_count = sum(1 for r in results if r.get("is_exact_match", False))
    failed_recognition_count = total - exact_match_count

    char_accuracies = [
        calculate_character_accuracy(r.get("predicted_plate", ""), r.get("ground_truth_plate", ""))
        for r in results
        if r.get("detected", False)
    ]
    avg_char_acc = float(np.mean(char_accuracies)) if char_accuracies else 0.0

    latencies = [r["processing_time_ms"] for r in results if "processing_time_ms" in r]

    return {
        "total_samples": total,
        "detected_samples": detected_count,
        "exact_matches": exact_match_count,
        "plate_detection_rate_pct": round((detected_count / total) * 100.0, 2),
        "exact_recognition_accuracy_pct": round((exact_match_count / total) * 100.0, 2),
        "average_character_accuracy_pct": round(avg_char_acc, 2),
        "recognition_failure_rate_pct": round((failed_recognition_count / total) * 100.0, 2),
        "timing": calculate_latency_stats(latencies),
    }


def calculate_face_metrics(
    results: List[Dict[str, Any]],
    genuine_scores: Optional[List[float]] = None,
    impostor_scores: Optional[List[float]] = None,
    threshold: float = 0.45,
) -> Dict[str, Any]:
    """
    Tổng hợp các chỉ số Nhận diện khuôn mặt (Face Recognition).
    - Face Detection Rate
    - No face count, Multiple face count
    - Correct Identity Recognition Rate (Rank-1)
    - FAR & FRR (khi có đủ cặp so sánh genuine/impostor)
    """
    total = len(results)
    if total == 0:
        return {
            "total_samples": 0,
            "face_detection_rate_pct": 0.0,
            "no_face_count": 0,
            "multiple_faces_count": 0,
            "identity_accuracy_pct": None,
            "far_pct": None,
            "frr_pct": None,
            "timing": calculate_latency_stats([]),
        }

    detected_faces = sum(1 for r in results if r.get("num_faces", 0) > 0)
    no_face_count = sum(1 for r in results if r.get("num_faces", 0) == 0)
    multi_face_count = sum(1 for r in results if r.get("num_faces", 0) > 1)

    identity_evaluated = [r for r in results if r.get("is_identity_evaluated", False)]
    if identity_evaluated:
        correct_id_count = sum(1 for r in identity_evaluated if r.get("is_identity_correct", False))
        identity_acc = round((correct_id_count / len(identity_evaluated)) * 100.0, 2)
    else:
        identity_acc = None

    # Tính FAR (False Acceptance Rate) & FRR (False Rejection Rate) nếu có
    far_pct = None
    frr_pct = None

    if impostor_scores and len(impostor_scores) > 0:
        # Impostor cặp khác người nhưng score >= threshold -> False Accept
        false_accepts = sum(1 for s in impostor_scores if s >= threshold)
        far_pct = round((false_accepts / len(impostor_scores)) * 100.0, 2)

    if genuine_scores and len(genuine_scores) > 0:
        # Genuine cặp cùng người nhưng score < threshold -> False Reject
        false_rejects = sum(1 for s in genuine_scores if s < threshold)
        frr_pct = round((false_rejects / len(genuine_scores)) * 100.0, 2)

    latencies = [r["processing_time_ms"] for r in results if "processing_time_ms" in r]

    return {
        "total_samples": total,
        "detected_faces_count": detected_faces,
        "face_detection_rate_pct": round((detected_faces / total) * 100.0, 2),
        "no_face_count": no_face_count,
        "multiple_faces_count": multi_face_count,
        "identity_accuracy_pct": identity_acc,
        "far_pct": far_pct,
        "frr_pct": frr_pct,
        "configured_threshold": threshold,
        "timing": calculate_latency_stats(latencies),
    }


def calculate_parking_slot_metrics(
    evaluations: List[Dict[str, Any]],
    state_update_times_ms: Optional[List[float]] = None,
) -> Dict[str, Any]:
    """
    Tính toán chỉ số nhận diện ô đỗ xe (12 ô: A1..D3).
    Mỗi phần tử evaluation:
    - total_slots_checked: int
    - correct_slots: int
    - occupied_true_positive: int
    - occupied_false_positive: int
    - occupied_false_negative: int
    - empty_true_negative: int
    - wrong_slot_assignments: int
    """
    if not evaluations:
        return {
            "total_evaluations": 0,
            "overall_accuracy_pct": 0.0,
            "occupied_detection_rate_pct": 0.0,
            "empty_detection_rate_pct": 0.0,
            "false_occupancy_rate_pct": 0.0,
            "wrong_slot_assignment_count": 0,
            "average_state_update_time_ms": 0.0,
        }

    tp = sum(e.get("occupied_true_positive", 0) for e in evaluations)
    fp = sum(e.get("occupied_false_positive", 0) for e in evaluations)
    fn = sum(e.get("occupied_false_negative", 0) for e in evaluations)
    tn = sum(e.get("empty_true_negative", 0) for e in evaluations)
    wrong_assignments = sum(e.get("wrong_slot_assignments", 0) for e in evaluations)

    total_predictions = tp + fp + fn + tn
    overall_acc = ((tp + tn) / total_predictions * 100.0) if total_predictions > 0 else 0.0

    actual_occupied = tp + fn
    occupied_rate = ((tp / actual_occupied) * 100.0) if actual_occupied > 0 else 0.0

    actual_empty = tn + fp
    empty_rate = ((tn / actual_empty) * 100.0) if actual_empty > 0 else 0.0

    false_occupancy_rate = ((fp / actual_empty) * 100.0) if actual_empty > 0 else 0.0

    avg_time = float(np.mean(state_update_times_ms)) if state_update_times_ms else 0.0

    return {
        "total_evaluations": len(evaluations),
        "total_slot_checks": total_predictions,
        "true_positives_occupied": tp,
        "true_negatives_empty": tn,
        "false_positives_occupied": fp,
        "false_negatives_missed": fn,
        "overall_accuracy_pct": round(overall_acc, 2),
        "occupied_detection_rate_pct": round(occupied_rate, 2),
        "empty_detection_rate_pct": round(empty_rate, 2),
        "false_occupancy_rate_pct": round(false_occupancy_rate, 2),
        "wrong_slot_assignment_count": wrong_assignments,
        "average_state_update_time_ms": round(avg_time, 2),
    }
