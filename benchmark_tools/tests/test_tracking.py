"""
Bài kiểm thử Benchmark: Theo dõi Đa phương tiện (Vehicle Tracking Benchmark).
File: benchmark_tools/tests/test_tracking.py

Tái sử dụng: core/vehicle_tracker.py (VehicleTracker & LightweightTracker nguyên bản)
Chỉ số đo lường:
1. FPS xử lý thực tế (Processing FPS)
2. Thời gian xử lý khung hình trung bình, Min, Max, Std, P95 (Frame Processing Time)
3. Tổng số phương tiện phát hiện (Detected Vehicles)
4. Số lượng Track ID đã cấp phát (Assigned Track IDs)
5. Số lượng Track tạo mới và Track bị mất (Created & Lost Tracks)
6. Số lần đổi ID (ID Switch) - Khi có Ground Truth Trajectory
7. Độ liên tục theo dõi (Tracking Continuity) & Phân mảnh (Fragmentation) - Khi có Ground Truth Trajectory

Cung cấp 2 chế độ:
- Chế độ A: Đo hiệu năng cơ bản (FPS, độ trễ, số Track) trên Video / Camera.
- Chế độ B: Đo độ chính xác bám vết (ID Switch, Continuity) khi có file Ground Truth.
"""

import argparse
import os
import sys
import time
from pathlib import Path
from typing import Dict, Any, List, Optional, Tuple, Set

import cv2
import numpy as np

# Đảm bảo đường dẫn gốc được nhận diện
ROOT_DIR = Path(__file__).resolve().parent.parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from benchmark_tools import config_test
from benchmark_tools.utils.metrics import calculate_latency_stats
from benchmark_tools.utils.result_logger import ResultLogger
from benchmark_tools.utils.test_helpers import BenchmarkTimer, load_ground_truth_csv


def calculate_iou_bbox(box1: Tuple[int, int, int, int], box2: Tuple[int, int, int, int]) -> float:
    """Tính Intersection-over-Union (IoU) giữa 2 bounding box [x1, y1, x2, y2]."""
    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])

    inter_w = max(0, x2 - x1)
    inter_h = max(0, y2 - y1)
    inter_area = inter_w * inter_h

    area1 = max(0, box1[2] - box1[0]) * max(0, box1[3] - box1[1])
    area2 = max(0, box2[2] - box2[0]) * max(0, box2[3] - box2[1])
    union_area = area1 + area2 - inter_area

    if union_area <= 0:
        return 0.0
    return float(inter_area / union_area)


def run_tracking_benchmark(
    video_path: Optional[Path] = None,
    gt_csv_path: Optional[Path] = None,
    output_dir: Optional[Path] = None,
    max_frames: Optional[int] = None,
    iou_match_threshold: float = 0.40,
    verbose: bool = False,
) -> Dict[str, Any]:
    """
    Thực thi bài benchmark theo dõi phương tiện.
    """
    output_dir = Path(output_dir) if output_dir else config_test.RESULTS_TRACKING_DIR
    logger = ResultLogger(test_name="tracking", output_dir=output_dir)

    # 1. Xác định nguồn video kiểm thử
    target_video = None
    if video_path and Path(video_path).exists():
        target_video = Path(video_path)
    else:
        # Tìm trong datasets/tracking/videos/
        available_videos = list(config_test.TRACKING_VIDEOS_DIR.glob("*.mp4")) + \
                           list(config_test.TRACKING_VIDEOS_DIR.glob("*.avi"))
        if available_videos:
            target_video = available_videos[0]

    if not target_video or not target_video.exists():
        notes = [
            f"Không tìm thấy file video kiểm thử nào trong {config_test.TRACKING_VIDEOS_DIR}.",
            "Vui lòng đặt ít nhất một video demo (mp4/avi) vào thư mục trên hoặc truyền cờ --video <path>.",
        ]
        logger.save_summary_json(
            status="SKIPPED",
            total_samples=0,
            successful_samples=0,
            failed_samples=0,
            metrics={},
            notes=notes,
        )
        logger.print_console_summary("SKIPPED", {}, notes=notes)
        return {"status": "SKIPPED", "message": notes[0]}

    # 2. Kiểm tra xem có file ground-truth tracking annotation không
    gt_annotations: Dict[int, List[Dict[str, Any]]] = {}
    is_mode_b = False
    if gt_csv_path and Path(gt_csv_path).exists():
        is_valid, msg, rows = load_ground_truth_csv(
            Path(gt_csv_path),
            expected_headers=["frame_idx", "track_id", "x1", "y1", "x2", "y2"],
        )
        if is_valid:
            is_mode_b = True
            for r in rows:
                try:
                    f_idx = int(r["frame_idx"])
                    t_id = int(r["track_id"])
                    bbox = (int(r["x1"]), int(r["y1"]), int(r["x2"]), int(r["y2"]))
                    if f_idx not in gt_annotations:
                        gt_annotations[f_idx] = []
                    gt_annotations[f_idx].append({"track_id": t_id, "bbox": bbox})
                except Exception:
                    continue
            print(f"[Tracking Benchmark] Đã nạp Ground Truth Trajectory cho {len(gt_annotations)} frames (Mode B).")

    # 3. Khởi tạo VehicleTracker
    try:
        from core.vehicle_tracker import VehicleTracker
        model_path = config_test.prod_config.CAR_TRACKING_MODEL if config_test.prod_config else "models/best.pt"
        print(f"[Tracking Benchmark] Khởi tạo VehicleTracker (YOLO ONNX)...")
        tracker = VehicleTracker(
            model_path=str(model_path),
            conf_thresh=config_test.CAR_CONF_THRESHOLD,
            iou_thresh=config_test.CAR_IOU_THRESHOLD,
            track_score=config_test.TRACK_SCORE_THRESHOLD,
            max_missed=config_test.TRACK_MAX_MISSED,
        )
    except Exception as e:
        err_msg = f"Lỗi khởi tạo VehicleTracker: {e}"
        notes = [err_msg]
        logger.save_summary_json(
            status="FAILED",
            total_samples=0,
            successful_samples=0,
            failed_samples=0,
            metrics={},
            notes=notes,
        )
        logger.print_console_summary("FAILED", {}, notes=notes)
        return {"status": "FAILED", "error": err_msg}

    # 4. Mở luồng video
    cap = cv2.VideoCapture(str(target_video))
    if not cap.isOpened():
        err_msg = f"Không thể mở file video: {target_video}"
        notes = [err_msg]
        logger.save_summary_json(
            status="FAILED",
            total_samples=0,
            successful_samples=0,
            failed_samples=0,
            metrics={},
            notes=notes,
        )
        logger.print_console_summary("FAILED", {}, notes=notes)
        return {"status": "FAILED", "error": err_msg}

    frame_count_total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    video_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0

    print(f"[Tracking Benchmark] Chạy benchmark trên video: {target_video.name}")
    print(f"  • Tổng số frame: {frame_count_total} | FPS gốc: {video_fps:.1f}")
    print(f"  • Chế độ: {'Mode B (Accuracy with Ground Truth)' if is_mode_b else 'Mode A (Performance & ID Analysis)'}")

    frame_records: List[Dict[str, Any]] = []
    latencies_ms: List[float] = []
    all_assigned_track_ids: Set[int] = set()

    previous_active_ids: Set[int] = set()
    newly_created_tracks = 0
    lost_tracks = 0

    # Biến phục vụ tính ID switch và continuity trong Mode B
    gt_to_pred_mapping: Dict[int, int] = {}
    id_switches = 0
    trajectory_fragments: Dict[int, int] = {}  # Số phân mảnh cho mỗi GT ID
    gt_total_appearances: Dict[int, int] = {}
    gt_continuous_tracking: Dict[int, int] = {}

    frame_idx = 0
    t_start_all = time.perf_counter()

    while True:
        ret, frame = cap.read()
        if not ret or frame is None:
            break

        frame_idx += 1
        if max_frames and frame_idx > max_frames:
            break

        with BenchmarkTimer() as timer:
            tracks = tracker.track(frame)

        latencies_ms.append(timer.elapsed_ms)

        current_active_ids = set(tr.track_id for tr in tracks if tr.missed == 0)

        # Track tạo mới trong frame này
        new_in_frame = current_active_ids - previous_active_ids
        newly_created_tracks += len(new_in_frame)
        all_assigned_track_ids.update(current_active_ids)

        # Track bị mất trong frame này
        lost_in_frame = previous_active_ids - current_active_ids
        lost_tracks += len(lost_in_frame)

        previous_active_ids = current_active_ids

        # Ghi lại thông tin từng track trong frame
        for tr in tracks:
            bbox = tr.box if tr.missed == 0 else tr.predicted_box()
            frame_records.append({
                "frame_idx": frame_idx,
                "timestamp_sec": round(frame_idx / video_fps, 3),
                "track_id": tr.track_id,
                "x1": int(bbox[0]),
                "y1": int(bbox[1]),
                "x2": int(bbox[2]),
                "y2": int(bbox[3]),
                "conf": round(float(tr.conf), 2),
                "class_id": tr.class_id,
                "missed": tr.missed,
                "assigned_slot": getattr(tr, "assigned_slot", None),
                "frame_time_ms": round(timer.elapsed_ms, 2),
            })

        # Xử lý Mode B: Khớp với Ground Truth
        if is_mode_b and frame_idx in gt_annotations:
            gt_boxes = gt_annotations[frame_idx]
            for gt_item in gt_boxes:
                gt_id = gt_item["track_id"]
                gt_bbox = gt_item["bbox"]
                gt_total_appearances[gt_id] = gt_total_appearances.get(gt_id, 0) + 1

                # Tìm predicted track có IoU cao nhất
                best_pred_id = None
                best_iou = 0.0
                for tr in tracks:
                    pred_bbox = tr.box if tr.missed == 0 else tr.predicted_box()
                    overlap = calculate_iou_bbox(gt_bbox, pred_bbox)
                    if overlap > best_iou:
                        best_iou = overlap
                        best_pred_id = tr.track_id

                if best_iou >= iou_match_threshold and best_pred_id is not None:
                    # Kiểm tra ID switch
                    if gt_id in gt_to_pred_mapping:
                        if gt_to_pred_mapping[gt_id] != best_pred_id:
                            id_switches += 1
                            trajectory_fragments[gt_id] = trajectory_fragments.get(gt_id, 1) + 1
                            gt_to_pred_mapping[gt_id] = best_pred_id
                    else:
                        gt_to_pred_mapping[gt_id] = best_pred_id
                        trajectory_fragments[gt_id] = 1

                    gt_continuous_tracking[gt_id] = gt_continuous_tracking.get(gt_id, 0) + 1

        if verbose or frame_idx % 30 == 0:
            current_fps = 1000.0 / timer.elapsed_ms if timer.elapsed_ms > 0 else 0
            print(f"  [Frame {frame_idx}/{frame_count_total}] Tracks: {len(tracks):<2} | Frame Time: {timer.elapsed_ms:.1f}ms ({current_fps:.1f} FPS)")

    cap.release()
    total_elapsed_sec = time.perf_counter() - t_start_all
    avg_fps = round(frame_idx / total_elapsed_sec, 2) if total_elapsed_sec > 0 else 0.0

    # 5. Tổng hợp chỉ số
    timing_stats = calculate_latency_stats(latencies_ms)

    metrics: Dict[str, Any] = {
        "mode": "Mode B (Accuracy with Ground Truth)" if is_mode_b else "Mode A (Performance Test)",
        "video_filename": target_video.name,
        "total_frames_processed": frame_idx,
        "total_elapsed_time_sec": round(total_elapsed_sec, 2),
        "processing_fps": avg_fps,
        "total_detections_logged": len(frame_records),
        "total_unique_track_ids": len(all_assigned_track_ids),
        "newly_created_tracks": newly_created_tracks,
        "lost_tracks": lost_tracks,
        "timing": timing_stats,
    }

    if is_mode_b:
        total_gt_instances = sum(gt_total_appearances.values())
        total_tracked_instances = sum(gt_continuous_tracking.values())
        continuity_rate = round((total_tracked_instances / total_gt_instances) * 100.0, 2) if total_gt_instances > 0 else 0.0
        total_fragments = sum(trajectory_fragments.values())

        metrics["id_switch_count"] = id_switches
        metrics["tracking_fragmentation_count"] = total_fragments
        metrics["tracking_continuity_rate_pct"] = continuity_rate
    else:
        metrics["id_switch_count"] = None
        metrics["tracking_fragmentation_count"] = None
        metrics["tracking_continuity_rate_pct"] = None

    # 6. Lưu kết quả
    logger.save_detailed_csv(frame_records)

    notes = [
        f"Video kiểm nghiệm: {target_video.name}",
        f"Số frame đã phân tích: {frame_idx}",
        "Tracker sử dụng: LightweightTracker nguyên bản (IoU + Centroid Velocity).",
    ]
    if not is_mode_b:
        notes.append(
            "Chế độ Mode A: Chưa có file Ground Truth trajectory -> ID Switch, Fragmentation, Continuity Rate "
            "được đánh dấu là UNAVAILABLE (không tự tiện bịa số liệu)."
        )

    logger.save_summary_json(
        status="COMPLETED",
        total_samples=frame_idx,
        successful_samples=frame_idx,
        failed_samples=0,
        metrics=metrics,
        notes=notes,
    )

    console_metrics = {
        "Chế độ kiểm thử": metrics["mode"],
        "Video thực nghiệm": metrics["video_filename"],
        "Số khung hình xử lý": metrics["total_frames_processed"],
        "Tốc độ xử lý (FPS)": f"{metrics['processing_fps']} FPS",
        "Thời gian xử lý frame TB": f"{timing_stats['mean_ms']} ms",
        "Thời gian xử lý P95": f"{timing_stats['p95_ms']} ms",
        "Số Track ID đã cấp phát": metrics["total_unique_track_ids"],
        "Số Track mới tạo": metrics["newly_created_tracks"],
        "Số Track bị mất (Lost)": metrics["lost_tracks"],
        "Số lần đổi ID (ID Switch)": metrics["id_switch_count"] if is_mode_b else "UNAVAILABLE (Cần Ground Truth Trajectory)",
        "Độ liên tục (Continuity Rate)": f"{metrics['tracking_continuity_rate_pct']}%" if is_mode_b else "UNAVAILABLE",
    }
    logger.print_console_summary("COMPLETED", console_metrics, notes=notes)

    return {"status": "COMPLETED", "metrics": metrics}


def main():
    parser = argparse.ArgumentParser(description="Vehicle Tracking Benchmark (Raspberry Pi 5)")
    parser.add_argument("--video", type=str, default=None, help="Đường dẫn file video kiểm thử")
    parser.add_argument("--gt-csv", type=str, default=None, help="Đường dẫn file ground truth trajectory")
    parser.add_argument("--output-dir", type=str, default=None, help="Đường dẫn thư mục lưu kết quả")
    parser.add_argument("--max-frames", type=int, default=None, help="Giới hạn số frame cần test")
    parser.add_argument("--verbose", action="store_true", help="In chi tiết từng frame")
    args = parser.parse_args()

    run_tracking_benchmark(
        video_path=Path(args.video) if args.video else None,
        gt_csv_path=Path(args.gt_csv) if args.gt_csv else None,
        output_dir=Path(args.output_dir) if args.output_dir else None,
        max_frames=args.max_frames,
        verbose=args.verbose,
    )


if __name__ == "__main__":
    main()
