"""
Bài kiểm thử Benchmark: Web Dashboard & REST API Server (Flask / MJPEG / WebRTC).
File: benchmark_tools/tests/test_web_dashboard.py

Tái sử dụng: web/app.py (create_app, web_state) & web/webrtc.py
Endpoints cần kiểm thử:
- /api/system
- /api/parking
- /api/vehicle
- /api/status
- /api/sessions
- /video_feed/tracking (MJPEG Stream)
- /video_feed/gate (MJPEG Stream)
- /webrtc/offer (WebRTC SDP Signaling)

Chỉ số đo lường:
1. Thời gian phản hồi HTTP từng endpoint (mean, p95, min, max ms)
2. Thời gian phản hồi API trung bình và P95 (Average & P95 API Response Time)
3. Tỷ lệ lỗi HTTP (HTTP Error Rate %)
4. Tính khả dụng của API (API Availability %)
5. Trạng thái kết nối luồng MJPEG (MJPEG Connection Success)
6. Trạng thái kết nối WebRTC (WebRTC Connection Success)
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Dict, Any, List, Optional, Tuple

import numpy as np

# Đảm bảo đường dẫn gốc được nhận diện
ROOT_DIR = Path(__file__).resolve().parent.parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from benchmark_tools import config_test
from benchmark_tools.utils.metrics import calculate_latency_stats
from benchmark_tools.utils.result_logger import ResultLogger
from benchmark_tools.utils.test_helpers import BenchmarkTimer


def test_endpoint_with_client(
    client,
    endpoint: str,
    method: str = "GET",
    json_data: Optional[Dict[str, Any]] = None,
) -> Tuple[bool, int, float, Optional[str]]:
    """Gửi request qua Flask Test Client và đo thời gian đáp ứng."""
    with BenchmarkTimer() as timer:
        try:
            if method == "GET":
                response = client.get(endpoint)
            elif method == "POST":
                response = client.post(endpoint, json=json_data)
            else:
                return False, 0, 0.0, f"Unsupported method: {method}"

            status_code = response.status_code
            is_success = (200 <= status_code < 300)
            err = None if is_success else f"HTTP {status_code}"
        except Exception as e:
            status_code = 500
            is_success = False
            err = str(e)

    return is_success, status_code, timer.elapsed_ms, err


def test_mjpeg_stream_with_client(client, endpoint: str) -> Tuple[bool, float, str]:
    """Kiểm tra luồng video MJPEG: đọc thử một vài chunk và kiểm tra header JPEG."""
    with BenchmarkTimer() as timer:
        try:
            response = client.get(endpoint, buffered=False)
            if response.status_code != 200:
                return False, timer.elapsed_ms, f"HTTP {response.status_code}"

            # Đọc tối đa 2 chunks để xác nhận luồng đẩy dữ liệu ảnh
            chunks_read = 0
            has_jpeg = False
            for chunk in response.response:
                chunks_read += 1
                if b"--frame" in chunk or b"Content-Type: image/jpeg" in chunk or b"\xff\xd8" in chunk:
                    has_jpeg = True
                if chunks_read >= 2:
                    break

            if has_jpeg:
                return True, timer.elapsed_ms, "OK (Đã nhận frame JPEG)"
            else:
                return False, timer.elapsed_ms, "Không tìm thấy JPEG header trong stream"
        except Exception as e:
            return False, timer.elapsed_ms, f"Lỗi stream: {e}"


def test_webrtc_signaling(client) -> Tuple[bool, float, str]:
    """Kiểm tra endpoint /webrtc/offer với một SDP offer hợp lệ."""
    try:
        from aiortc import RTCPeerConnection
        import asyncio
    except ImportError:
        return False, 0.0, "aiortc chưa được cài đặt trong môi trường -> Bỏ qua test WebRTC."

    # Tạo offer SDP giả lập từ aiortc
    async def create_dummy_offer():
        pc = RTCPeerConnection()
        pc.addTransceiver("video", direction="recvonly")
        offer = await pc.createOffer()
        await pc.setLocalDescription(offer)
        sdp = pc.localDescription.sdp
        sdp_type = pc.localDescription.type
        await pc.close()
        return sdp, sdp_type

    try:
        loop = asyncio.new_event_loop()
        sdp, sdp_type = loop.run_until_complete(create_dummy_offer())
        loop.close()
    except Exception as e:
        return False, 0.0, f"Không thể tạo SDP offer test: {e}"

    # Gửi tới /webrtc/offer
    with BenchmarkTimer() as timer:
        try:
            res = client.post("/webrtc/offer?stream=tracking", json={"sdp": sdp, "type": sdp_type})
            if res.status_code == 200:
                data = res.get_json()
                if data and "sdp" in data and data.get("type") == "answer":
                    return True, timer.elapsed_ms, "OK (WebRTC Answer SDP nhận thành công)"
                else:
                    return False, timer.elapsed_ms, f"Phản hồi không hợp lệ: {data}"
            else:
                return False, timer.elapsed_ms, f"HTTP {res.status_code}: {res.data.decode('utf-8', errors='ignore')[:100]}"
        except Exception as e:
            return False, timer.elapsed_ms, f"Lỗi request: {e}"


def run_web_dashboard_benchmark(
    iterations: Optional[int] = None,
    output_dir: Optional[Path] = None,
    server_url: Optional[str] = None,
    verbose: bool = False,
) -> Dict[str, Any]:
    """
    Thực thi bài kiểm thử hiệu năng Web Dashboard và REST APIs.
    """
    output_dir = Path(output_dir) if output_dir else config_test.RESULTS_WEB_DIR
    logger = ResultLogger(test_name="web", output_dir=output_dir)
    num_iterations = iterations if iterations is not None else config_test.WEB_TEST_ITERATIONS

    print("\n[Web Benchmark] Khởi tạo môi trường kiểm thử Flask Web Dashboard...")

    # Khởi tạo App và cập nhật dữ liệu giả lập vào web_state để các endpoint có dữ liệu phản hồi
    try:
        from web.app import create_app, web_state
        app = create_app()
        app.testing = True
        client = app.test_client()

        # Nạp dữ liệu giả lập vào web_state
        mock_frame = np.zeros((480, 640, 3), dtype=np.uint8)
        web_state.update_frames(mock_frame, mock_frame)
        web_state.update_telemetry(
            fps=25.0,
            occupancy={
                "A1": {"occupied": True, "zone_id": "A"},
                "A2": {"occupied": False, "zone_id": "A"},
            },
            tracks=[{"track_id": 1, "conf": 0.85}],
            status_msg="BENCHMARK ACTIVE",
            status_color=(0, 255, 0),
            barrier_status="BARRIER: CLOSED",
            last_transaction="Benchmark in progress",
            active_cars_count=1,
            pending_sessions_count=0,
            recent_sessions=[{"id": 1, "plate": "29A12345"}],
        )
    except Exception as e:
        err_msg = f"Lỗi khởi tạo Flask App: {e}"
        notes = [err_msg]
        logger.save_summary_json("FAILED", 0, 0, 0, {}, notes=notes)
        logger.print_console_summary("FAILED", {}, notes=notes)
        return {"status": "FAILED", "error": err_msg}

    detailed_records: List[Dict[str, Any]] = []
    api_endpoints = [
        "/api/system",
        "/api/parking",
        "/api/vehicle",
        "/api/status",
        "/api/sessions",
    ]

    endpoint_latencies: Dict[str, List[float]] = {ep: [] for ep in api_endpoints}
    all_api_latencies: List[float] = []
    total_requests = 0
    success_requests = 0
    failed_requests = 0

    print(f"[Web Benchmark] Bắt đầu kiểm thử {len(api_endpoints)} REST Endpoints qua {num_iterations} chu kỳ...")

    for i in range(1, num_iterations + 1):
        for ep in api_endpoints:
            is_ok, code, lat_ms, err = test_endpoint_with_client(client, ep)
            total_requests += 1

            if is_ok:
                success_requests += 1
                endpoint_latencies[ep].append(lat_ms)
                all_api_latencies.append(lat_ms)
            else:
                failed_requests += 1

            detailed_records.append({
                "iteration": i,
                "endpoint": ep,
                "type": "REST_API",
                "status_code": code,
                "success": is_ok,
                "latency_ms": round(lat_ms, 3),
                "error": err or "OK",
            })

    # Kiểm tra Video Streams (MJPEG)
    print("[Web Benchmark] Kiểm tra luồng video MJPEG (/video_feed/tracking & /video_feed/gate)...")
    stream_endpoints = ["/video_feed/tracking", "/video_feed/gate"]
    stream_results = {}

    for s_ep in stream_endpoints:
        s_ok, s_lat, s_msg = test_mjpeg_stream_with_client(client, s_ep)
        stream_results[s_ep] = {"success": s_ok, "latency_ms": round(s_lat, 2), "status": s_msg}
        detailed_records.append({
            "iteration": 1,
            "endpoint": s_ep,
            "type": "MJPEG_STREAM",
            "status_code": 200 if s_ok else 500,
            "success": s_ok,
            "latency_ms": round(s_lat, 3),
            "error": s_msg,
        })

    # Kiểm tra WebRTC Offer
    print("[Web Benchmark] Kiểm tra WebRTC Signaling (/webrtc/offer)...")
    webrtc_ok, webrtc_lat, webrtc_msg = test_webrtc_signaling(client)
    stream_results["/webrtc/offer"] = {
        "success": webrtc_ok,
        "latency_ms": round(webrtc_lat, 2),
        "status": webrtc_msg,
    }
    detailed_records.append({
        "iteration": 1,
        "endpoint": "/webrtc/offer",
        "type": "WEBRTC_SIGNALING",
        "status_code": 200 if webrtc_ok else 500,
        "success": webrtc_ok,
        "latency_ms": round(webrtc_lat, 3),
        "error": webrtc_msg,
    })

    # Tính toán Metrics
    api_timing_summary = calculate_latency_stats(all_api_latencies)
    per_endpoint_stats = {ep: calculate_latency_stats(lats) for ep, lats in endpoint_latencies.items()}

    availability_pct = round((success_requests / total_requests) * 100.0, 2) if total_requests > 0 else 0.0
    error_rate_pct = round((failed_requests / total_requests) * 100.0, 2) if total_requests > 0 else 0.0

    metrics = {
        "total_requests": total_requests,
        "successful_requests": success_requests,
        "failed_requests": failed_requests,
        "api_availability_pct": availability_pct,
        "http_error_rate_pct": error_rate_pct,
        "average_api_response_time_ms": api_timing_summary["mean_ms"],
        "p95_api_response_time_ms": api_timing_summary["p95_ms"],
        "api_timing_overall": api_timing_summary,
        "endpoints_timing": per_endpoint_stats,
        "video_streams": stream_results,
    }

    # Lưu kết quả
    logger.save_detailed_csv(detailed_records)

    notes = [
        f"Số lượng requests kiểm thử REST APIs: {total_requests}",
        "Sử dụng Flask In-Memory Test Client để đo chính xác thời gian xử lý nội tại của server, loại trừ độ trễ mạng ngoại vi.",
        f"MJPEG Streams: {'HOẠT ĐỘNG TỐT' if all(r['success'] for r in stream_results.values() if 'video_feed' in r.get('status', '')) else 'KIỂM TRA LẠI'}",
        f"WebRTC Signaling: {webrtc_msg}",
    ]

    logger.save_summary_json(
        status="COMPLETED",
        total_samples=total_requests + len(stream_endpoints) + 1,
        successful_samples=success_requests + (1 if webrtc_ok else 0) + sum(1 for s in stream_results.values() if s["success"]),
        failed_samples=failed_requests + (0 if webrtc_ok else 1),
        metrics=metrics,
        notes=notes,
    )

    console_metrics = {
        "Tính khả dụng API (Availability)": f"{availability_pct}%",
        "Tỷ lệ lỗi HTTP": f"{error_rate_pct}%",
        "Thời gian phản hồi API trung bình": f"{api_timing_summary['mean_ms']} ms",
        "Thời gian phản hồi API P95": f"{api_timing_summary['p95_ms']} ms",
        "Độ trễ theo từng Endpoint": {
            ep: f"{stats['mean_ms']} ms (P95: {stats['p95_ms']} ms)"
            for ep, stats in per_endpoint_stats.items()
        },
        "MJPEG Tracking Stream": "KẾT NỐI THÀNH CÔNG" if stream_results["/video_feed/tracking"]["success"] else "LỖI",
        "MJPEG Gate Stream": "KẾT NỐI THÀNH CÔNG" if stream_results["/video_feed/gate"]["success"] else "LỖI",
        "WebRTC Signaling (/webrtc/offer)": "HOẠT ĐỘNG" if webrtc_ok else webrtc_msg,
    }
    logger.print_console_summary("COMPLETED", console_metrics, notes=notes)

    return {"status": "COMPLETED", "metrics": metrics}


def main():
    parser = argparse.ArgumentParser(description="Web Dashboard & API Benchmark (Flask / WebRTC)")
    parser.add_argument("--iterations", type=int, default=None, help="Số chu kỳ gửi request (mặc định 20)")
    parser.add_argument("--output-dir", type=str, default=None, help="Đường dẫn thư mục lưu kết quả")
    parser.add_argument("--server-url", type=str, default=None, help="Địa chỉ server nếu test trực tiếp qua mạng")
    parser.add_argument("--verbose", action="store_true", help="In chi tiết từng request")
    args = parser.parse_args()

    run_web_dashboard_benchmark(
        iterations=args.iterations,
        output_dir=Path(args.output_dir) if args.output_dir else None,
        server_url=args.server_url,
        verbose=args.verbose,
    )


if __name__ == "__main__":
    main()
