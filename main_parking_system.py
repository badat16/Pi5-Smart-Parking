"""
=============================================================================
Smart Parking Management & Verification System (Raspberry Pi 5 Edition)
Dual-Window Multi-Camera Architecture:
  - Window 1 (Camera 0): Real-Time Vehicle Tracking & Slot Occupancy (30 FPS)
  - Window 2 (Camera 1): Entry/Exit Gate Camera & Face Query (Throttled 10 FPS)
=============================================================================
"""

import argparse
import os
import signal
import sys
import threading
import time
import warnings
from datetime import datetime
from typing import Optional, Tuple, List, Dict, Any

# Suppress PyTorch and InsightFace deprecation warnings
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)

import cv2
import numpy as np

import config
from database import ParkingDatabase, normalize_plate, save_snapshot_image
from core.camera_stream import CameraStream
from core.face_engine import FaceEngine
from core.plate_engine import PlateEngine
from core.vehicle_tracker import VehicleTracker
from core.barrier_controller import BarrierController
from web.app import web_state, start_web_server_thread


def _parse_camera_source(val: str):
    """Parse CLI camera argument as integer index if numeric, else device path/URL string."""
    s = str(val).strip()
    return int(s) if s.isdigit() else s


def _format_camera_source(src: Any) -> str:
    """Format camera source nicely for logs (supports both int index and /dev/v4l/... paths)."""
    if isinstance(src, int):
        return f"/dev/video{src}"
    return str(src)


def verify_checkout_credentials(
    db: ParkingDatabase,
    plate_str: Optional[str],
    exit_emb: Optional[np.ndarray],
    face_threshold: Optional[float] = None,
) -> Dict[str, Any]:
    """
    Verify BOTH license plate and driver face before allowing check-out.
    Requires a valid detected plate that matches an active session AND a matching face.
    """
    threshold = float(face_threshold if face_threshold is not None else config.FACE_MATCH_THRESHOLD)
    clean_plate = normalize_plate(plate_str)

    if not clean_plate or clean_plate == "UNKNOWN":
        return {
            "allowed": False,
            "reason": "no_plate",
            "status_msg": "CHECK-OUT FAIL: KHONG NHAN DIEN DUOC BIEN SO XE! VUI LONG KIEM TRA LAI [O]",
            "barrier_status": "BARRIER: LOCKED (NO PLATE)",
            "tx_info": "ALERT: Tu choi ra bai (Khong co bien so)",
            "session": None,
            "sim_score": 0.0,
        }

    session = db.find_active_by_plate(clean_plate)
    if session is None:
        face_sess = db.find_best_face_active(exit_emb) if exit_emb is not None else None
        if face_sess is not None and face_sess.get("score", 0.0) >= threshold:
            status_msg = (
                f"CANH BAO: SAI BIEN SO! Tai xe khop #{face_sess['id']} ({face_sess['plate']}) "
                f"nhung bien so la [{plate_str}]"
            )
            tx_info = f"ALERT: #{face_sess['id']} Sai bien so ({plate_str} != {face_sess['plate']})"
        else:
            status_msg = f"CHECK-OUT FAIL: Bien so [{plate_str}] khong ton tai trong bai!"
            tx_info = f"ALERT: Khong tim thay phien cho bien so {plate_str}"

        return {
            "allowed": False,
            "reason": "plate_not_found",
            "status_msg": status_msg,
            "barrier_status": "BARRIER: LOCKED (WRONG PLATE)",
            "tx_info": tx_info,
            "session": None,
            "sim_score": 0.0,
        }

    saved_plate = session["plate"]
    saved_clean = normalize_plate(saved_plate)
    plate_match = bool(saved_clean and saved_clean != "UNKNOWN" and saved_clean == clean_plate)
    if not plate_match:
        return {
            "allowed": False,
            "reason": "plate_mismatch",
            "status_msg": f"CANH BAO: BIEN SO KHONG KHOP! Quet [{plate_str}] != [{saved_plate}]",
            "barrier_status": "BARRIER: LOCKED (WRONG PLATE)",
            "tx_info": f"ALERT: #{session['id']} Sai bien so ({plate_str} != {saved_plate})",
            "session": session,
            "sim_score": 0.0,
        }

    saved_emb = session.get("embedding")
    sim_score = 0.0
    face_match = False

    if saved_emb is not None:
        if exit_emb is None:
            return {
                "allowed": False,
                "reason": "no_face",
                "status_msg": f"CHECK-OUT FAIL: Bien so [{saved_plate}] dung nhung CHUA NHAN DIEN DUOC KHUON MAT!",
                "barrier_status": "BARRIER: LOCKED (NO FACE)",
                "tx_info": f"ALERT: #{session['id']} {saved_plate} | Thieu khuon mat",
                "session": session,
                "sim_score": 0.0,
            }
        sim_score = db.compare_embeddings(saved_emb, exit_emb)
        face_match = sim_score >= threshold
    else:
        face_match = True
        sim_score = 1.0

    if not face_match:
        return {
            "allowed": False,
            "reason": "face_mismatch",
            "status_msg": f"CANH BAO: SAI KHUON MAT! Bien so [{saved_plate}] dung nhung Sim={sim_score:.2f} (< {threshold})",
            "barrier_status": "BARRIER: LOCKED (ALERT)",
            "tx_info": f"ALERT: #{session['id']} Plate {saved_plate} | Face mismatch ({sim_score:.2f})",
            "session": session,
            "sim_score": sim_score,
        }

    return {
        "allowed": True,
        "reason": "verified",
        "session": session,
        "sim_score": sim_score,
        "plate_match": True,
        "face_match": True,
    }


class DualCameraSmartParking:

    def __init__(self, cam_tracking_src=None, cam_gate_src=None, headless: bool = False):
        self.headless = headless or not config.ENABLE_GUI

        print("\n=======================================================================")
        print("  SMART PARKING SYSTEM - DUAL CAMERA & TWO WINDOW MODE (Raspberry Pi 5) ")
        print("=======================================================================")

        # 1. Initialize Database
        print("[Init] Loading Database...")
        self.db = ParkingDatabase(config.DB_PATH)

        # 2. Initialize Vehicle Tracker for Camera 0 (Overhead Tracking)
        print("[Init] Initializing Vehicle Tracker (YOLO ONNX)...")
        self.tracker = VehicleTracker(
            model_path=str(config.CAR_TRACKING_MODEL),
            conf_thresh=config.CAR_CONF_THRESHOLD,
            iou_thresh=config.CAR_IOU_THRESHOLD,
            track_score=config.TRACK_SCORE_THRESHOLD,
            max_missed=config.TRACK_MAX_MISSED,
            imgsz=config.CAR_TRACKING_IMGSIZE,
        )

        # 3. Initialize Face Engine & Plate Engine for Camera 1 (Gate)
        print("[Init] Initializing Face Engine (InsightFace buffalo_sc)...")
        self.face_engine = FaceEngine(
            model_name=config.FACE_MODEL_NAME,
            det_thresh=config.FACE_DET_THRESHOLD,
            det_size=config.FACE_DET_SIZE,
            min_face_size=config.FACE_MIN_SIZE,
            num_threads=config.ONNX_NUM_THREADS,
        )

        print("[Init] Initializing Plate Engine (YOLOv5 LP)...")
        self.plate_engine = PlateEngine(
            detector_path=str(config.PLATE_DETECTOR_MODEL),
            ocr_path=str(config.PLATE_OCR_MODEL),
            yolov5_dir=str(config.YOLOV5_DIR),
            det_conf=config.PLATE_DET_CONF,
            ocr_conf=config.PLATE_OCR_CONF,
            img_size=config.PLATE_IMG_SIZE,
            device="cpu",
        )

        # 4. Initialize Camera 0 (Tracking Camera - Full 30 FPS)
        track_src = cam_tracking_src if cam_tracking_src is not None else getattr(config, "TRACKING_CAMERA_SOURCE", 0)
        track_fps = getattr(config, "TRACKING_CAMERA_FPS", 30)
        print(f"[Init] Starting Tracking Camera (Camera {track_src} at {track_fps} FPS)...")
        self.cam_tracking = CameraStream(
            source=track_src,
            width=config.CAMERA_WIDTH,
            height=config.CAMERA_HEIGHT,
            fps=track_fps,
            use_picamera2=config.USE_PICAMERA2,
        )

        # 5. Initialize Camera 1 (Gate Camera - Throttled 10 FPS)
        gate_src = cam_gate_src if cam_gate_src is not None else getattr(config, "GATE_CAMERA_SOURCE", 1)
        gate_fps = getattr(config, "GATE_CAMERA_FPS", 10)
        print(f"[Init] Starting Gate Camera (Camera {gate_src} at {gate_fps} FPS)...")
        self.cam_gate = CameraStream(
            source=gate_src,
            width=config.CAMERA_WIDTH,
            height=config.CAMERA_HEIGHT,
            fps=gate_fps,
            use_picamera2=False,
        )

        # Fallback if Gate Camera is not plugged in
        if not self.cam_gate.is_opened():
            print(f"[Warning] Gate Camera ({gate_src}) not found. Falling back to Tracking Camera for Gate view.")
            self.cam_gate = self.cam_tracking

        cam0_src = getattr(self.cam_tracking, "actual_source", track_src)
        cam1_src = getattr(self.cam_gate, "actual_source", gate_src)
        print(f"[Init] Tracking Camera running on {_format_camera_source(cam0_src)}")
        print(f"[Init] Gate Camera running on {_format_camera_source(cam1_src)}")

        if cam0_src == cam1_src:
            print(f"\n[INFO] Both windows are currently sharing camera device {_format_camera_source(cam0_src)}.")
            print("  To use 2 separate physical webcams, pass your second webcam index or /dev/v4l/by-id path:")
            print("  Example: python3 main_parking_system.py --cam-tracking 2 --cam-gate 0\n")

        # System Status state
        self.last_status_msg = "SYSTEM READY - DUAL CAMERA ACTIVE"
        self.last_status_color = (0, 255, 0)
        self.last_transaction_info = "No recent transactions"
        self.barrier_status = "BARRIER: CLOSED"
        self.last_gate_result_overlay = None

        # Tracking Session binding state & slot-based auto-restore pool (survives restarts & occlusions)
        self.pending_sessions: List[Dict[str, Any]] = []
        self.track_session_map: Dict[int, Dict[str, Any]] = {}
        self.slot_restore_pool: Dict[str, Dict[str, Any]] = {}
        self.current_occupancy: Dict[str, Dict[str, Any]] = {}
        self._load_restore_slot_sessions()

        # Gate window FPS rate limiter (10 FPS) & async gate processing
        self.last_gate_frame_time = 0.0
        self.cached_gate_display = None
        self._is_processing_gate = False
        self._gate_lock = threading.Lock()
        self._shutdown_requested = False
        self._face_lock = threading.Lock()
        self._session_lock = threading.RLock()

        # In-memory DB read cache to avoid 30-60 SQLite queries/sec on main tracking loop
        self._cached_active_count: int = self.db.active_count()
        self._cached_recent_sessions: List[Dict[str, Any]] = self.db.get_recent_sessions(limit=10)
        self._last_db_cache_refresh: float = time.time()
        self._db_cache_dirty: bool = False

        # Unified Single-Window GUI & Collapsible Sidebar state
        self.main_window_name = "Smart Parking System (Raspberry Pi 5)"
        self.active_view = "gate"  # Default to Gate Camera on startup ("gate" or "tracking")
        self.sidebar_open = False
        self.is_fullscreen = bool(getattr(config, "ENABLE_FULLSCREEN", True))
        self._ui_pending_action: Optional[str] = None
        self._ui_buttons: List[Tuple[Tuple[int, int, int, int], str]] = []
        self.gate_result_type: Optional[str] = None  # "success" | "error" | None
        self.gate_result_title: str = ""
        self.gate_result_detail: str = ""
        self.gate_result_until: float = 0.0

        # 6. Initialize Hardware Barrier & Buttons (Raspberry Pi 5 GPIO)
        print("[Init] Initializing Hardware Barrier Controller (SG90 Servos & Buttons)...")
        self.barrier_controller = BarrierController(action_callback=self._on_hardware_action)

        # 7. Initialize Web Dashboard Server (Flask Daemon Thread)
        self.enable_web = getattr(config, "ENABLE_WEB_SERVER", True)
        if self.enable_web:
            web_state.register_services(
                db=self.db,
                face_engine=self.face_engine,
                slot_lookup_fn=self.get_slot_for_session,
                delete_vehicle_fn=self.delete_vehicle_data,
                update_plate_fn=self.update_vehicle_plate,
                manual_approve_exit_fn=self.manual_approve_exit,
                shutdown_fn=lambda: self.request_shutdown("Web Admin"),
                face_lock=self._face_lock,
            )
            web_host = getattr(config, "WEB_HOST", "0.0.0.0")
            web_port = getattr(config, "WEB_PORT", 5000)
            use_https = getattr(config, "WEB_ENABLE_HTTPS", False)
            scheme = "https" if use_https else "http"
            print(f"[Init] Starting Flask Web Dashboard Server on {scheme}://{web_host}:{web_port}...")
            self.web_thread = start_web_server_thread(host=web_host, port=web_port, use_https=use_https)

    def _load_restore_slot_sessions(self) -> None:
        """Load active SQLite sessions with saved slot_id so restarted tracks auto-restore their plates."""
        self.slot_restore_pool.clear()
        try:
            active_rows = self.db.get_active_sessions_with_slots()
        except Exception as e:
            print(f"[Init Warning] Could not load active slot sessions for restore: {e}")
            return

        for row in active_rows:
            s_id = str(row.get("slot_id") or "").strip().upper()
            if s_id and s_id not in self.slot_restore_pool:
                self.slot_restore_pool[s_id] = {
                    "id": int(row["id"]),
                    "plate": str(row.get("plate") or ""),
                    "slot_id": s_id,
                    "time_in": str(row.get("time_in") or ""),
                }

        if self.slot_restore_pool:
            summary = {k: v["plate"] for k, v in self.slot_restore_pool.items()}
            print(f"[Init] Ready to auto-restore {len(self.slot_restore_pool)} parked vehicle(s) by slot: {summary}")

    def _remove_from_restore_pool(self, session_id: int) -> None:
        """Remove any slot_restore_pool entry belonging to session_id."""
        stale_slots = [
            s_id for s_id, info in list(self.slot_restore_pool.items())
            if info.get("id") == int(session_id)
        ]
        for s_id in stale_slots:
            del self.slot_restore_pool[s_id]

    def _refresh_db_cache(self, force: bool = False) -> None:
        """Refresh cached active count and recent sessions only on changes or every 2 seconds."""
        now = time.time()
        if not force and not self._db_cache_dirty and (now - self._last_db_cache_refresh) < 2.0:
            return
        self._cached_active_count = self.db.active_count()
        self._cached_recent_sessions = self.db.get_recent_sessions(limit=10)
        self._last_db_cache_refresh = now
        self._db_cache_dirty = False

    def _spawn_gate_worker(self, label: str, target_fn, frame: np.ndarray) -> None:
        """Run Check-in / Check-out / Find-Car asynchronously so tracking & UI never freeze."""
        with self._gate_lock:
            if self._is_processing_gate:
                print(f"\n[{label}] Hệ thống đang bận xử lý cổng, vui lòng đợi...")
                return
            self._is_processing_gate = True

        frame_copy = frame.copy()

        def _worker() -> None:
            try:
                target_fn(frame_copy, _already_locked=True)
            except Exception as e:
                print(f"[{label} Worker Error] {e}")
            finally:
                with self._gate_lock:
                    self._is_processing_gate = False

        threading.Thread(target=_worker, daemon=True, name=f"GateWorker-{label}").start()

    def _run_face_and_plate_parallel(self, gate_frame: np.ndarray) -> Tuple[Dict[str, Any], List[Any]]:
        """Collect 5 gate frames + vote ALPR while running InsightFace concurrently on another core."""
        face_result: Dict[str, Any] = {"faces": []}

        def _analyze_face() -> None:
            try:
                with self._face_lock:
                    face_result["faces"] = self.face_engine.analyze(gate_frame)
            except Exception as e:
                print(f"[FaceEngine Error] {e}")

        face_thread = threading.Thread(target=_analyze_face, daemon=True, name="GateFaceAnalyze")
        face_thread.start()

        frames = self._collect_gate_frames(gate_frame)
        vote_res = self.plate_engine.vote_plates_across_frames(frames)
        face_thread.join()
        return vote_res, face_result["faces"]

    def set_gate_result(self, result_type: str, title: str, detail: str, duration: float = 5.0) -> None:
        """Record latest Check-in/Check-out result banner for Gate Camera view."""
        self.gate_result_type = result_type
        self.gate_result_title = title
        self.gate_result_detail = detail
        self.gate_result_until = time.time() + max(1.0, float(duration))

    def _on_mouse_event(self, event: int, x: int, y: int, _flags: int, _param: Any) -> None:
        """Handle mouse clicks on unified window top bar & collapsible sidebar."""
        if event != cv2.EVENT_LBUTTONDOWN:
            return

        for (x1, y1, x2, y2), action in list(self._ui_buttons):
            if x1 <= x <= x2 and y1 <= y <= y2:
                if action == "toggle_sidebar":
                    self.sidebar_open = not self.sidebar_open
                elif action == "close_sidebar":
                    self.sidebar_open = False
                elif action == "view_tracking":
                    self.active_view = "tracking"
                    self.sidebar_open = False
                elif action == "view_gate":
                    self.active_view = "gate"
                    self.sidebar_open = False
                elif action in ("open_entry_barrier", "open_exit_barrier", "close_barriers", "swap_cameras"):
                    self._ui_pending_action = action
                    self.sidebar_open = False
                return

        # Clicking outside open sidebar closes it
        if self.sidebar_open and x > 225:
            self.sidebar_open = False

    def render_unified_window(self, display_tracking: np.ndarray, display_gate: np.ndarray) -> np.ndarray:
        """Compose a single main window with top bar, collapsible sidebar, and dedicated bottom status panel."""
        active_frame = display_tracking if self.active_view == "tracking" else display_gate
        h, w = active_frame.shape[:2]
        bar_h = 38
        footer_h = 76

        canvas = np.zeros((h + bar_h + footer_h, w, 3), dtype=np.uint8)
        canvas[bar_h : bar_h + h, :] = active_frame

        # Top App Bar
        cv2.rectangle(canvas, (0, 0), (w, bar_h), (24, 28, 38), -1)
        cv2.line(canvas, (0, bar_h - 1), (w, bar_h - 1), (70, 80, 100), 1)

        buttons: List[Tuple[Tuple[int, int, int, int], str]] = []

        # Sidebar Toggle Button [= MENU]
        menu_box = (8, 5, 102, 33)
        menu_bg = (180, 110, 30) if self.sidebar_open else (50, 62, 85)
        cv2.rectangle(canvas, (menu_box[0], menu_box[1]), (menu_box[2], menu_box[3]), menu_bg, -1)
        cv2.rectangle(canvas, (menu_box[0], menu_box[1]), (menu_box[2], menu_box[3]), (130, 160, 210), 1)
        cv2.putText(canvas, "= MENU", (18, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (255, 255, 255), 1, cv2.LINE_AA)
        buttons.append((menu_box, "toggle_sidebar"))

        # Quick Camera Switch Tabs in Top Bar (Gate first since Gate is default)
        tab_gate = (114, 5, 254, 33)
        tab_track = (262, 5, 392, 33)

        gate_bg = (160, 100, 20) if self.active_view == "gate" else (38, 44, 58)
        track_bg = (160, 100, 20) if self.active_view == "tracking" else (38, 44, 58)
        cv2.rectangle(canvas, (tab_gate[0], tab_gate[1]), (tab_gate[2], tab_gate[3]), gate_bg, -1)
        cv2.rectangle(canvas, (tab_track[0], tab_track[1]), (tab_track[2], tab_track[3]), track_bg, -1)
        cv2.putText(canvas, "CAM CONG (GATE)", (122, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.putText(canvas, "CAM TRACKING", (272, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (255, 255, 255), 1, cv2.LINE_AA)
        buttons.append((tab_gate, "view_gate"))
        buttons.append((tab_track, "view_tracking"))

        # Active check-in/out result state (returns to gray idle state after timeout)
        has_active_result = self.gate_result_type in ("success", "error") and time.time() < self.gate_result_until

        # Compact Gate Status Pill on right side of Top Bar
        if has_active_result and self.gate_result_type == "success":
            pill_bg = (30, 130, 50)
            pill_txt = "GATE: THANH CONG"
        elif has_active_result and self.gate_result_type == "error":
            pill_bg = (30, 35, 175)
            pill_txt = "GATE: THU LAI"
        else:
            pill_bg = (62, 66, 74)
            pill_txt = "GATE: CHO QUET"
        cv2.rectangle(canvas, (w - 175, 6), (w - 8, 32), pill_bg, -1)
        cv2.putText(canvas, pill_txt, (w - 165, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (255, 255, 255), 1, cv2.LINE_AA)

        # Dedicated Bottom Status Panel (Gray = Idle, Green = Success, Red = Error)
        fy1 = bar_h + h
        fy2 = fy1 + footer_h
        if has_active_result and self.gate_result_type == "success":
            panel_bg = (30, 140, 50)
            panel_border = (120, 255, 140)
            panel_title = self.gate_result_title or "CHECK-IN / CHECK-OUT THANH CONG"
            panel_detail = self.gate_result_detail or "Xac thuc hop le, moi xe di qua cong"
        elif has_active_result and self.gate_result_type == "error":
            panel_bg = (30, 35, 190)
            panel_border = (125, 135, 255)
            panel_title = "VUI LONG THU LAI"
            panel_detail = f"Loi: {self.gate_result_detail}" if self.gate_result_detail else "Xac thuc khong thanh cong"
        else:
            panel_bg = (62, 66, 74)
            panel_border = (135, 142, 155)
            panel_title = "MOI BAN CHECK-IN / CHECK-OUT"
            panel_detail = "Nhan nut Vao [I] hoac Ra [O] de xac thuc bien so va khuon mat"

        cv2.rectangle(canvas, (0, fy1), (w, fy2), (16, 19, 26), -1)
        cv2.rectangle(canvas, (10, fy1 + 6), (w - 10, fy2 - 6), panel_bg, -1)
        cv2.rectangle(canvas, (10, fy1 + 6), (w - 10, fy2 - 6), panel_border, 2)

        # Center-aligned large title + detail line
        (tw, _), _ = cv2.getTextSize(panel_title, cv2.FONT_HERSHEY_SIMPLEX, 0.72, 2)
        tx = max(20, (w - tw) // 2)
        cv2.putText(canvas, panel_title, (tx, fy1 + 34), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (255, 255, 255), 2, cv2.LINE_AA)

        detail_short = panel_detail[:74]
        (dw, _), _ = cv2.getTextSize(detail_short, cv2.FONT_HERSHEY_SIMPLEX, 0.48, 1)
        dx = max(20, (w - dw) // 2)
        cv2.putText(canvas, detail_short, (dx, fy1 + 58), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (240, 240, 240), 1, cv2.LINE_AA)

        # Collapsible Sidebar Drawer Overlay
        if self.sidebar_open:
            sb_w = 220
            overlay = canvas.copy()
            cv2.rectangle(overlay, (0, bar_h), (sb_w, h + bar_h), (16, 20, 30), -1)
            cv2.addWeighted(overlay, 0.90, canvas, 0.10, 0, canvas)
            cv2.line(canvas, (sb_w, bar_h), (sb_w, h + bar_h), (100, 130, 175), 2)

            cv2.putText(canvas, "CHON CHE DO XEM", (14, bar_h + 26), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (0, 220, 255), 1, cv2.LINE_AA)

            sidebar_items = [
                ("1. Cam Cong (Check-in/out)", "view_gate", self.active_view == "gate"),
                ("2. Cam Tracking (Bai do)", "view_tracking", self.active_view == "tracking"),
                ("Mo Barrier Vao [1]", "open_entry_barrier", False),
                ("Mo Barrier Ra [2]", "open_exit_barrier", False),
                ("Dong Barrier [C]", "close_barriers", False),
                ("Doi 2 Camera [W]", "swap_cameras", False),
                ("Dong Sidebar [M]", "close_sidebar", False),
            ]
            y_cursor = bar_h + 40
            for label, act, is_active in sidebar_items:
                box = (12, y_cursor, sb_w - 12, y_cursor + 34)
                bg = (175, 105, 25) if is_active else (38, 46, 62)
                border = (0, 220, 255) if is_active else (80, 95, 120)
                cv2.rectangle(canvas, (box[0], box[1]), (box[2], box[3]), bg, -1)
                cv2.rectangle(canvas, (box[0], box[1]), (box[2], box[3]), border, 1)
                cv2.putText(canvas, label, (box[0] + 10, box[1] + 22), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (255, 255, 255), 1, cv2.LINE_AA)
                buttons.append((box, act))
                y_cursor += 42

        self._ui_buttons = buttons
        return canvas

    def _on_hardware_action(self, action: str) -> None:
        """Forward physical button press actions into web_state queue."""
        web_state.push_action(action)

    def get_slot_for_session(self, session_id: int) -> Dict[str, Any]:
        """Look up the current parking slot and zone assigned to an active session (with DB fallback)."""
        for tr_id, sess_info in list(self.track_session_map.items()):
            if sess_info.get("id") == session_id:
                for s_id, s_info in list(self.current_occupancy.items()):
                    if s_info.get("vehicle_id") == tr_id:
                        zone_id = s_info.get("zone_id", "")
                        return {
                            "slot_id": s_id,
                            "zone_id": zone_id,
                            "slot_display": f"O DO {s_id} (Khu {zone_id})",
                            "track_id": tr_id,
                        }
                break

        # Fallback to persisted slot_id in SQLite (survives Raspberry Pi restarts)
        db_sess = self.db.get_session_by_id(int(session_id))
        if db_sess and db_sess.get("slot_id"):
            saved_slot = str(db_sess["slot_id"]).strip().upper()
            zone_id = saved_slot[0] if saved_slot else ""
            return {
                "slot_id": saved_slot,
                "zone_id": zone_id,
                "slot_display": f"O DO {saved_slot} (Khu {zone_id})",
                "track_id": None,
            }

        return {
            "slot_id": None,
            "zone_id": None,
            "slot_display": "DANG DI CHUYEN / CHUA VAO O",
            "track_id": None,
        }

    def delete_vehicle_data(
        self,
        session_id: Optional[int] = None,
        track_id: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Remove a parked vehicle's session from DB and clear its live track/pending bindings."""
        deleted_db = False
        removed_tracks: List[int] = []
        removed_pending = 0

        with self._session_lock:
            if session_id is None and track_id is not None and track_id in self.track_session_map:
                session_id = self.track_session_map[track_id].get("id")

            if session_id is not None:
                deleted_db = self.db.delete_session(int(session_id))
                before_len = len(self.pending_sessions)
                self.pending_sessions = [
                    s for s in self.pending_sessions if s.get("id") != int(session_id)
                ]
                removed_pending = before_len - len(self.pending_sessions)

                keys_to_remove = [
                    k for k, v in list(self.track_session_map.items())
                    if v.get("id") == int(session_id)
                ]
                for k in keys_to_remove:
                    del self.track_session_map[k]
                    removed_tracks.append(k)
                self._remove_from_restore_pool(int(session_id))

            if track_id is not None and track_id in self.track_session_map:
                del self.track_session_map[track_id]
                if track_id not in removed_tracks:
                    removed_tracks.append(track_id)

            # Remove active tracker object if deleting by track_id so slot clears immediately
            if track_id is not None and hasattr(self.tracker, "tracker") and hasattr(self.tracker.tracker, "tracks"):
                self.tracker.tracker.tracks = [
                    t for t in self.tracker.tracker.tracks if t.track_id != int(track_id)
                ]

            self._db_cache_dirty = True
            if self.enable_web:
                self._refresh_db_cache(force=True)
                with web_state._lock:
                    web_state.recent_sessions = self._cached_recent_sessions
                    web_state.active_cars_count = self._cached_active_count
                    web_state.pending_sessions_count = len(self.pending_sessions)

        return {
            "deleted": deleted_db or bool(removed_tracks) or removed_pending > 0,
            "session_id": session_id,
            "deleted_db": deleted_db,
            "removed_tracks": removed_tracks,
            "removed_pending": removed_pending,
        }

    def update_vehicle_plate(self, session_id: int, new_plate: str) -> Dict[str, Any]:
        """Update a session's license plate in DB and sync active tracks/slots/web_state."""
        with self._session_lock:
            result = self.db.update_plate(int(session_id), new_plate)
            updated_plate = result["plate"]

            for sess in self.pending_sessions:
                if sess.get("id") == int(session_id):
                    sess["plate"] = updated_plate

            for sess in self.track_session_map.values():
                if sess.get("id") == int(session_id):
                    sess["plate"] = updated_plate

            for sess in self.slot_restore_pool.values():
                if sess.get("id") == int(session_id):
                    sess["plate"] = updated_plate

            for s_info in self.current_occupancy.values():
                if s_info.get("session_id") == int(session_id):
                    s_info["plate"] = updated_plate

            self._db_cache_dirty = True
            if self.enable_web:
                self._refresh_db_cache(force=True)
                with web_state._lock:
                    web_state.recent_sessions = self._cached_recent_sessions

            print(f"[ADMIN EDIT] Phien #{session_id}: Da sua bien so '{result['old_plate']}' -> '{updated_plate}'")
            return result

    def manual_approve_exit(self, session_id: int, approved_by: str = "admin") -> Dict[str, Any]:
        """Manually approve exit for an active parked vehicle: close session & open Exit Barrier."""
        with self._session_lock:
            sess = self.db.get_session_by_id(int(session_id))
            if not sess:
                raise LookupError(f"Không tìm thấy phiên #{session_id}.")
            if int(sess.get("active", 0)) != 1:
                raise ValueError(f"Phiên #{session_id} đã kết thúc trước đó.")

            plate = sess.get("plate", "UNKNOWN")
            close_res = self.db.close_session(int(session_id), match_score=None)

            self.pending_sessions = [
                s for s in self.pending_sessions if s.get("id") != int(session_id)
            ]
            keys_to_remove = [
                k for k, v in list(self.track_session_map.items())
                if v.get("id") == int(session_id)
            ]
            for k in keys_to_remove:
                del self.track_session_map[k]
            self._remove_from_restore_pool(int(session_id))

            fee_vnd = int(close_res.get("fee_vnd", 0))
            fee_str = f"{fee_vnd:,} VND"
            self.last_status_msg = f"DUYET THU CONG ({approved_by}): Cho xe #{session_id} [{plate}] ra bai | Phi: {fee_str}"
            self.last_status_color = (0, 255, 0)
            self.barrier_status = "BARRIER: OPEN (MANUAL APPROVE)"
            self.last_transaction_info = (
                f"MANUAL OUT ({approved_by}): #{session_id} | {plate} | {close_res['duration_minutes']}m | {fee_str}"
            )
            self.set_gate_result(
                "success",
                "DUYET RA THU CONG",
                f"Xe #{session_id} ({plate}) | {close_res['duration_minutes']}p | Phi: {fee_str}",
            )
            print(f"[MANUAL APPROVE] {self.last_status_msg}")
            self.barrier_controller.open_exit_barrier()

            self._db_cache_dirty = True
            if self.enable_web:
                self._refresh_db_cache(force=True)
                with web_state._lock:
                    web_state.recent_sessions = self._cached_recent_sessions
                    web_state.active_cars_count = self._cached_active_count
                    web_state.pending_sessions_count = len(self.pending_sessions)

            return {
                "session_id": int(session_id),
                "plate": plate,
                "approved_by": approved_by,
                **close_res,
            }

    def swap_cameras(self) -> None:
        """Swap Tracking Camera and Gate Camera roles live on the fly."""
        if self.cam_tracking is self.cam_gate:
            self.last_status_msg = "CHI CO 1 CAMERA DANG HOAT DONG (KHONG THE DOI)"
            self.last_status_color = (0, 165, 255)
            print("\n[CAMERA SWAP] Cả 2 cửa sổ đang dùng chung 1 camera, không thể hoán đổi.")
            return

        self.cam_tracking, self.cam_gate = self.cam_gate, self.cam_tracking
        self.cached_gate_display = None
        self.last_gate_result_overlay = None

        t_src = getattr(self.cam_tracking, "actual_source", getattr(self.cam_tracking, "source", "?"))
        g_src = getattr(self.cam_gate, "actual_source", getattr(self.cam_gate, "source", "?"))
        t_fmt = _format_camera_source(t_src)
        g_fmt = _format_camera_source(g_src)
        self.last_status_msg = f"DA DOI 2 CAMERA: Tracking={t_src} | Gate={g_src}"
        self.last_status_color = (0, 255, 255)
        self.last_transaction_info = f"SWAP CAM: Tracking={t_fmt} <-> Gate={g_fmt}"
        print(f"\n[CAMERA SWAP] Đã hoán đổi 2 camera -> Tracking: {t_fmt} | Gate: {g_fmt}")

    def _collect_gate_frames(self, initial_frame: np.ndarray) -> List[np.ndarray]:
        """Sample multiple consecutive frames from Gate Camera for multi-frame OCR voting."""
        frames = [initial_frame]
        num_frames = max(1, int(getattr(config, "GATE_OCR_VOTE_FRAMES", 5)))
        interval = float(getattr(config, "GATE_OCR_VOTE_INTERVAL", 0.04))

        for _ in range(num_frames - 1):
            time.sleep(interval)
            ret, next_frame = self.cam_gate.read()
            if ret and next_frame is not None:
                frames.append(next_frame)
        return frames

    def handle_checkin(self, gate_frame: np.ndarray, _already_locked: bool = False) -> None:
        """Execute Face + Multi-frame LP voting ON-DEMAND when Check-in button is pressed."""
        if self.barrier_controller.entry_state == "OPEN":
            print("\n[GATE IN] Barrier Vào đang mở, bỏ qua lệnh Check-in lặp lại.")
            return

        if not _already_locked:
            with self._gate_lock:
                if self._is_processing_gate:
                    print("\n[GATE IN] Hệ thống đang bận xử lý cổng, vui lòng đợi...")
                    return
                self._is_processing_gate = True
        try:
            # Block Check-in immediately when parking lot has reached full capacity (e.g. 12/12)
            max_cap = int(getattr(config, "PARKING_MAX_CAPACITY", 12))
            active_now = self.db.active_count()
            if max_cap > 0 and active_now >= max_cap:
                self.last_status_msg = f"BAI XE DA DAY ({active_now}/{max_cap} O DO)! KHONG THE CHECK-IN"
                self.last_status_color = (0, 0, 255)
                self.barrier_status = "BARRIER: LOCKED (PARKING FULL)"
                self.last_transaction_info = f"ALERT: Bai xe da day ({active_now}/{max_cap} xe)"
                self.set_gate_result(
                    "error",
                    "BAI XE DA DAY",
                    f"Bai xe da day ({active_now}/{max_cap} o do), vui long cho xe ra",
                )
                self.barrier_controller.close_entry_barrier()
                print(f"\n[ALERT] {self.last_status_msg}")
                return

            print("\n--- [GATE IN / CHECK-IN] EXECUTE FACE + MULTI-FRAME LP VOTING ---")

            t0 = time.time()
            vote_res, faces = self._run_face_and_plate_parallel(gate_frame)
            detected_plates = vote_res["detections"]
            dt = (time.time() - t0) * 1000.0

            plate_str = vote_res["plate"]
            print(
                f"[ALPR VOTE IN] '{plate_str}' ({vote_res['votes']}/{vote_res['total_frames']} frames, "
                f"conf={vote_res['confidence']:.2f}) | Ung vien: {vote_res['candidates']}"
            )

            # Face Requirement Check
            primary_face = self.face_engine.choose_primary_face(faces)
            embedding = None
            if primary_face is not None:
                embedding = self.face_engine.get_embedding(primary_face)

            if embedding is None:
                self.last_status_msg = "CHECK-IN THAT BAI: CHUA NHAN DIEN DUOC KHUON MAT! VUI LONG THU LAI [I]"
                self.last_status_color = (0, 0, 255)
                self.barrier_status = "BARRIER: LOCKED (CANH BAO)"
                self.set_gate_result("error", "CHECK-IN THAT BAI", "Khong nhan dien duoc khuon mat tai xe")
                self.barrier_controller.close_entry_barrier()
                print("\n[ERROR] Check-in That bai: Khong tim thay khuon mat tai xe rõ rang.")
                print("[GUIDE] Vui long nhin thang vao Camera cong va an [I] de thu lai.")

                # Snapshot error overlay
                res_frame = gate_frame.copy()
                self.plate_engine.draw_plates(res_frame, detected_plates)
                self.face_engine.draw_faces(res_frame, faces)
                self.last_gate_result_overlay = res_frame
                return

            clean_in_plate = normalize_plate(plate_str)
            if not clean_in_plate or clean_in_plate == "UNKNOWN":
                self.last_status_msg = "CHECK-IN THAT BAI: CHUA DOC DUOC BIEN SO XE RO RANG! VUI LONG THU LAI [I]"
                self.last_status_color = (0, 0, 255)
                self.barrier_status = "BARRIER: LOCKED (NO PLATE)"
                self.set_gate_result("error", "CHECK-IN THAT BAI", "Chua doc duoc bien so xe ro rang")
                self.barrier_controller.close_entry_barrier()
                print("\n[ERROR] Check-in That bai: Khong doc duoc bien so xe hop le qua multi-frame OCR.")

                res_frame = gate_frame.copy()
                self.plate_engine.draw_plates(res_frame, detected_plates)
                self.face_engine.draw_faces(res_frame, faces)
                self.last_gate_result_overlay = res_frame
                return

            # Block duplicate license plate check-in if already active in parking lot
            existing_active = self.db.find_active_by_plate(plate_str)
            if existing_active is not None:
                dup_id = existing_active["id"]
                self.last_status_msg = (
                    f"CHECK-IN THAT BAI: BIEN SO [{plate_str}] DANG GUI TRONG BAI (Phien #{dup_id})!"
                )
                self.last_status_color = (0, 0, 255)
                self.barrier_status = "BARRIER: LOCKED (DUPLICATE PLATE)"
                self.last_transaction_info = f"ALERT: Trung bien so {plate_str} (Phien #{dup_id} dang do)"
                self.set_gate_result(
                    "error",
                    "CHECK-IN THAT BAI (TRUNG BIEN SO)",
                    f"Bien so {plate_str} dang gui o Phien #{dup_id}",
                )
                self.barrier_controller.close_entry_barrier()
                print(f"\n[ALERT] {self.last_status_msg}")

                res_frame = gate_frame.copy()
                self.plate_engine.draw_plates(res_frame, detected_plates)
                self.face_engine.draw_faces(res_frame, faces)
                self.last_gate_result_overlay = res_frame
                return

            # Register session in database
            driver_name = ""
            session_id = self.db.register(driver_name, plate_str, embedding)

            session_data = {
                "id": session_id,
                "plate": plate_str,
                "embedding": embedding,
                "time_in": datetime.now().strftime("%H:%M:%S"),
            }
            with self._session_lock:
                self.pending_sessions.append(session_data)
            self._db_cache_dirty = True

            self.last_status_msg = f"CHECK-IN OK: ID #{session_id} | Plate: {plate_str} ({dt:.0f}ms)"
            self.last_status_color = (0, 255, 0)
            self.barrier_status = "BARRIER: OPEN (CHECK-IN)"
            self.last_transaction_info = f"IN: #{session_id} | Plate: {plate_str} | {session_data['time_in']}"
            self.set_gate_result("success", "CHECK-IN THANH CONG", f"Phien #{session_id} | Bien so: {plate_str}")

            print(f"[SUCCESS] {self.last_status_msg}")
            print(f"[GATE] Cong barrier MO cho xe #{session_id} vao bai. (Pending auto-assign to next car track)")
            self.barrier_controller.open_entry_barrier()

            res_frame = gate_frame.copy()
            self.plate_engine.draw_plates(res_frame, detected_plates)
            self.face_engine.draw_faces(res_frame, faces)
            self.last_gate_result_overlay = res_frame

            snap_in = save_snapshot_image(res_frame, "checkin", session_id)
            if snap_in:
                self.db.update_checkin_image(session_id, snap_in)
            self._db_cache_dirty = True
        finally:
            if not _already_locked:
                with self._gate_lock:
                    self._is_processing_gate = False

    def handle_checkout(self, gate_frame: np.ndarray, _already_locked: bool = False) -> None:
        """Execute Dual Face + LP verification ON-DEMAND when Check-out button is pressed."""
        if self.barrier_controller.exit_state == "OPEN":
            print("\n[GATE OUT] Barrier Ra đang mở, bỏ qua lệnh Check-out lặp lại.")
            return

        if not _already_locked:
            with self._gate_lock:
                if self._is_processing_gate:
                    print("\n[GATE OUT] Hệ thống đang bận xử lý cổng, vui lòng đợi...")
                    return
                self._is_processing_gate = True
        try:
            print("\n--- [GATE OUT / CHECK-OUT] EXECUTE DUAL FACE + MULTI-FRAME LP VERIFICATION ---")

            t0 = time.time()
            vote_res, faces = self._run_face_and_plate_parallel(gate_frame)
            detected_plates = vote_res["detections"]
            dt = (time.time() - t0) * 1000.0

            plate_str = vote_res["plate"]
            print(
                f"[ALPR VOTE OUT] '{plate_str}' ({vote_res['votes']}/{vote_res['total_frames']} frames, "
                f"conf={vote_res['confidence']:.2f}) | Ung vien: {vote_res['candidates']}"
            )

            primary_face = self.face_engine.choose_primary_face(faces)
            exit_emb = None
            if primary_face is not None:
                exit_emb = self.face_engine.get_embedding(primary_face)

            verification = verify_checkout_credentials(
                db=self.db,
                plate_str=plate_str,
                exit_emb=exit_emb,
                face_threshold=config.FACE_MATCH_THRESHOLD,
            )

            res_frame = gate_frame.copy()
            self.plate_engine.draw_plates(res_frame, detected_plates)
            self.face_engine.draw_faces(res_frame, faces)
            self.last_gate_result_overlay = res_frame

            if verification["allowed"]:
                session = verification["session"]
                session_id = session["id"]
                saved_plate = session["plate"]
                sim_score = verification["sim_score"]

                snap_out = save_snapshot_image(res_frame, "checkout", session_id)
                res = self.db.close_session(session_id, match_score=sim_score, checkout_image=snap_out)
                fee_vnd = int(res.get("fee_vnd", 0))
                fee_str = f"{fee_vnd:,} VND"
                self.last_status_msg = (
                    f"CHECK-OUT OK: {saved_plate} | Phi: {fee_str} | Sim: {sim_score:.2f} ({dt:.0f}ms)"
                )
                self.last_status_color = (0, 255, 0)
                self.barrier_status = "BARRIER: OPEN (CHECK-OUT)"
                self.last_transaction_info = (
                    f"OUT: #{session_id} | {saved_plate} | {res['duration_minutes']}m | {fee_str} | Sim: {sim_score:.2f}"
                )
                self.set_gate_result(
                    "success",
                    "CHECK-OUT THANH CONG",
                    f"Bien so: {saved_plate} | {res['duration_minutes']} phut | Phi: {fee_str}",
                )
                print(f"[SUCCESS] XAC THUC HOP LE (BIEN SO + KHUON MAT)! Xe ra bai. {self.last_status_msg}")
                self.barrier_controller.open_exit_barrier()

                # Clean up track mapping & restore pool for this session
                with self._session_lock:
                    keys_to_remove = [k for k, v in list(self.track_session_map.items()) if v["id"] == session_id]
                    for k in keys_to_remove:
                        del self.track_session_map[k]
                    self._remove_from_restore_pool(int(session_id))
                self._db_cache_dirty = True
            else:
                self.last_status_msg = verification["status_msg"]
                self.last_status_color = (0, 0, 255)
                self.barrier_status = verification["barrier_status"]
                self.last_transaction_info = verification["tx_info"]
                self.set_gate_result("error", "CHECK-OUT THAT BAI", verification["tx_info"])
                print(f"[ALERT] {self.last_status_msg}")
                self.barrier_controller.close_exit_barrier()
        finally:
            if not _already_locked:
                with self._gate_lock:
                    self._is_processing_gate = False

    def handle_find_my_car(self, gate_frame: np.ndarray, _already_locked: bool = False) -> None:
        """Scan driver face at gate camera and query which parking slot (A1..D3) their car is in."""
        print("\n--- [FIND MY CAR / QUET MAT TIM VI TRI XE] ---")
        t0 = time.time()
        with self._face_lock:
            faces = self.face_engine.analyze(gate_frame)
        primary_face = self.face_engine.choose_primary_face(faces)

        if primary_face is None:
            self.last_status_msg = "TIM XE THAT BAI: CHUA NHAN DIEN DUOC KHUON MAT! THU LAI [F]"
            self.last_status_color = (0, 0, 255)
            print("[ERROR] Tim xe that bai: Khong tim thay khuon mat tai xe.")
            return

        query_emb = self.face_engine.get_embedding(primary_face)
        session = self.db.find_best_face_active(query_emb)

        if session is None or session.get("score", 0.0) < config.FACE_MATCH_THRESHOLD:
            sim_str = f"{session.get('score', 0.0):.2f}" if session else "0.00"
            self.last_status_msg = f"TIM XE THAT BAI: KHONG TIM THAY XE TRONG BAI (Sim: {sim_str})"
            self.last_status_color = (0, 0, 255)
            print(f"[ERROR] Khong tim thay phien gui xe trung khop khuon mat nay (Sim: {sim_str}).")
            return

        session_id = session["id"]
        saved_plate = session["plate"]

        # Locate assigned slot
        slot_info = self.get_slot_for_session(session_id)
        current_slot = slot_info["slot_display"]

        self.last_status_msg = f"TIM XE: Bien so [{saved_plate}] -> Vi tri: [{current_slot}]"
        self.last_status_color = (0, 255, 255)
        print(f"[SUCCESS] TIM XE THANH CONG!")
        print(f"  -> Chu xe: #{session_id} | Bien so: {saved_plate}")
        print(f"  -> Vi tri hien tai trong bai: {current_slot}")

        res_frame = gate_frame.copy()
        self.face_engine.draw_faces(res_frame, faces)
        self.last_gate_result_overlay = res_frame

    def draw_gate_dashboard(self, frame: np.ndarray, fps: float) -> np.ndarray:
        """Render HUD overlay on Gate Camera (Camera 1)."""
        h, w = frame.shape[:2]
        display = frame.copy()

        # Top Banner
        max_cap = int(getattr(config, "PARKING_MAX_CAPACITY", 12))
        full_tag = " [DAY!]" if max_cap > 0 and self._cached_active_count >= max_cap else ""
        cv2.rectangle(display, (0, 0), (w, 75), (20, 20, 20), -1)
        cv2.putText(
            display,
            f"GATE CAMERA (CAM 1) | FPS: {fps:.1f} | Active: {self._cached_active_count}/{max_cap}{full_tag}",
            (12, 24),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            (0, 255, 255),
            2,
            cv2.LINE_AA,
        )
        cv2.putText(
            display,
            f"Status: {self.last_status_msg}",
            (12, 48),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            self.last_status_color,
            2,
            cv2.LINE_AA,
        )
        cv2.putText(
            display,
            f"{self.barrier_status} | {self.last_transaction_info}",
            (12, 68),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.42,
            (200, 200, 200),
            1,
            cv2.LINE_AA,
        )

        # Bottom HUD Controls
        cv2.rectangle(display, (0, h - 30), (w, h), (15, 15, 15), -1)
        cv2.putText(
            display,
            "[M]: Menu | [V]: Doi View | [T]: Fullscreen | [W]: Doi Cam | [Q]: Thoat",
            (12, h - 9),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.44,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )
        return display

    def draw_tracking_dashboard(self, frame: np.ndarray, fps: float, tracks: List, occupancy: Dict) -> np.ndarray:
        """Render HUD overlay on Tracking Camera (Camera 0)."""
        h, w = frame.shape[:2]
        display = self.tracker.draw_tracks(
            frame,
            tracks,
            session_map=self.track_session_map,
            occupancy=occupancy,
        )

        # Calculate Zone Statistics
        zone_counts = {"A": [0, 0], "B": [0, 0], "C": [0, 0], "D": [0, 0]}
        total_occupied = 0

        for slot_id, slot_info in occupancy.items():
            z_id = slot_info["zone_id"]
            if z_id in zone_counts:
                zone_counts[z_id][1] += 1
                if slot_info["occupied"]:
                    zone_counts[z_id][0] += 1
                    total_occupied += 1

        total_slots = len(occupancy)
        total_vacant = max(0, total_slots - total_occupied)

        # Top Banner
        cv2.rectangle(display, (0, 0), (w, 36), (15, 15, 15), -1)
        pending_txt = f" | Pending: {len(self.pending_sessions)}" if self.pending_sessions else ""
        status_text = (
            f"KHU A: {zone_counts['A'][0]}/{zone_counts['A'][1]} | "
            f"KHU B: {zone_counts['B'][0]}/{zone_counts['B'][1]} | "
            f"KHU C: {zone_counts['C'][0]}/{zone_counts['C'][1]} | "
            f"KHU D: {zone_counts['D'][0]}/{zone_counts['D'][1]} | "
            f"DANG DO: {total_occupied}/{total_slots} | TRONG: {total_vacant}{pending_txt}"
        )
        cv2.putText(
            display,
            status_text,
            (10, 24),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.46,
            (0, 255, 255),
            1,
            cv2.LINE_AA,
        )

        # Bottom HUD
        cv2.rectangle(display, (0, h - 30), (w, h), (20, 20, 20), -1)
        cv2.putText(
            display,
            f"TRACKING CAM 0 | FPS: {fps:.1f} | TRACKING XE: {len(tracks)} xe | [Q]: THOAT",
            (10, h - 9),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.46,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )
        return display

    def request_shutdown(self, signum: Optional[int] = None, _frame: Any = None) -> None:
        """Handle SIGTERM/SIGINT gracefully so systemd stops servos, cameras, and DB cleanly."""
        if not self._shutdown_requested:
            sig_name = f"signal {signum}" if signum is not None else "shutdown request"
            print(f"\n[System] Received {sig_name}. Stopping gracefully...")
        self._shutdown_requested = True

    def run(self) -> None:
        """Main dual-window loop."""
        print("\n>>> System running. Window 1: Vehicle Tracking (Cam 0 - 30 FPS) | Window 2: Gate (Cam 1 - 10 FPS) <<<")
        print(">>> Press 'I' for Check-in, 'O' for Check-out, 'F' for Find My Car (Face Scan), 'Q' to Quit. <<<\n")

        if threading.current_thread() is threading.main_thread():
            signal.signal(signal.SIGTERM, self.request_shutdown)
            signal.signal(signal.SIGINT, self.request_shutdown)

        if not self.headless:
            cv2.namedWindow(self.main_window_name, cv2.WINDOW_NORMAL)
            if self.is_fullscreen:
                cv2.setWindowProperty(
                    self.main_window_name,
                    cv2.WND_PROP_FULLSCREEN,
                    cv2.WINDOW_FULLSCREEN,
                )
            cv2.setMouseCallback(self.main_window_name, self._on_mouse_event)

        prev_time = time.time()
        skip_frames = max(0, int(getattr(config, "SKIP_FRAMES", 0)))
        frame_idx = 0
        tracks: List[Any] = []

        try:
            while not self._shutdown_requested:
                # 1. Read frames from both cameras
                ret_track, frame_track = self.cam_tracking.read()
                ret_gate, frame_gate = self.cam_gate.read()

                if not ret_track or frame_track is None:
                    time.sleep(0.01)
                    continue

                if not ret_gate or frame_gate is None:
                    frame_gate = frame_track.copy()

                curr_time = time.time()
                fps = 1.0 / max(curr_time - prev_time, 1e-6)
                prev_time = curr_time

                # 2. Window 1: Real-Time Vehicle & Slot Tracking (Camera 0)
                if skip_frames == 0 or (frame_idx % (skip_frames + 1) == 0) or not self.current_occupancy:
                    tracks = self.tracker.track(frame_track)
                    self.current_occupancy = self.tracker.last_occupancy
                frame_idx += 1

                # Auto-restore parked sessions by slot_id (survives restarts & temporary occlusions)
                # and bind pending check-in sessions to newly detected vehicle tracks
                with self._session_lock:
                    live_track_ids = {tr.track_id for tr in tracks}

                    # If an existing bound track disappeared (e.g. occluded > max_missed), return its slot to restore pool
                    for old_tr_id in list(self.track_session_map.keys()):
                        if old_tr_id not in live_track_ids:
                            lost_sess = self.track_session_map.pop(old_tr_id)
                            lost_slot = str(lost_sess.get("slot_id") or "").strip().upper()
                            if lost_slot and lost_slot not in self.slot_restore_pool:
                                self.slot_restore_pool[lost_slot] = lost_sess

                    # Pass 1: Prioritize restoring existing parked cars already sitting in their saved slot
                    for tr in tracks:
                        tr_id = tr.track_id
                        if tr_id in self.track_session_map:
                            continue
                        assigned_slot = str(getattr(tr, "assigned_slot", None) or "").strip().upper()
                        if assigned_slot and assigned_slot in self.slot_restore_pool:
                            restored = self.slot_restore_pool.pop(assigned_slot)
                            self.track_session_map[tr_id] = restored
                            print(
                                f"[TRACK RESTORE] Tracker Car #{tr_id} tai o {assigned_slot} da khoi phuc "
                                f"Session #{restored['id']} (Bien so: {restored['plate']})"
                            )

                    # Pass 2: Bind newly checked-in pending sessions to remaining unbound tracks
                    for tr in tracks:
                        tr_id = tr.track_id
                        if tr_id not in self.track_session_map and self.pending_sessions:
                            sess_info = self.pending_sessions.pop(0)
                            self.track_session_map[tr_id] = sess_info
                            print(f"[TRACK BIND] Tracker Car #{tr_id} da duoc gan cho Session #{sess_info['id']} (Bien so: {sess_info['plate']})")

                    # Enrich slot occupancy with bound session_id & plate, and persist slot_id on change
                    for slot_id, s_info in self.current_occupancy.items():
                        v_id = s_info.get("vehicle_id")
                        if s_info.get("occupied") and v_id in self.track_session_map:
                            sess_ref = self.track_session_map[v_id]
                            sess_id = sess_ref.get("id")
                            s_info["session_id"] = sess_id
                            s_info["plate"] = sess_ref.get("plate", "")
                            if sess_id is not None and sess_ref.get("slot_id") != slot_id:
                                sess_ref["slot_id"] = slot_id
                                self.db.update_slot(sess_id, slot_id)
                                self._db_cache_dirty = True
                        else:
                            s_info["session_id"] = None
                            s_info["plate"] = ""

                # Periodically refresh cached DB reads (at most once every 2s or on dirty flag)
                self._refresh_db_cache()

                display_tracking = self.draw_tracking_dashboard(frame_track, fps, tracks, self.current_occupancy)

                # 3. Window 2: Gate Preview (Camera 1) - Rate limited to 10 FPS for max tracking performance
                now = time.time()
                if now - self.last_gate_frame_time >= 0.10:
                    self.cached_gate_display = self.draw_gate_dashboard(frame_gate, fps)
                    self.last_gate_frame_time = now

                display_gate = self.cached_gate_display if self.cached_gate_display is not None else self.draw_gate_dashboard(frame_gate, fps)

                # 4. Sync State & Encoded Frames with Web Server (Flask Dashboard)
                if self.enable_web:
                    web_state.update_frames(display_tracking, display_gate)

                    tracks_json = []
                    with self._session_lock:
                        for tr in tracks:
                            display_box = tr.box if tr.missed == 0 else tr.predicted_box()
                            plate_str = ""
                            if tr.track_id in self.track_session_map:
                                plate_str = self.track_session_map[tr.track_id].get("plate", "")
                            tracks_json.append({
                                "track_id": tr.track_id,
                                "class_id": tr.class_id,
                                "confidence": round(float(tr.conf), 2),
                                "slot": getattr(tr, "assigned_slot", None),
                                "zone": getattr(tr, "assigned_zone", None),
                                "plate": plate_str,
                                "bbox": [int(v) for v in display_box],
                            })
                        pending_cnt = len(self.pending_sessions)

                    hw_status = self.barrier_controller.get_status()
                    web_state.update_telemetry(
                        fps=fps,
                        occupancy=self.current_occupancy,
                        tracks=tracks_json,
                        status_msg=self.last_status_msg,
                        status_color=self.last_status_color,
                        barrier_status=self.barrier_status,
                        last_transaction=self.last_transaction_info,
                        active_cars_count=self._cached_active_count,
                        pending_sessions_count=pending_cnt,
                        recent_sessions=self._cached_recent_sessions,
                        entry_barrier_status=hw_status["entry_barrier"],
                        exit_barrier_status=hw_status["exit_barrier"],
                        hardware_enabled=hw_status["hardware_enabled"],
                    )

                # Process trigger action from UI sidebar, hardware button, or web dashboard
                active_action = self._ui_pending_action
                self._ui_pending_action = None
                if not active_action:
                    active_action = self.barrier_controller.pop_action()
                if not active_action and self.enable_web:
                    active_action = web_state.pop_action()

                if active_action == "checkin":
                    self._spawn_gate_worker("GATE IN", self.handle_checkin, frame_gate)
                elif active_action == "checkout":
                    self._spawn_gate_worker("GATE OUT", self.handle_checkout, frame_gate)
                elif active_action == "find_car":
                    self._spawn_gate_worker("FIND CAR", self.handle_find_my_car, frame_gate)
                elif active_action == "open_entry_barrier":
                    self.barrier_controller.open_entry_barrier()
                    self.barrier_status = "BARRIER: ENTRY OPEN (MANUAL)"
                elif active_action == "open_exit_barrier":
                    self.barrier_controller.open_exit_barrier()
                    self.barrier_status = "BARRIER: EXIT OPEN (MANUAL)"
                elif active_action == "close_barriers":
                    self.barrier_controller.close_all()
                    self.barrier_status = "BARRIER: CLOSED"
                elif active_action == "swap_cameras":
                    self.swap_cameras()
                elif active_action == "shutdown":
                    self.request_shutdown("Web Admin")

                # Auto sync barrier status with physical servo state when idle
                if self.barrier_controller.entry_state == "OPEN" and self.barrier_controller.exit_state == "OPEN":
                    self.barrier_status = "BARRIER: ALL OPEN"
                elif self.barrier_controller.entry_state == "OPEN":
                    self.barrier_status = "BARRIER: ENTRY OPEN"
                elif self.barrier_controller.exit_state == "OPEN":
                    self.barrier_status = "BARRIER: EXIT OPEN"
                elif not (self.barrier_status.startswith("BARRIER: LOCKED") or self.barrier_status.startswith("BARRIER: OPEN")):
                    self.barrier_status = "BARRIER: CLOSED"

                # 5. Render Single Unified GUI Window (with top bar + collapsible sidebar)
                key = -1
                if not self.headless:
                    unified_frame = self.render_unified_window(display_tracking, display_gate)
                    cv2.imshow(self.main_window_name, unified_frame)
                    key = cv2.waitKey(10) & 0xFF
                else:
                    time.sleep(0.03)

                # Key Controls
                if key in (ord("q"), ord("Q"), 27):
                    break

                # Toggle Sidebar [M], Switch Camera View [V / Tab], or Toggle Fullscreen [T]
                if key in (ord("m"), ord("M")):
                    self.sidebar_open = not self.sidebar_open
                if key in (ord("v"), ord("V"), 9):
                    self.active_view = "gate" if self.active_view == "tracking" else "tracking"
                if key in (ord("t"), ord("T")) and not self.headless:
                    self.is_fullscreen = not self.is_fullscreen
                    cv2.setWindowProperty(
                        self.main_window_name,
                        cv2.WND_PROP_FULLSCREEN,
                        cv2.WINDOW_FULLSCREEN if self.is_fullscreen else cv2.WINDOW_NORMAL,
                    )

                # Check-in (ON-DEMAND Face + LP + Face Check - async worker)
                if key in (ord("i"), ord("r"), ord("I"), ord("R")):
                    self._spawn_gate_worker("GATE IN", self.handle_checkin, frame_gate)

                # Check-out (ON-DEMAND Dual Verification - async worker)
                if key in (ord("o"), ord("x"), ord("O"), ord("X")):
                    self._spawn_gate_worker("GATE OUT", self.handle_checkout, frame_gate)

                # Find My Car (Face Scan query slot - async worker)
                if key in (ord("f"), ord("s"), ord("F"), ord("S")):
                    self._spawn_gate_worker("FIND CAR", self.handle_find_my_car, frame_gate)

                # Swap Tracking <-> Gate Camera
                if key in (ord("w"), ord("W")):
                    self.swap_cameras()

                # Manual Barrier Controls
                if key in (ord("1"), ord("e"), ord("E")):
                    self.barrier_controller.open_entry_barrier()
                    self.barrier_status = "BARRIER: ENTRY OPEN (MANUAL)"
                elif key in (ord("2"),):
                    self.barrier_controller.open_exit_barrier()
                    self.barrier_status = "BARRIER: EXIT OPEN (MANUAL)"
                elif key in (ord("c"), ord("C")):
                    self.barrier_controller.close_all()
                    self.barrier_status = "BARRIER: CLOSED"

        finally:
            try:
                if "web.webrtc" in sys.modules:
                    sys.modules["web.webrtc"].close_all_peers()
            except Exception:
                pass
            if hasattr(self, "barrier_controller") and self.barrier_controller:
                self.barrier_controller.cleanup()
            self.cam_tracking.release()
            if self.cam_gate is not self.cam_tracking:
                self.cam_gate.release()
            if not self.headless:
                cv2.destroyAllWindows()
            self.db.close()
            print("\n[System] Shutdown completed gracefully.")


def main():
    parser = argparse.ArgumentParser(description="Smart Parking Dual Camera System with Web Dashboard (RPi 5)")
    parser.add_argument(
        "--cam-tracking",
        type=_parse_camera_source,
        default=None,
        help="Camera index or /dev/v4l path for vehicle tracking (default: config.TRACKING_CAMERA_SOURCE)",
    )
    parser.add_argument(
        "--cam-gate",
        type=_parse_camera_source,
        default=None,
        help="Camera index or /dev/v4l path for entry/exit gate (default: config.GATE_CAMERA_SOURCE)",
    )
    parser.add_argument("--headless", action="store_true", help="Run without GUI window")
    parser.add_argument("--no-web", action="store_true", help="Disable Web Dashboard server")
    parser.add_argument("--web-port", type=int, default=5000, help="Web Dashboard server port (default 5000)")
    parser.add_argument("--https", action="store_true", help="Enable HTTPS (self-signed SSL) for browser webcam access over LAN")
    args = parser.parse_args()

    if args.no_web:
        config.ENABLE_WEB_SERVER = False
    if args.web_port:
        config.WEB_PORT = args.web_port
    if args.https:
        config.WEB_ENABLE_HTTPS = True

    app = DualCameraSmartParking(
        cam_tracking_src=args.cam_tracking,
        cam_gate_src=args.cam_gate,
        headless=args.headless,
    )
    app.run()


if __name__ == "__main__":
    main()

