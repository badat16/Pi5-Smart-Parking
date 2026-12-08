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
from database import ParkingDatabase, normalize_plate
from core.camera_stream import CameraStream
from core.face_engine import FaceEngine
from core.plate_engine import PlateEngine
from core.vehicle_tracker import VehicleTracker
from core.barrier_controller import BarrierController
from web.app import web_state, start_web_server_thread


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
        print(f"[Init] Tracking Camera running on /dev/video{cam0_src}")
        print(f"[Init] Gate Camera running on /dev/video{cam1_src}")

        if cam0_src == cam1_src:
            print(f"\n[INFO] Both windows are currently sharing camera device /dev/video{cam0_src}.")
            print("  To use 2 separate physical webcams, pass your second webcam index:")
            print("  Example: python3 main_parking_system.py --cam-tracking 0 --cam-gate 2 (or 4)\n")

        # System Status state
        self.last_status_msg = "SYSTEM READY - DUAL CAMERA ACTIVE"
        self.last_status_color = (0, 255, 0)
        self.last_transaction_info = "No recent transactions"
        self.barrier_status = "BARRIER: CLOSED"
        self.last_gate_result_overlay = None

        # Tracking Session binding state
        self.pending_sessions: List[Dict[str, Any]] = []
        self.track_session_map: Dict[int, Dict[str, Any]] = {}
        self.current_occupancy: Dict[str, Dict[str, Any]] = {}

        # Gate window FPS rate limiter (10 FPS)
        self.last_gate_frame_time = 0.0
        self.cached_gate_display = None
        self._is_processing_gate = False
        self._face_lock = threading.Lock()
        self._session_lock = threading.RLock()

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
                face_lock=self._face_lock,
            )
            web_host = getattr(config, "WEB_HOST", "0.0.0.0")
            web_port = getattr(config, "WEB_PORT", 5000)
            use_https = getattr(config, "WEB_ENABLE_HTTPS", False)
            scheme = "https" if use_https else "http"
            print(f"[Init] Starting Flask Web Dashboard Server on {scheme}://{web_host}:{web_port}...")
            self.web_thread = start_web_server_thread(host=web_host, port=web_port, use_https=use_https)

    def _on_hardware_action(self, action: str) -> None:
        """Forward physical button press actions into web_state queue."""
        web_state.push_action(action)

    def get_slot_for_session(self, session_id: int) -> Dict[str, Any]:
        """Look up the current parking slot and zone assigned to an active session."""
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
                return {
                    "slot_id": None,
                    "zone_id": None,
                    "slot_display": "DANG DI CHUYEN / CHUA VAO O",
                    "track_id": tr_id,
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

            if track_id is not None and track_id in self.track_session_map:
                del self.track_session_map[track_id]
                if track_id not in removed_tracks:
                    removed_tracks.append(track_id)

            # Remove active tracker object if deleting by track_id so slot clears immediately
            if track_id is not None and hasattr(self.tracker, "tracker") and hasattr(self.tracker.tracker, "tracks"):
                self.tracker.tracker.tracks = [
                    t for t in self.tracker.tracker.tracks if t.track_id != int(track_id)
                ]

            if self.enable_web:
                with web_state._lock:
                    web_state.recent_sessions = self.db.get_recent_sessions(limit=10)
                    web_state.active_cars_count = self.db.active_count()
                    web_state.pending_sessions_count = len(self.pending_sessions)

        return {
            "deleted": deleted_db or bool(removed_tracks) or removed_pending > 0,
            "session_id": session_id,
            "deleted_db": deleted_db,
            "removed_tracks": removed_tracks,
            "removed_pending": removed_pending,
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
        self.last_status_msg = f"DA DOI 2 CAMERA: Tracking={t_src} | Gate={g_src}"
        self.last_status_color = (0, 255, 255)
        self.last_transaction_info = f"SWAP CAM: Tracking=/dev/video{t_src} <-> Gate=/dev/video{g_src}"
        print(f"\n[CAMERA SWAP] Đã hoán đổi 2 camera -> Tracking: /dev/video{t_src} | Gate: /dev/video{g_src}")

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

    def handle_checkin(self, gate_frame: np.ndarray) -> None:
        """Execute Face + Multi-frame LP voting ON-DEMAND when Check-in button is pressed."""
        if self.barrier_controller.entry_state == "OPEN":
            print("\n[GATE IN] Barrier Vào đang mở, bỏ qua lệnh Check-in lặp lại.")
            return

        if self._is_processing_gate:
            print("\n[GATE IN] Hệ thống đang bận xử lý cổng, vui lòng đợi...")
            return

        self._is_processing_gate = True
        try:
            print("\n--- [GATE IN / CHECK-IN] EXECUTE FACE + MULTI-FRAME LP VOTING ---")

            t0 = time.time()
            frames = self._collect_gate_frames(gate_frame)
            vote_res = self.plate_engine.vote_plates_across_frames(frames)
            detected_plates = vote_res["detections"]
            with self._face_lock:
                faces = self.face_engine.analyze(gate_frame)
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
                self.barrier_controller.close_entry_barrier()
                print("\n[ERROR] Check-in That bai: Khong doc duoc bien so xe hop le qua multi-frame OCR.")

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
            self.pending_sessions.append(session_data)

            self.last_status_msg = f"CHECK-IN OK: ID #{session_id} | Plate: {plate_str} ({dt:.0f}ms)"
            self.last_status_color = (0, 255, 0)
            self.barrier_status = "BARRIER: OPEN (CHECK-IN)"
            self.last_transaction_info = f"IN: #{session_id} | Plate: {plate_str} | {session_data['time_in']}"

            print(f"[SUCCESS] {self.last_status_msg}")
            print(f"[GATE] Cong barrier MO cho xe #{session_id} vao bai. (Pending auto-assign to next car track)")
            self.barrier_controller.open_entry_barrier()

            res_frame = gate_frame.copy()
            self.plate_engine.draw_plates(res_frame, detected_plates)
            self.face_engine.draw_faces(res_frame, faces)
            self.last_gate_result_overlay = res_frame
        finally:
            self._is_processing_gate = False

    def handle_checkout(self, gate_frame: np.ndarray) -> None:
        """Execute Dual Face + LP verification ON-DEMAND when Check-out button is pressed."""
        if self.barrier_controller.exit_state == "OPEN":
            print("\n[GATE OUT] Barrier Ra đang mở, bỏ qua lệnh Check-out lặp lại.")
            return

        if self._is_processing_gate:
            print("\n[GATE OUT] Hệ thống đang bận xử lý cổng, vui lòng đợi...")
            return

        self._is_processing_gate = True
        try:
            print("\n--- [GATE OUT / CHECK-OUT] EXECUTE DUAL FACE + MULTI-FRAME LP VERIFICATION ---")

            t0 = time.time()
            frames = self._collect_gate_frames(gate_frame)
            vote_res = self.plate_engine.vote_plates_across_frames(frames)
            detected_plates = vote_res["detections"]
            with self._face_lock:
                faces = self.face_engine.analyze(gate_frame)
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

            if verification["allowed"]:
                session = verification["session"]
                session_id = session["id"]
                saved_plate = session["plate"]
                sim_score = verification["sim_score"]

                res = self.db.close_session(session_id, match_score=sim_score)
                self.last_status_msg = (
                    f"CHECK-OUT OK: {saved_plate} (Sim: {sim_score:.2f}) ({dt:.0f}ms)"
                )
                self.last_status_color = (0, 255, 0)
                self.barrier_status = "BARRIER: OPEN (CHECK-OUT)"
                self.last_transaction_info = (
                    f"OUT: #{session_id} | {saved_plate} | {res['duration_minutes']}m | Sim: {sim_score:.2f}"
                )
                print(f"[SUCCESS] XAC THUC HOP LE (BIEN SO + KHUON MAT)! Xe ra bai. {self.last_status_msg}")
                self.barrier_controller.open_exit_barrier()

                # Clean up track mapping for this session
                keys_to_remove = [k for k, v in self.track_session_map.items() if v["id"] == session_id]
                for k in keys_to_remove:
                    del self.track_session_map[k]
            else:
                self.last_status_msg = verification["status_msg"]
                self.last_status_color = (0, 0, 255)
                self.barrier_status = verification["barrier_status"]
                self.last_transaction_info = verification["tx_info"]
                print(f"[ALERT] {self.last_status_msg}")
                self.barrier_controller.close_exit_barrier()

            res_frame = gate_frame.copy()
            self.plate_engine.draw_plates(res_frame, detected_plates)
            self.face_engine.draw_faces(res_frame, faces)
            self.last_gate_result_overlay = res_frame
        finally:
            self._is_processing_gate = False

    def handle_find_my_car(self, gate_frame: np.ndarray) -> None:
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
        cv2.rectangle(display, (0, 0), (w, 75), (20, 20, 20), -1)
        cv2.putText(
            display,
            f"GATE CAMERA (CAM 1) | FPS: {fps:.1f} (10 FPS Target) | Active Cars: {self.db.active_count()}",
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
            "[I]: In | [O]: Out | [W]: Doi Cam | [1/E]: Mo Vao | [2]: Mo Ra | [C]: Dong | [Q]: Thoat",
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
        display = self.tracker.draw_tracks(frame, tracks, session_map=self.track_session_map)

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

    def run(self) -> None:
        """Main dual-window loop."""
        print("\n>>> System running. Window 1: Vehicle Tracking (Cam 0 - 30 FPS) | Window 2: Gate (Cam 1 - 10 FPS) <<<")
        print(">>> Press 'I' for Check-in, 'O' for Check-out, 'F' for Find My Car (Face Scan), 'Q' to Quit. <<<\n")

        prev_time = time.time()

        try:
            while True:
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
                tracks = self.tracker.track(frame_track)
                self.current_occupancy = self.tracker.get_slot_occupancy(tracks)

                # Auto-assign pending check-in sessions to newly detected vehicle tracks
                with self._session_lock:
                    for tr in tracks:
                        tr_id = tr.track_id
                        if tr_id not in self.track_session_map:
                            if self.pending_sessions:
                                sess_info = self.pending_sessions.pop(0)
                                self.track_session_map[tr_id] = sess_info
                                print(f"[TRACK BIND] Tracker Car #{tr_id} da duoc gan cho Session #{sess_info['id']} (Bien so: {sess_info['plate']})")

                    # Enrich slot occupancy with bound session_id and license plate for Admin UI
                    for slot_id, s_info in self.current_occupancy.items():
                        v_id = s_info.get("vehicle_id")
                        if s_info.get("occupied") and v_id in self.track_session_map:
                            s_info["session_id"] = self.track_session_map[v_id].get("id")
                            s_info["plate"] = self.track_session_map[v_id].get("plate", "")
                        else:
                            s_info["session_id"] = None
                            s_info["plate"] = ""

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

                    recent_sessions = self.db.get_recent_sessions(limit=10)

                    hw_status = self.barrier_controller.get_status()
                    web_state.update_telemetry(
                        fps=fps,
                        occupancy=self.current_occupancy,
                        tracks=tracks_json,
                        status_msg=self.last_status_msg,
                        status_color=self.last_status_color,
                        barrier_status=self.barrier_status,
                        last_transaction=self.last_transaction_info,
                        active_cars_count=self.db.active_count(),
                        pending_sessions_count=len(self.pending_sessions),
                        recent_sessions=recent_sessions,
                        entry_barrier_status=hw_status["entry_barrier"],
                        exit_barrier_status=hw_status["exit_barrier"],
                        hardware_enabled=hw_status["hardware_enabled"],
                    )

                # Process trigger action from hardware button or web dashboard
                active_action = self.barrier_controller.pop_action()
                if not active_action and self.enable_web:
                    active_action = web_state.pop_action()

                if active_action == "checkin":
                    self.handle_checkin(frame_gate)
                elif active_action == "checkout":
                    self.handle_checkout(frame_gate)
                elif active_action == "find_car":
                    self.handle_find_my_car(frame_gate)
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

                # Auto sync barrier status with physical servo state when idle
                if self.barrier_controller.entry_state == "OPEN" and self.barrier_controller.exit_state == "OPEN":
                    self.barrier_status = "BARRIER: ALL OPEN"
                elif self.barrier_controller.entry_state == "OPEN":
                    self.barrier_status = "BARRIER: ENTRY OPEN"
                elif self.barrier_controller.exit_state == "OPEN":
                    self.barrier_status = "BARRIER: EXIT OPEN"
                elif not (self.barrier_status.startswith("BARRIER: LOCKED") or self.barrier_status.startswith("BARRIER: OPEN")):
                    self.barrier_status = "BARRIER: CLOSED"

                # 5. Render GUI windows
                key = -1
                if not self.headless:
                    cv2.imshow("1. Smart Parking - Vehicle Tracking (Camera 0)", display_tracking)
                    cv2.imshow("2. Smart Parking - Gate Check-in/out (Camera 1)", display_gate)
                    key = cv2.waitKey(10) & 0xFF
                else:
                    time.sleep(0.03)

                # Key Controls
                if key in (ord("q"), ord("Q"), 27):
                    break

                # Check-in (ON-DEMAND Face + LP + Face Check)
                if key in (ord("i"), ord("r"), ord("I"), ord("R")):
                    self.handle_checkin(frame_gate)

                # Check-out (ON-DEMAND Dual Verification)
                if key in (ord("o"), ord("x"), ord("O"), ord("X")):
                    self.handle_checkout(frame_gate)

                # Find My Car (Face Scan query slot)
                if key in (ord("f"), ord("s"), ord("F"), ord("S")):
                    self.handle_find_my_car(frame_gate)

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
    parser.add_argument("--cam-tracking", type=int, default=0, help="Camera index for vehicle tracking (default 0)")
    parser.add_argument("--cam-gate", type=int, default=1, help="Camera index for entry/exit gate (default 1)")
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

