"""
Flask Web Dashboard & API Server for Smart Parking System (Raspberry Pi 5).
Operates asynchronously using thread-safe shared state.
"""

import base64
import binascii
from datetime import datetime, timedelta, timezone
from functools import wraps
import hmac
import io
import ipaddress
from pathlib import Path
import socket
import threading
import time
from typing import Dict, Any, List, Optional, Tuple, Callable
import cv2
import numpy as np
from flask import Flask, render_template, Response, jsonify, request, session, redirect, url_for, send_from_directory
import psutil

import config
from database import ParkingDatabase, get_elapsed_minutes, calculate_parking_fee


class WebState:
    """Thread-safe state container for Web Server <-> AI Engine communication."""

    def __init__(self):
        self._lock = threading.Lock()

        # Raw frame buffers (numpy BGR arrays for WebRTC & lazy on-demand JPEG encoding)
        self.tracking_frame_raw: Optional[np.ndarray] = None
        self.gate_frame_raw: Optional[np.ndarray] = None
        self._tracking_frame_ver: int = 0
        self._gate_frame_ver: int = 0

        # Lazy-encoded JPEG cache for MJPEG fallback (zero CPU cost when 0 MJPEG clients)
        self.tracking_frame_jpeg: Optional[bytes] = None
        self.gate_frame_jpeg: Optional[bytes] = None
        self._tracking_jpeg_ver: int = -1
        self._gate_jpeg_ver: int = -1

        # Telemetry & AI state
        self.fps: float = 0.0
        self.occupancy: Dict[str, Dict[str, Any]] = {}
        self.tracks: List[Dict[str, Any]] = []
        self.status_msg: str = "SYSTEM READY"
        self.status_color: Tuple[int, int, int] = (0, 255, 0)
        self.barrier_status: str = "BARRIER: CLOSED"
        self.last_transaction: str = "No recent transactions"
        self.active_cars_count: int = 0
        self.pending_sessions_count: int = 0
        self.recent_sessions: List[Dict[str, Any]] = []
        self.cam_tracking_active: bool = False
        self.cam_gate_active: bool = False

        # Hardware Barrier states (SG90 Servos)
        self.entry_barrier_status: str = "CLOSED"
        self.exit_barrier_status: str = "CLOSED"
        self.hardware_enabled: bool = False

        # Action queue for remote web triggers (checkin, checkout, find_car, barrier controls)
        self.action_queue: List[str] = []

        # Shared backend services (injected by main_parking_system or lazy-loaded)
        self._service_lock = threading.Lock()
        self._db: Optional[ParkingDatabase] = None
        self._face_engine: Optional[Any] = None
        self._slot_lookup_fn: Optional[Callable[[int], Dict[str, Any]]] = None
        self._delete_vehicle_fn: Optional[Callable[[Optional[int], Optional[int]], Dict[str, Any]]] = None
        self._update_plate_fn: Optional[Callable[[int, str], Dict[str, Any]]] = None
        self._manual_approve_exit_fn: Optional[Callable[[int, str], Dict[str, Any]]] = None
        self._shutdown_fn: Optional[Callable[[], None]] = None
        self._face_lock: threading.Lock = threading.Lock()

    def register_services(
        self,
        db: Optional[ParkingDatabase] = None,
        face_engine: Optional[Any] = None,
        slot_lookup_fn: Optional[Callable[[int], Dict[str, Any]]] = None,
        delete_vehicle_fn: Optional[Callable[[Optional[int], Optional[int]], Dict[str, Any]]] = None,
        update_plate_fn: Optional[Callable[[int, str], Dict[str, Any]]] = None,
        manual_approve_exit_fn: Optional[Callable[[int, str], Dict[str, Any]]] = None,
        shutdown_fn: Optional[Callable[[], None]] = None,
        face_lock: Optional[threading.Lock] = None,
    ) -> None:
        """Register shared DB, FaceEngine, slot lookup, delete, edit, manual approval, and shutdown callbacks."""
        with self._service_lock:
            if db is not None:
                self._db = db
            if face_engine is not None:
                self._face_engine = face_engine
            if slot_lookup_fn is not None:
                self._slot_lookup_fn = slot_lookup_fn
            if delete_vehicle_fn is not None:
                self._delete_vehicle_fn = delete_vehicle_fn
            if update_plate_fn is not None:
                self._update_plate_fn = update_plate_fn
            if manual_approve_exit_fn is not None:
                self._manual_approve_exit_fn = manual_approve_exit_fn
            if shutdown_fn is not None:
                self._shutdown_fn = shutdown_fn
            if face_lock is not None:
                self._face_lock = face_lock

    def get_db(self) -> ParkingDatabase:
        """Return registered ParkingDatabase or lazily open configured DB."""
        with self._service_lock:
            if self._db is None:
                self._db = ParkingDatabase(config.DB_PATH)
            return self._db

    def get_face_engine(self) -> Any:
        """Return registered FaceEngine or lazily initialize InsightFace engine."""
        with self._service_lock:
            if self._face_engine is None:
                from core.face_engine import FaceEngine

                self._face_engine = FaceEngine(
                    model_name=config.FACE_MODEL_NAME,
                    det_thresh=config.FACE_DET_THRESHOLD,
                    det_size=config.FACE_DET_SIZE,
                    min_face_size=config.FACE_MIN_SIZE,
                    num_threads=config.ONNX_NUM_THREADS,
                )
            return self._face_engine

    def lookup_slot(self, session_id: int) -> Dict[str, Any]:
        """Find current parking slot for a session via registered callback or persisted SQLite slot_id."""
        if self._slot_lookup_fn is not None:
            return self._slot_lookup_fn(session_id)

        try:
            db_sess = self.get_db().get_session_by_id(int(session_id))
            if db_sess and db_sess.get("slot_id"):
                saved_slot = str(db_sess["slot_id"]).strip().upper()
                zone_id = saved_slot[0] if saved_slot else ""
                return {
                    "slot_id": saved_slot,
                    "zone_id": zone_id,
                    "slot_display": f"O DO {saved_slot} (Khu {zone_id})",
                    "track_id": None,
                }
        except Exception:
            pass

        return {
            "slot_id": None,
            "zone_id": None,
            "slot_display": "Đang di chuyển / Chưa vào ô",
            "track_id": None,
        }

    def update_frames(self, tracking_frame: Optional[np.ndarray], gate_frame: Optional[np.ndarray]) -> None:
        """
        Store latest raw BGR frames for WebRTC and mark JPEG cache dirty.
        JPEG encoding is deferred until an MJPEG client actually requests a frame
        (zero cv2.imencode CPU cost on the main tracking thread when idle or using WebRTC).
        """
        has_track = tracking_frame is not None and tracking_frame.size > 0
        has_gate = gate_frame is not None and gate_frame.size > 0
        if not has_track and not has_gate:
            return

        with self._lock:
            if has_track:
                self.tracking_frame_raw = tracking_frame
                self._tracking_frame_ver += 1
                self.cam_tracking_active = True
            if has_gate:
                self.gate_frame_raw = gate_frame
                self._gate_frame_ver += 1
                self.cam_gate_active = True

    def get_raw_frame(self, stream_type: str) -> Optional[np.ndarray]:
        """Fetch latest raw numpy BGR frame for WebRTC encoding."""
        with self._lock:
            if stream_type == "tracking":
                return self.tracking_frame_raw
            return self.gate_frame_raw

    def update_telemetry(
        self,
        fps: float,
        occupancy: Dict[str, Dict[str, Any]],
        tracks: List[Dict[str, Any]],
        status_msg: str,
        status_color: Tuple[int, int, int],
        barrier_status: str,
        last_transaction: str,
        active_cars_count: int,
        pending_sessions_count: int,
        recent_sessions: List[Dict[str, Any]],
        entry_barrier_status: str = "CLOSED",
        exit_barrier_status: str = "CLOSED",
        hardware_enabled: bool = False,
    ) -> None:
        """Update system state variables safely."""
        with self._lock:
            self.fps = fps
            self.occupancy = occupancy
            self.tracks = tracks
            self.status_msg = status_msg
            self.status_color = status_color
            self.barrier_status = barrier_status
            self.last_transaction = last_transaction
            self.active_cars_count = active_cars_count
            self.pending_sessions_count = pending_sessions_count
            self.recent_sessions = recent_sessions
            self.entry_barrier_status = entry_barrier_status
            self.exit_barrier_status = exit_barrier_status
            self.hardware_enabled = hardware_enabled

    def _get_lazy_jpeg(self, stream_type: str) -> Optional[bytes]:
        """Encode and cache JPEG only on demand when an MJPEG viewer requests the latest frame."""
        with self._lock:
            if stream_type == "tracking":
                if self.tracking_frame_jpeg is not None and self._tracking_jpeg_ver == self._tracking_frame_ver:
                    return self.tracking_frame_jpeg
                raw_frame = self.tracking_frame_raw
                target_ver = self._tracking_frame_ver
            else:
                if self.gate_frame_jpeg is not None and self._gate_jpeg_ver == self._gate_frame_ver:
                    return self.gate_frame_jpeg
                raw_frame = self.gate_frame_raw
                target_ver = self._gate_frame_ver

        if raw_frame is None or raw_frame.size == 0:
            return None

        quality = getattr(config, "WEB_STREAM_QUALITY", 70)
        ret, buf = cv2.imencode(".jpg", raw_frame, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
        if not ret:
            return None
        jpg_bytes = buf.tobytes()

        with self._lock:
            if stream_type == "tracking":
                self.tracking_frame_jpeg = jpg_bytes
                self._tracking_jpeg_ver = target_ver
            else:
                self.gate_frame_jpeg = jpg_bytes
                self._gate_jpeg_ver = target_ver
        return jpg_bytes

    def get_tracking_jpeg(self) -> Optional[bytes]:
        return self._get_lazy_jpeg("tracking")

    def get_gate_jpeg(self) -> Optional[bytes]:
        return self._get_lazy_jpeg("gate")

    def push_action(self, action: str) -> None:
        """Add remote trigger action to queue."""
        with self._lock:
            if action not in self.action_queue:
                self.action_queue.append(action)

    def pop_action(self) -> Optional[str]:
        """Fetch next pending remote trigger action."""
        with self._lock:
            if self.action_queue:
                return self.action_queue.pop(0)
            return None


# Global web state reference
web_state = WebState()


def get_cpu_temp() -> Optional[float]:
    """Read CPU temperature on Raspberry Pi 5 or Linux systems."""
    try:
        with open("/sys/class/thermal/thermal_zone0/temp", "r") as f:
            temp_raw = f.read().strip()
            return round(float(temp_raw) / 1000.0, 1)
    except Exception:
        pass

    try:
        temps = psutil.sensors_temperatures()
        if "cpu_thermal" in temps:
            return round(temps["cpu_thermal"][0].current, 1)
        elif "coretemp" in temps:
            return round(temps["coretemp"][0].current, 1)
    except Exception:
        pass

    return None


def _decode_image_from_request() -> Tuple[Optional[np.ndarray], Optional[str]]:
    """Decode an uploaded image file or base64 data URL into an OpenCV BGR ndarray."""
    img_bytes: Optional[bytes] = None

    if "image" in request.files:
        file_storage = request.files["image"]
        img_bytes = file_storage.read()
    else:
        payload = request.get_json(silent=True) or {}
        b64_data = payload.get("image")
        if isinstance(b64_data, str) and b64_data.strip():
            raw_str = b64_data.strip()
            if "," in raw_str and raw_str.lower().startswith("data:"):
                raw_str = raw_str.split(",", 1)[1]
            try:
                img_bytes = base64.b64decode(raw_str, validate=True)
            except (binascii.Error, ValueError):
                return None, "Dữ liệu ảnh base64 không hợp lệ."

    if not img_bytes:
        return None, "Thiếu hình ảnh khuôn mặt. Vui lòng chụp hoặc chọn ảnh."

    frame = None
    try:
        from PIL import Image, ImageOps

        with Image.open(io.BytesIO(img_bytes)) as pil_img:
            pil_img = ImageOps.exif_transpose(pil_img)
            if pil_img.mode != "RGB":
                pil_img = pil_img.convert("RGB")
            max_dim = 1280
            if max(pil_img.size) > max_dim:
                pil_img.thumbnail((max_dim, max_dim))
            rgb_arr = np.asarray(pil_img)
            frame = cv2.cvtColor(rgb_arr, cv2.COLOR_RGB2BGR)
    except Exception:
        np_arr = np.frombuffer(img_bytes, dtype=np.uint8)
        frame = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)

    if frame is None or frame.size == 0:
        return None, "Không thể giải mã hình ảnh. Vui lòng thử chụp lại."

    return frame, None


def create_app(
    db: Optional[ParkingDatabase] = None,
    face_engine: Optional[Any] = None,
    slot_lookup_fn: Optional[Callable[[int], Dict[str, Any]]] = None,
    delete_vehicle_fn: Optional[Callable[[Optional[int], Optional[int]], Dict[str, Any]]] = None,
    update_plate_fn: Optional[Callable[[int, str], Dict[str, Any]]] = None,
    manual_approve_exit_fn: Optional[Callable[[int, str], Dict[str, Any]]] = None,
    shutdown_fn: Optional[Callable[[], None]] = None,
) -> Flask:
    app = Flask(__name__)
    app.secret_key = getattr(config, "WEB_SECRET_KEY", "pi5-smart-parking-secret-key-2026")

    def _is_admin() -> bool:
        return bool(session.get("is_admin", False))

    def _safe_next_url(target: Optional[str], default: str = "/admin") -> str:
        if target and isinstance(target, str) and target.startswith("/") and not target.startswith("//"):
            return target
        return default

    def admin_page_required(fn):
        @wraps(fn)
        def wrapper(*args, **kwargs):
            if not _is_admin():
                return redirect(url_for("login", next=request.path))
            return fn(*args, **kwargs)
        return wrapper

    def admin_api_required(always_enforce: bool = False):
        def decorator(fn):
            @wraps(fn)
            def wrapper(*args, **kwargs):
                should_enforce = always_enforce or (not app.testing) or bool(app.config.get("ENFORCE_AUTH", False))
                if should_enforce and not _is_admin():
                    return jsonify({
                        "success": False,
                        "error": "Yêu cầu đăng nhập quản trị viên (admin) để sử dụng chức năng này.",
                    }), 401
                return fn(*args, **kwargs)
            return wrapper
        return decorator

    def _get_db() -> ParkingDatabase:
        return db if db is not None else web_state.get_db()

    def _get_face_engine() -> Any:
        return face_engine if face_engine is not None else web_state.get_face_engine()

    def _lookup_slot(session_id: int) -> Dict[str, Any]:
        if slot_lookup_fn is not None:
            return slot_lookup_fn(session_id)
        if db is not None:
            db_sess = db.get_session_by_id(int(session_id))
            if db_sess and db_sess.get("slot_id"):
                saved_slot = str(db_sess["slot_id"]).strip().upper()
                zone_id = saved_slot[0] if saved_slot else ""
                return {
                    "slot_id": saved_slot,
                    "zone_id": zone_id,
                    "slot_display": f"O DO {saved_slot} (Khu {zone_id})",
                    "track_id": None,
                }
        return web_state.lookup_slot(session_id)

    @app.route("/")
    def index():
        return render_template(
            "guest.html",
            active_page="guest",
            is_admin=_is_admin(),
            admin_user=session.get("username"),
        )

    @app.route("/admin")
    @admin_page_required
    def admin_dashboard():
        return render_template(
            "admin.html",
            active_page="admin",
            is_admin=True,
            admin_user=session.get("username", "admin"),
        )

    @app.route("/admin/reports")
    @admin_page_required
    def admin_reports():
        return render_template(
            "reports.html",
            active_page="reports",
            is_admin=True,
            admin_user=session.get("username", "admin"),
        )

    @app.route("/login", methods=["GET", "POST"])
    def login():
        next_url = _safe_next_url(request.args.get("next") or request.form.get("next"))
        if request.method == "GET":
            if _is_admin():
                return redirect(next_url)
            return render_template(
                "login.html",
                active_page="login",
                is_admin=False,
                admin_user=None,
                next_url=next_url,
                error=None,
            )

        is_json = request.is_json
        if is_json:
            payload = request.get_json(silent=True) or {}
            username = str(payload.get("username", "")).strip()
            password = str(payload.get("password", ""))
            next_url = _safe_next_url(payload.get("next"))
        else:
            username = str(request.form.get("username", "")).strip()
            password = str(request.form.get("password", ""))

        expected_user = str(getattr(config, "WEB_ADMIN_USERNAME", "admin"))
        expected_pass = str(getattr(config, "WEB_ADMIN_PASSWORD", "1"))

        if hmac.compare_digest(username, expected_user) and hmac.compare_digest(password, expected_pass):
            session.clear()
            session["is_admin"] = True
            session["username"] = username
            if is_json:
                return jsonify({"success": True, "username": username, "redirect": next_url})
            return redirect(next_url)

        err_msg = "Sai tên đăng nhập hoặc mật khẩu."
        if is_json:
            return jsonify({"success": False, "error": err_msg}), 401
        return render_template(
            "login.html",
            active_page="login",
            is_admin=False,
            admin_user=None,
            next_url=next_url,
            error=err_msg,
        ), 401

    @app.route("/logout", methods=["GET", "POST"])
    def logout():
        session.clear()
        if request.is_json:
            return jsonify({"success": True, "message": "Đã đăng xuất."})
        return redirect(url_for("index"))

    @app.route("/api/auth/status")
    def api_auth_status():
        return jsonify({
            "authenticated": _is_admin(),
            "username": session.get("username") if _is_admin() else None,
        })

    def mjpeg_generator(stream_type: str):
        target_fps = getattr(config, "WEB_STREAM_FPS", 15)
        interval = 1.0 / max(1, target_fps)

        # Blank 640x480 placeholder image if camera is not active yet
        blank_img = np.zeros((480, 640, 3), dtype=np.uint8)
        cv2.putText(
            blank_img,
            "CAMERA OFFLINE / INITIALIZING...",
            (110, 240),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (0, 165, 255),
            2,
        )
        _, blank_buf = cv2.imencode(".jpg", blank_img, [int(cv2.IMWRITE_JPEG_QUALITY), 60])
        blank_bytes = blank_buf.tobytes()

        while True:
            t0 = time.time()
            if stream_type == "tracking":
                frame_bytes = web_state.get_tracking_jpeg()
            else:
                frame_bytes = web_state.get_gate_jpeg()

            if frame_bytes is None:
                frame_bytes = blank_bytes

            yield (
                b"--frame\r\n"
                b"Content-Type: image/jpeg\r\n\r\n" + frame_bytes + b"\r\n"
            )

            dt = time.time() - t0
            time.sleep(max(0.005, interval - dt))

    @app.route("/video_feed/tracking")
    @admin_api_required()
    def video_feed_tracking():
        return Response(
            mjpeg_generator("tracking"),
            mimetype="multipart/x-mixed-replace; boundary=frame",
        )

    @app.route("/video_feed/gate")
    @admin_api_required()
    def video_feed_gate():
        return Response(
            mjpeg_generator("gate"),
            mimetype="multipart/x-mixed-replace; boundary=frame",
        )

    @app.route("/webrtc/offer", methods=["POST"])
    @admin_api_required()
    def webrtc_offer():
        """WebRTC signaling endpoint to negotiate low-latency video stream."""
        if not getattr(config, "ENABLE_WEBRTC", True):
            return jsonify({"error": "WebRTC is disabled in config"}), 400

        try:
            from web.webrtc import handle_offer_sync
            params = request.get_json(force=True)
            if request.args.get("stream"):
                params["stream"] = request.args.get("stream")
            answer = handle_offer_sync(params, web_state)
            return jsonify(answer)
        except Exception as e:
            return jsonify({"error": str(e)}), 500

    @app.route("/api/system")
    @admin_api_required()
    def api_system():
        cpu_usage = psutil.cpu_percent(interval=None)
        mem = psutil.virtual_memory()
        cpu_temp = get_cpu_temp()

        with web_state._lock:
            fps = web_state.fps
            cam_track_ok = web_state.cam_tracking_active
            cam_gate_ok = web_state.cam_gate_active

        return jsonify({
            "fps": round(fps, 1),
            "cpu_percent": round(cpu_usage, 1),
            "ram_percent": round(mem.percent, 1),
            "ram_used_mb": round(mem.used / (1024 * 1024), 1),
            "ram_total_mb": round(mem.total / (1024 * 1024), 1),
            "cpu_temp": cpu_temp,
            "camera_status": {
                "tracking_camera": "ONLINE" if cam_track_ok else "OFFLINE",
                "gate_camera": "ONLINE" if cam_gate_ok else "OFFLINE",
            },
        })

    @app.route("/api/parking")
    def api_parking():
        with web_state._lock:
            occ = web_state.occupancy.copy()
            pending_count = web_state.pending_sessions_count

        zone_summary = {"A": [0, 3], "B": [0, 3], "C": [0, 3], "D": [0, 3]}
        total_occupied = 0
        total_slots = len(occ) if occ else 12

        for slot_id, data in occ.items():
            z_id = data.get("zone_id", "A")
            if z_id in zone_summary:
                if data.get("occupied", False):
                    zone_summary[z_id][0] += 1
                    total_occupied += 1

        total_vacant = max(0, total_slots - total_occupied)

        return jsonify({
            "total_slots": total_slots,
            "total_occupied": total_occupied,
            "total_vacant": total_vacant,
            "pending_count": pending_count,
            "zone_summary": zone_summary,
            "slots": occ,
        })

    @app.route("/api/vehicle")
    @admin_api_required()
    def api_vehicle():
        with web_state._lock:
            tracks_data = web_state.tracks.copy()
            active_count = web_state.active_cars_count

        return jsonify({
            "active_cars_count": active_count,
            "tracks": tracks_data,
        })

    @app.route("/api/status")
    @admin_api_required()
    def api_status():
        with web_state._lock:
            msg = web_state.status_msg
            color_bgr = web_state.status_color
            barrier = web_state.barrier_status
            last_tx = web_state.last_transaction
            active_count = web_state.active_cars_count
            entry_barrier = web_state.entry_barrier_status
            exit_barrier = web_state.exit_barrier_status
            hw_enabled = web_state.hardware_enabled

        # Convert BGR tuple to HEX string
        hex_color = f"#{color_bgr[2]:02x}{color_bgr[1]:02x}{color_bgr[0]:02x}"

        return jsonify({
            "status_msg": msg,
            "status_color_hex": hex_color,
            "barrier_status": barrier,
            "entry_barrier": entry_barrier,
            "exit_barrier": exit_barrier,
            "hardware_enabled": hw_enabled,
            "last_transaction": last_tx,
            "active_cars_count": active_count,
        })

    @app.route("/api/sessions")
    @admin_api_required()
    def api_sessions():
        with web_state._lock:
            sessions = web_state.recent_sessions.copy()
        return jsonify({
            "recent_sessions": sessions,
        })

    @app.route("/api/admin/dashboard")
    @admin_api_required()
    def api_admin_dashboard():
        """Combined telemetry endpoint reducing Admin polling from 4 HTTP requests to 1."""
        cpu_usage = psutil.cpu_percent(interval=None)
        mem = psutil.virtual_memory()
        cpu_temp = get_cpu_temp()

        with web_state._lock:
            fps = web_state.fps
            cam_track_ok = web_state.cam_tracking_active
            cam_gate_ok = web_state.cam_gate_active
            occ = web_state.occupancy.copy()
            pending_count = web_state.pending_sessions_count
            msg = web_state.status_msg
            color_bgr = web_state.status_color
            barrier = web_state.barrier_status
            last_tx = web_state.last_transaction
            active_count = web_state.active_cars_count
            entry_barrier = web_state.entry_barrier_status
            exit_barrier = web_state.exit_barrier_status
            hw_enabled = web_state.hardware_enabled
            sessions = web_state.recent_sessions.copy()

        zone_summary = {"A": [0, 3], "B": [0, 3], "C": [0, 3], "D": [0, 3]}
        total_occupied = 0
        total_slots = len(occ) if occ else 12
        for data in occ.values():
            z_id = data.get("zone_id", "A")
            if z_id in zone_summary and data.get("occupied", False):
                zone_summary[z_id][0] += 1
                total_occupied += 1
        total_vacant = max(0, total_slots - total_occupied)
        hex_color = f"#{color_bgr[2]:02x}{color_bgr[1]:02x}{color_bgr[0]:02x}"

        return jsonify({
            "system": {
                "fps": round(fps, 1),
                "cpu_percent": round(cpu_usage, 1),
                "ram_percent": round(mem.percent, 1),
                "ram_used_mb": round(mem.used / (1024 * 1024), 1),
                "ram_total_mb": round(mem.total / (1024 * 1024), 1),
                "cpu_temp": cpu_temp,
                "camera_status": {
                    "tracking_camera": "ONLINE" if cam_track_ok else "OFFLINE",
                    "gate_camera": "ONLINE" if cam_gate_ok else "OFFLINE",
                },
            },
            "parking": {
                "total_slots": total_slots,
                "total_occupied": total_occupied,
                "total_vacant": total_vacant,
                "pending_count": pending_count,
                "zone_summary": zone_summary,
                "slots": occ,
            },
            "status": {
                "status_msg": msg,
                "status_color_hex": hex_color,
                "barrier_status": barrier,
                "entry_barrier": entry_barrier,
                "exit_barrier": exit_barrier,
                "hardware_enabled": hw_enabled,
                "last_transaction": last_tx,
                "active_cars_count": active_count,
            },
            "sessions": {
                "recent_sessions": sessions,
            },
        })

    @app.route("/api/find_car_by_face", methods=["POST"])
    def api_find_car_by_face():
        """Scan a face image captured from the web user's camera to locate their parked car."""
        frame, err = _decode_image_from_request()
        if err is not None:
            return jsonify({"success": False, "found": False, "error": err}), 400

        try:
            engine = _get_face_engine()
            database = _get_db()
        except Exception as e:
            return jsonify({"success": False, "found": False, "error": f"Lỗi khởi tạo AI nhận diện: {e}"}), 500

        with web_state._face_lock:
            faces = engine.analyze(frame)

        if not faces:
            return jsonify({
                "success": False,
                "found": False,
                "error": "Không phát hiện khuôn mặt trong ảnh. Vui lòng nhìn thẳng vào camera và chụp lại.",
            })

        min_size = getattr(engine, "min_face_size", getattr(config, "FACE_MIN_SIZE", 45))
        valid_faces = []
        for face in faces:
            x1, y1, x2, y2 = face.bbox.astype(int)
            if min(x2 - x1, y2 - y1) >= min_size:
                valid_faces.append(face)

        if len(valid_faces) > 1:
            return jsonify({
                "success": False,
                "found": False,
                "error": f"Phát hiện {len(valid_faces)} khuôn mặt trong ảnh. Vui lòng chỉ chụp 1 khuôn mặt.",
            })

        if len(valid_faces) == 0:
            return jsonify({
                "success": False,
                "found": False,
                "error": "Khuôn mặt quá nhỏ hoặc mờ. Vui lòng đưa mặt lại gần camera hơn.",
            })

        primary_face = valid_faces[0]
        try:
            query_emb = engine.get_embedding(primary_face)
        except ValueError as e:
            return jsonify({"success": False, "found": False, "error": f"Không trích xuất được đặc trưng khuôn mặt: {e}"})

        threshold = float(getattr(config, "FACE_MATCH_THRESHOLD", 0.45))
        matched_sessions = database.find_all_matching_faces_active(query_emb, threshold=threshold)

        if not matched_sessions:
            best_candidate = database.find_best_face_active(query_emb)
            best_score = round(float(best_candidate["score"]), 4) if best_candidate else 0.0
            return jsonify({
                "success": True,
                "found": False,
                "count": 0,
                "vehicles": [],
                "message": "Không tìm thấy xe đang gửi khớp với khuôn mặt này trong bãi.",
                "similarity": best_score,
                "threshold": threshold,
            })

        vehicles: List[Dict[str, Any]] = []
        for sess in matched_sessions:
            slot_info = _lookup_slot(sess["id"])
            elapsed_minutes = get_elapsed_minutes(sess["time_in"])
            estimated_fee = calculate_parking_fee(elapsed_minutes)
            vehicles.append({
                "session_id": sess["id"],
                "plate": sess["plate"],
                "person_name": sess["person_name"],
                "time_in": sess["time_in"],
                "slot_id": slot_info.get("slot_id"),
                "zone_id": slot_info.get("zone_id"),
                "slot_display": slot_info.get("slot_display", "Đang di chuyển / Chưa vào ô"),
                "track_id": slot_info.get("track_id"),
                "duration_minutes": round(elapsed_minutes, 2),
                "duration_hours": round(elapsed_minutes / 60.0, 2),
                "estimated_fee_vnd": estimated_fee,
                "similarity": round(float(sess["score"]), 4),
            })

        primary = vehicles[0]

        return jsonify({
            "success": True,
            "found": True,
            "count": len(vehicles),
            "vehicles": vehicles,
            "threshold": threshold,
            **primary,
        })

    @app.route("/api/action/<action_name>", methods=["POST"])
    @admin_api_required(always_enforce=True)
    def api_action(action_name: str):
        action_name = action_name.lower().strip()
        valid_actions = [
            "checkin",
            "checkout",
            "find_car",
            "open_entry_barrier",
            "open_exit_barrier",
            "close_barriers",
            "swap_cameras",
        ]
        if action_name not in valid_actions:
            return jsonify({"success": False, "error": f"Invalid action. Choice: {valid_actions}"}), 400

        web_state.push_action(action_name)
        return jsonify({"success": True, "message": f"Action '{action_name}' queued successfully."})

    def _execute_delete_vehicle(session_id: Optional[int], track_id: Optional[int]) -> Dict[str, Any]:
        del_fn = delete_vehicle_fn if delete_vehicle_fn is not None else web_state._delete_vehicle_fn
        if del_fn is not None:
            return del_fn(session_id, track_id)

        deleted_db = False
        if session_id is not None:
            database = _get_db()
            deleted_db = database.delete_session(int(session_id))
            with web_state._lock:
                web_state.recent_sessions = database.get_recent_sessions(limit=10)
                web_state.active_cars_count = database.active_count()

        removed_slot = False
        if track_id is not None or session_id is not None:
            with web_state._lock:
                for s_info in web_state.occupancy.values():
                    if (
                        (track_id is not None and s_info.get("vehicle_id") == track_id)
                        or (session_id is not None and s_info.get("session_id") == session_id)
                    ):
                        s_info["occupied"] = False
                        s_info["vehicle_id"] = None
                        s_info["session_id"] = None
                        s_info["plate"] = ""
                        removed_slot = True

        return {
            "deleted": deleted_db or removed_slot,
            "session_id": session_id,
            "deleted_db": deleted_db,
        }

    @app.route("/api/admin/sessions/<int:session_id>", methods=["DELETE"])
    @admin_api_required(always_enforce=True)
    def api_admin_delete_session(session_id: int):
        """Admin-only endpoint to delete a vehicle session and its parked data."""
        result = _execute_delete_vehicle(session_id=session_id, track_id=None)
        if not result.get("deleted"):
            return jsonify({"success": False, "error": f"Không tìm thấy dữ liệu phiên #{session_id}."}), 404
        return jsonify({
            "success": True,
            "message": f"Đã xóa phiên #{session_id} và dữ liệu xe liên quan.",
            **result,
        })

    @app.route("/api/admin/sessions/<int:session_id>/plate", methods=["PUT", "POST"])
    @admin_api_required(always_enforce=True)
    def api_admin_update_plate(session_id: int):
        """Admin-only endpoint to edit a session's license plate inline (double-click)."""
        payload = request.get_json(silent=True) or {}
        new_plate = str(payload.get("plate", "")).strip()
        if not new_plate:
            return jsonify({"success": False, "error": "Biển số mới không được để trống."}), 400

        upd_fn = update_plate_fn if update_plate_fn is not None else web_state._update_plate_fn
        try:
            if upd_fn is not None:
                res = upd_fn(session_id, new_plate)
            else:
                database = _get_db()
                res = database.update_plate(session_id, new_plate)
                with web_state._lock:
                    web_state.recent_sessions = database.get_recent_sessions(limit=10)
        except LookupError as e:
            return jsonify({"success": False, "error": str(e)}), 404
        except ValueError as e:
            return jsonify({"success": False, "error": str(e)}), 409

        return jsonify({
            "success": True,
            "message": f"Đã cập nhật biển số phiên #{session_id} thành '{res['plate']}'.",
            **res,
        })

    @app.route("/api/admin/sessions/<int:session_id>/approve_exit", methods=["POST"])
    @admin_api_required(always_enforce=True)
    def api_admin_approve_exit(session_id: int):
        """Admin-only endpoint to manually approve exit: close active session & open Exit Barrier."""
        approved_by = str(session.get("username") or "admin")
        approve_fn = (
            manual_approve_exit_fn
            if manual_approve_exit_fn is not None
            else web_state._manual_approve_exit_fn
        )

        try:
            if approve_fn is not None:
                res = approve_fn(session_id, approved_by)
            else:
                database = _get_db()
                sess = database.get_session_by_id(session_id)
                if not sess:
                    raise LookupError(f"Không tìm thấy phiên #{session_id}.")
                if int(sess.get("active", 0)) != 1:
                    raise ValueError(f"Phiên #{session_id} đã kết thúc trước đó.")
                close_res = database.close_session(session_id, match_score=None)
                web_state.push_action("open_exit_barrier")
                with web_state._lock:
                    web_state.recent_sessions = database.get_recent_sessions(limit=10)
                    web_state.active_cars_count = database.active_count()
                res = {
                    "session_id": session_id,
                    "plate": sess["plate"],
                    "approved_by": approved_by,
                    **close_res,
                }
        except LookupError as e:
            return jsonify({"success": False, "error": str(e)}), 404
        except ValueError as e:
            return jsonify({"success": False, "error": str(e)}), 400

        return jsonify({
            "success": True,
            "message": f"Đã duyệt mở cổng ra thủ công cho phiên #{session_id} ({res['plate']}).",
            **res,
        })

    @app.route("/api/admin/delete_vehicle", methods=["POST"])
    @admin_api_required(always_enforce=True)
    def api_admin_delete_vehicle():
        """Admin-only endpoint to delete a parked vehicle by session_id and/or track_id."""
        payload = request.get_json(silent=True) or {}
        raw_sid = payload.get("session_id")
        raw_tid = payload.get("track_id")

        try:
            session_id = int(raw_sid) if raw_sid not in (None, "", "null") else None
            track_id = int(raw_tid) if raw_tid not in (None, "", "null") else None
        except (ValueError, TypeError):
            return jsonify({"success": False, "error": "session_id hoặc track_id không hợp lệ."}), 400

        if session_id is None and track_id is None:
            return jsonify({"success": False, "error": "Cần cung cấp session_id hoặc track_id để xóa."}), 400

        result = _execute_delete_vehicle(session_id=session_id, track_id=track_id)
        if not result.get("deleted"):
            return jsonify({"success": False, "error": "Không tìm thấy dữ liệu xe cần xóa."}), 404

        return jsonify({
            "success": True,
            "message": "Đã xóa xe và dữ liệu xe đang đỗ thành công.",
            **result,
        })

    @app.route("/api/admin/stats")
    @admin_api_required(always_enforce=True)
    def api_admin_stats():
        """Admin-only parking statistics & trend data."""
        date_from = request.args.get("date_from", "").strip()
        date_to = request.args.get("date_to", "").strip()
        stats = _get_db().get_statistics(date_from=date_from, date_to=date_to)
        return jsonify({"success": True, "stats": stats})

    @app.route("/api/admin/sessions/search")
    @admin_api_required(always_enforce=True)
    def api_admin_sessions_search():
        """Admin-only search and filter over all parking sessions."""
        q = request.args.get("q", "").strip()
        status = request.args.get("status", "all").strip().lower()
        date_from = request.args.get("date_from", "").strip()
        date_to = request.args.get("date_to", "").strip()
        try:
            limit = max(1, min(1000, int(request.args.get("limit", 200))))
            offset = max(0, int(request.args.get("offset", 0)))
        except (ValueError, TypeError):
            limit, offset = 200, 0

        res = _get_db().search_sessions(
            query=q,
            status=status,
            date_from=date_from,
            date_to=date_to,
            limit=limit,
            offset=offset,
        )
        return jsonify({"success": True, **res})

    @app.route("/api/admin/export/csv")
    @admin_api_required(always_enforce=True)
    def api_admin_export_csv():
        """Export filtered parking sessions to UTF-8 BOM CSV file."""
        from web.export_utils import generate_sessions_csv

        q = request.args.get("q", "").strip()
        status = request.args.get("status", "all").strip().lower()
        date_from = request.args.get("date_from", "").strip()
        date_to = request.args.get("date_to", "").strip()

        res = _get_db().search_sessions(
            query=q,
            status=status,
            date_from=date_from,
            date_to=date_to,
            limit=10000,
            offset=0,
        )
        csv_bytes = generate_sessions_csv(res["sessions"])
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        return Response(
            csv_bytes,
            mimetype="text/csv; charset=utf-8",
            headers={
                "Content-Disposition": f'attachment; filename="parking_report_{ts}.csv"',
                "Cache-Control": "no-store",
            },
        )

    @app.route("/api/admin/export/excel")
    @admin_api_required(always_enforce=True)
    def api_admin_export_excel():
        """Export filtered parking sessions & summary statistics to native Excel (.xlsx)."""
        from web.export_utils import generate_sessions_xlsx

        q = request.args.get("q", "").strip()
        status = request.args.get("status", "all").strip().lower()
        date_from = request.args.get("date_from", "").strip()
        date_to = request.args.get("date_to", "").strip()

        database = _get_db()
        res = database.search_sessions(
            query=q,
            status=status,
            date_from=date_from,
            date_to=date_to,
            limit=10000,
            offset=0,
        )
        stats = database.get_statistics(date_from=date_from, date_to=date_to)
        xlsx_bytes = generate_sessions_xlsx(res["sessions"], stats=stats)
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        return Response(
            xlsx_bytes,
            mimetype="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            headers={
                "Content-Disposition": f'attachment; filename="parking_report_{ts}.xlsx"',
                "Cache-Control": "no-store",
            },
        )

    @app.route("/api/admin/shutdown", methods=["POST"])
    @admin_api_required(always_enforce=True)
    def api_admin_shutdown():
        """Admin-only endpoint to gracefully stop the Smart Parking program."""
        cb = shutdown_fn if shutdown_fn is not None else web_state._shutdown_fn
        if cb is not None:
            # Delay slightly so the HTTP 200 JSON response flushes cleanly before process teardown
            t = threading.Timer(0.25, cb)
            t.daemon = True
            t.start()
        else:
            web_state.push_action("shutdown")

        return jsonify({
            "success": True,
            "message": "Đã gửi lệnh tắt chương trình Smart Parking an toàn.",
        })

    @app.route("/api/admin/snapshots/<path:filename>")
    @admin_api_required(always_enforce=True)
    def api_admin_snapshot(filename: str):
        """Admin-only secure serving of check-in / check-out snapshot images."""
        import os
        safe_name = os.path.basename(filename)
        if not safe_name or safe_name != filename or ".." in filename:
            return jsonify({"success": False, "error": "Tên tệp ảnh không hợp lệ."}), 400

        snap_dir = Path(getattr(config, "SNAPSHOTS_DIR", config.BASE_DIR / "snapshots"))
        if not (snap_dir / safe_name).is_file():
            return jsonify({"success": False, "error": "Không tìm thấy ảnh đối chiếu."}), 404
        return send_from_directory(str(snap_dir), safe_name)

    @app.route("/certs/ca.crt")
    def download_local_ca():
        """Serve the public Local Root CA certificate for 1-click browser/phone HTTPS trust."""
        ca_cert_file = Path(getattr(config, "WEB_SSL_CA_CERT", config.BASE_DIR / "certs" / "local_ca.pem"))
        ca_key_file = Path(getattr(config, "WEB_SSL_CA_KEY", config.BASE_DIR / "certs" / "local_ca_key.pem"))
        cert_file = Path(getattr(config, "WEB_SSL_CERT", config.BASE_DIR / "certs" / "cert.pem"))
        key_file = Path(getattr(config, "WEB_SSL_KEY", config.BASE_DIR / "certs" / "key.pem"))

        if not ca_cert_file.exists():
            ensure_self_signed_cert(
                cert_file,
                key_file,
                ca_cert_path=ca_cert_file,
                ca_key_path=ca_key_file,
            )

        return Response(
            ca_cert_file.read_bytes(),
            mimetype="application/x-x509-ca-cert",
            headers={
                "Content-Disposition": 'attachment; filename="SmartParking-RootCA.crt"',
                "Cache-Control": "no-store",
            },
        )

    return app


def _get_local_ips() -> List[str]:
    """Discover non-loopback local IPv4 addresses to embed into self-signed cert SANs."""
    ips = set()
    try:
        hostname = socket.gethostname()
        for info in socket.getaddrinfo(hostname, None, socket.AF_INET):
            ips.add(info[4][0])
    except Exception:
        pass
    try:
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        sock.connect(("8.8.8.8", 80))
        ips.add(sock.getsockname()[0])
        sock.close()
    except Exception:
        pass
    try:
        for iface_addrs in psutil.net_if_addrs().values():
            for addr in iface_addrs:
                if addr.family == socket.AF_INET:
                    ip = addr.address
                    if ip and not ip.startswith(("127.", "169.254.")):
                        ips.add(ip)
    except Exception:
        pass
    return sorted(ip for ip in ips if not ip.startswith("127."))


def _get_local_dns_names(local_domain: Optional[str] = None) -> List[str]:
    """Build ordered list of local DNS names to embed into server TLS certificate SANs."""
    names = ["localhost"]
    custom = (local_domain or getattr(config, "WEB_LOCAL_DOMAIN", "smartparking.local") or "").strip().lower().rstrip(".")
    if custom:
        if not custom.endswith(".local") and "." not in custom:
            custom = f"{custom}.local"
        if custom not in names:
            names.append(custom)

    try:
        host = socket.gethostname().split(".")[0].strip().lower()
        if host:
            sys_local = f"{host}.local"
            if sys_local not in names:
                names.append(sys_local)
    except Exception:
        pass
    return names


def _ensure_local_ca(ca_cert_path: Path, ca_key_path: Path):
    """Load or create a persistent Local Root CA used to sign LAN HTTPS server certificates."""
    from cryptography import x509
    from cryptography.hazmat.primitives import hashes, serialization
    from cryptography.hazmat.primitives.asymmetric import rsa
    from cryptography.x509.oid import NameOID

    ca_cert_path = Path(ca_cert_path)
    ca_key_path = Path(ca_key_path)

    if ca_cert_path.exists() and ca_key_path.exists():
        try:
            ca_cert = x509.load_pem_x509_certificate(ca_cert_path.read_bytes())
            ca_key = serialization.load_pem_private_key(ca_key_path.read_bytes(), password=None)
            return ca_cert, ca_key
        except Exception:
            pass

    ca_cert_path.parent.mkdir(parents=True, exist_ok=True)
    ca_key_path.parent.mkdir(parents=True, exist_ok=True)

    ca_key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    ca_subject = x509.Name([
        x509.NameAttribute(NameOID.ORGANIZATION_NAME, "Pi5 Smart Parking"),
        x509.NameAttribute(NameOID.COMMON_NAME, "Pi5 Smart Parking Local Root CA"),
    ])

    now = datetime.now(timezone.utc)
    ca_cert = (
        x509.CertificateBuilder()
        .subject_name(ca_subject)
        .issuer_name(ca_subject)
        .public_key(ca_key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now - timedelta(days=1))
        .not_valid_after(now + timedelta(days=3650))
        .add_extension(x509.BasicConstraints(ca=True, path_length=0), critical=True)
        .add_extension(
            x509.KeyUsage(
                digital_signature=True,
                content_commitment=False,
                key_encipherment=False,
                data_encipherment=False,
                key_agreement=False,
                key_cert_sign=True,
                crl_sign=True,
                encipher_only=False,
                decipher_only=False,
            ),
            critical=True,
        )
        .add_extension(x509.SubjectKeyIdentifier.from_public_key(ca_key.public_key()), critical=False)
        .sign(ca_key, hashes.SHA256())
    )

    ca_key_path.write_bytes(
        ca_key.private_bytes(
            encoding=serialization.Encoding.PEM,
            format=serialization.PrivateFormat.TraditionalOpenSSL,
            encryption_algorithm=serialization.NoEncryption(),
        )
    )
    ca_cert_path.write_bytes(ca_cert.public_bytes(serialization.Encoding.PEM))
    return ca_cert, ca_key


def ensure_self_signed_cert(
    cert_path: Path,
    key_path: Path,
    ca_cert_path: Optional[Path] = None,
    ca_key_path: Optional[Path] = None,
    local_domain: Optional[str] = None,
) -> Tuple[str, str]:
    """
    Create or refresh a CA-signed LAN HTTPS server certificate covering localhost,
    mDNS .local domains (e.g. smartparking.local, <hostname>.local), and current LAN IPs.
    Re-signs automatically with the same Local Root CA if LAN IP or domain changes.
    """
    from cryptography import x509
    from cryptography.hazmat.primitives import hashes, serialization
    from cryptography.hazmat.primitives.asymmetric import rsa
    from cryptography.x509.oid import ExtendedKeyUsageOID, NameOID

    cert_path = Path(cert_path)
    key_path = Path(key_path)
    ca_cert_file = Path(ca_cert_path) if ca_cert_path is not None else cert_path.parent / "local_ca.pem"
    ca_key_file = Path(ca_key_path) if ca_key_path is not None else key_path.parent / "local_ca_key.pem"

    ca_cert, ca_key = _ensure_local_ca(ca_cert_file, ca_key_file)

    desired_dns = set(_get_local_dns_names(local_domain))
    desired_ips = {"127.0.0.1"} | set(_get_local_ips())

    # Reuse existing server cert only if signed by our Local CA and all current SANs match
    if cert_path.exists() and key_path.exists():
        try:
            existing = x509.load_pem_x509_certificate(cert_path.read_bytes())
            now = datetime.now(timezone.utc)
            if existing.issuer == ca_cert.subject and existing.not_valid_after_utc > now + timedelta(days=7):
                san_ext = existing.extensions.get_extension_for_class(x509.SubjectAlternativeName).value
                existing_dns = {d.lower() for d in san_ext.get_values_for_type(x509.DNSName)}
                existing_ips = {str(ip) for ip in san_ext.get_values_for_type(x509.IPAddress)}
                if desired_dns.issubset(existing_dns) and desired_ips.issubset(existing_ips):
                    return str(cert_path), str(key_path)
        except Exception:
            pass

    cert_path.parent.mkdir(parents=True, exist_ok=True)
    key_path.parent.mkdir(parents=True, exist_ok=True)

    server_key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    primary_cn = _get_local_dns_names(local_domain)[1] if len(_get_local_dns_names(local_domain)) > 1 else "localhost"
    subject = x509.Name([
        x509.NameAttribute(NameOID.ORGANIZATION_NAME, "Pi5 Smart Parking"),
        x509.NameAttribute(NameOID.COMMON_NAME, primary_cn),
    ])

    san_entries: List[x509.GeneralName] = [x509.DNSName(d) for d in sorted(desired_dns)]
    for ip_str in sorted(desired_ips):
        try:
            san_entries.append(x509.IPAddress(ipaddress.ip_address(ip_str)))
        except ValueError:
            pass

    now = datetime.now(timezone.utc)
    server_cert = (
        x509.CertificateBuilder()
        .subject_name(subject)
        .issuer_name(ca_cert.subject)
        .public_key(server_key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now - timedelta(days=1))
        .not_valid_after(now + timedelta(days=825))
        .add_extension(x509.BasicConstraints(ca=False, path_length=None), critical=True)
        .add_extension(
            x509.KeyUsage(
                digital_signature=True,
                content_commitment=False,
                key_encipherment=True,
                data_encipherment=False,
                key_agreement=False,
                key_cert_sign=False,
                crl_sign=False,
                encipher_only=False,
                decipher_only=False,
            ),
            critical=True,
        )
        .add_extension(x509.ExtendedKeyUsage([ExtendedKeyUsageOID.SERVER_AUTH]), critical=False)
        .add_extension(x509.SubjectAlternativeName(san_entries), critical=False)
        .add_extension(
            x509.AuthorityKeyIdentifier.from_issuer_public_key(ca_key.public_key()),
            critical=False,
        )
        .sign(ca_key, hashes.SHA256())
    )

    key_path.write_bytes(
        server_key.private_bytes(
            encoding=serialization.Encoding.PEM,
            format=serialization.PrivateFormat.TraditionalOpenSSL,
            encryption_algorithm=serialization.NoEncryption(),
        )
    )
    cert_path.write_bytes(server_cert.public_bytes(serialization.Encoding.PEM))
    return str(cert_path), str(key_path)


def run_web_server(host: str = "0.0.0.0", port: int = 5000, use_https: Optional[bool] = None):
    app = create_app()
    # Suppress verbose Flask default logging for performance
    import logging
    log = logging.getLogger("werkzeug")
    log.setLevel(logging.ERROR)

    enable_https = use_https if use_https is not None else getattr(config, "WEB_ENABLE_HTTPS", False)
    local_domain = getattr(config, "WEB_LOCAL_DOMAIN", "smartparking.local")
    ssl_ctx = None
    scheme = "http"

    if enable_https:
        cert_file = Path(getattr(config, "WEB_SSL_CERT", config.BASE_DIR / "certs" / "cert.pem"))
        key_file = Path(getattr(config, "WEB_SSL_KEY", config.BASE_DIR / "certs" / "key.pem"))
        ca_cert_file = Path(getattr(config, "WEB_SSL_CA_CERT", config.BASE_DIR / "certs" / "local_ca.pem"))
        ca_key_file = Path(getattr(config, "WEB_SSL_CA_KEY", config.BASE_DIR / "certs" / "local_ca_key.pem"))
        ssl_ctx = ensure_self_signed_cert(
            cert_file,
            key_file,
            ca_cert_path=ca_cert_file,
            ca_key_path=ca_key_file,
            local_domain=local_domain,
        )
        scheme = "https"

    # Start mDNS local domain advertisement if enabled
    access_urls: List[str] = []
    if getattr(config, "WEB_ENABLE_MDNS", True):
        try:
            from core.mdns_service import LocalMDNSService

            mdns = LocalMDNSService(domain=local_domain, port=port, use_https=enable_https)
            mdns.start()
            access_urls = mdns.get_access_urls()
        except Exception as e:
            print(f"[mDNS] Could not start local domain service: {e}")

    print(f"\n[Web Server] Running Dashboard on {scheme}://0.0.0.0:{port}")
    for url in access_urls:
        print(f"  -> {url}")
    if enable_https and access_urls:
        print(f"  -> Tải chứng chỉ Root CA (cài 1 lần để hết cảnh báo HTTPS): {access_urls[0]}/certs/ca.crt")
    app.run(host=host, port=port, debug=False, use_reloader=False, threaded=True, ssl_context=ssl_ctx)


def start_web_server_thread(
    host: str = "0.0.0.0",
    port: int = 5000,
    use_https: Optional[bool] = None,
) -> threading.Thread:
    thread = threading.Thread(target=run_web_server, args=(host, port, use_https), daemon=True)
    thread.start()
    return thread
