"""
Flask Web Dashboard & API Server for Smart Parking System (Raspberry Pi 5).
Operates asynchronously using thread-safe shared state.
"""

import base64
import binascii
from datetime import datetime, timedelta, timezone
import io
import ipaddress
from pathlib import Path
import socket
import threading
import time
from typing import Dict, Any, List, Optional, Tuple, Callable
import cv2
import numpy as np
from flask import Flask, render_template, Response, jsonify, request
import psutil

import config
from database import ParkingDatabase, calculate_parking_fee, get_elapsed_minutes


class WebState:
    """Thread-safe state container for Web Server <-> AI Engine communication."""

    def __init__(self):
        self._lock = threading.Lock()

        # Raw frame buffers (numpy BGR arrays for WebRTC / zero re-encoding)
        self.tracking_frame_raw: Optional[np.ndarray] = None
        self.gate_frame_raw: Optional[np.ndarray] = None

        # Frame buffers (JPEG bytes for MJPEG fallback)
        self.tracking_frame_jpeg: Optional[bytes] = None
        self.gate_frame_jpeg: Optional[bytes] = None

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
        self._face_lock: threading.Lock = threading.Lock()

    def register_services(
        self,
        db: Optional[ParkingDatabase] = None,
        face_engine: Optional[Any] = None,
        slot_lookup_fn: Optional[Callable[[int], Dict[str, Any]]] = None,
        face_lock: Optional[threading.Lock] = None,
    ) -> None:
        """Register shared DB, FaceEngine, and slot lookup callback from main engine."""
        with self._service_lock:
            if db is not None:
                self._db = db
            if face_engine is not None:
                self._face_engine = face_engine
            if slot_lookup_fn is not None:
                self._slot_lookup_fn = slot_lookup_fn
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
        """Find current parking slot for a session via registered callback or cached occupancy."""
        if self._slot_lookup_fn is not None:
            return self._slot_lookup_fn(session_id)

        return {
            "slot_id": None,
            "zone_id": None,
            "slot_display": "Đang di chuyển / Chưa vào ô",
            "track_id": None,
        }

    def update_frames(self, tracking_frame: Optional[np.ndarray], gate_frame: Optional[np.ndarray]) -> None:
        """Update shared raw frames (for WebRTC) and encode JPEG (for MJPEG fallback)."""
        quality = getattr(config, "WEB_STREAM_QUALITY", 70)
        encode_param = [int(cv2.IMWRITE_JPEG_QUALITY), quality]

        track_bytes = None
        if tracking_frame is not None and tracking_frame.size > 0:
            ret, buf = cv2.imencode(".jpg", tracking_frame, encode_param)
            if ret:
                track_bytes = buf.tobytes()

        gate_bytes = None
        if gate_frame is not None and gate_frame.size > 0:
            ret, buf = cv2.imencode(".jpg", gate_frame, encode_param)
            if ret:
                gate_bytes = buf.tobytes()

        with self._lock:
            if tracking_frame is not None and tracking_frame.size > 0:
                self.tracking_frame_raw = tracking_frame
                self.cam_tracking_active = True
            if gate_frame is not None and gate_frame.size > 0:
                self.gate_frame_raw = gate_frame
                self.cam_gate_active = True
            if track_bytes:
                self.tracking_frame_jpeg = track_bytes
            if gate_bytes:
                self.gate_frame_jpeg = gate_bytes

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

    def get_tracking_jpeg(self) -> Optional[bytes]:
        with self._lock:
            return self.tracking_frame_jpeg

    def get_gate_jpeg(self) -> Optional[bytes]:
        with self._lock:
            return self.gate_frame_jpeg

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
) -> Flask:
    app = Flask(__name__)

    def _get_db() -> ParkingDatabase:
        return db if db is not None else web_state.get_db()

    def _get_face_engine() -> Any:
        return face_engine if face_engine is not None else web_state.get_face_engine()

    def _lookup_slot(session_id: int) -> Dict[str, Any]:
        if slot_lookup_fn is not None:
            return slot_lookup_fn(session_id)
        return web_state.lookup_slot(session_id)

    @app.route("/")
    def index():
        return render_template("index.html")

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
    def video_feed_tracking():
        return Response(
            mjpeg_generator("tracking"),
            mimetype="multipart/x-mixed-replace; boundary=frame",
        )

    @app.route("/video_feed/gate")
    def video_feed_gate():
        return Response(
            mjpeg_generator("gate"),
            mimetype="multipart/x-mixed-replace; boundary=frame",
        )

    @app.route("/webrtc/offer", methods=["POST"])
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
    def api_vehicle():
        with web_state._lock:
            tracks_data = web_state.tracks.copy()
            active_count = web_state.active_cars_count

        return jsonify({
            "active_cars_count": active_count,
            "tracks": tracks_data,
        })

    @app.route("/api/status")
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
    def api_sessions():
        with web_state._lock:
            sessions = web_state.recent_sessions.copy()
        return jsonify({
            "recent_sessions": sessions,
            "rate_per_hour": getattr(config, "PARKING_FEE_PER_HOUR", 4000),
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

        session = database.find_best_face_active(query_emb)
        threshold = float(getattr(config, "FACE_MATCH_THRESHOLD", 0.45))

        if session is None or session.get("score", 0.0) < threshold:
            best_score = round(float(session["score"]), 4) if session else 0.0
            return jsonify({
                "success": True,
                "found": False,
                "message": "Không tìm thấy xe đang gửi khớp với khuôn mặt này trong bãi.",
                "similarity": best_score,
                "threshold": threshold,
            })

        slot_info = _lookup_slot(session["id"])
        elapsed_minutes = get_elapsed_minutes(session["time_in"])
        fee_info = calculate_parking_fee(elapsed_minutes)

        return jsonify({
            "success": True,
            "found": True,
            "session_id": session["id"],
            "plate": session["plate"],
            "person_name": session["person_name"],
            "time_in": session["time_in"],
            "slot_id": slot_info.get("slot_id"),
            "zone_id": slot_info.get("zone_id"),
            "slot_display": slot_info.get("slot_display", "Đang di chuyển / Chưa vào ô"),
            "track_id": slot_info.get("track_id"),
            "duration_minutes": fee_info["duration_minutes"],
            "duration_hours": fee_info["duration_hours"],
            "fee_vnd": fee_info["fee_vnd"],
            "rate_per_hour": fee_info["rate_per_hour"],
            "similarity": round(float(session["score"]), 4),
            "threshold": threshold,
        })

    @app.route("/api/calculate_fee", methods=["GET", "POST"])
    def api_calculate_fee():
        """Calculate parking fee using formula: hours * 4000 VND."""
        payload = request.get_json(silent=True) or {}
        if request.method == "GET":
            payload = request.args.to_dict()

        rate = int(getattr(config, "PARKING_FEE_PER_HOUR", 4000))
        session_id = payload.get("session_id")
        plate = payload.get("plate")
        hours = payload.get("hours")
        duration_minutes = payload.get("duration_minutes")
        time_in = payload.get("time_in")
        time_out = payload.get("time_out")

        if session_id is not None and str(session_id).strip() != "":
            try:
                sess = _get_db().get_session_by_id(int(session_id))
            except (ValueError, TypeError):
                return jsonify({"success": False, "error": "session_id không hợp lệ."}), 400
            if not sess:
                return jsonify({"success": False, "error": f"Không tìm thấy phiên #{session_id}."}), 404
            return jsonify({
                "success": True,
                "source": "session",
                "session_id": sess["id"],
                "plate": sess["plate"],
                "time_in": sess["time_in"],
                "time_out": sess["time_out"],
                "active": sess["active"],
                "duration_minutes": sess.get("current_duration_minutes") if sess["active"] == 1 else sess.get("duration_minutes", 0.0),
                "duration_hours": sess["duration_hours"],
                "rate_per_hour": rate,
                "fee_vnd": sess["fee_vnd"],
                "is_estimated": sess.get("is_estimated", False),
                "formula": f"số giờ × {rate:,} VND".replace(",", "."),
            })

        if plate is not None and str(plate).strip() != "":
            sess = _get_db().find_active_by_plate(str(plate))
            if not sess:
                return jsonify({"success": False, "error": f"Không tìm thấy xe đang gửi có biển số '{plate}'."}), 404
            elapsed_min = get_elapsed_minutes(sess["time_in"])
            fee_info = calculate_parking_fee(elapsed_min, rate_per_hour=rate)
            return jsonify({
                "success": True,
                "source": "plate",
                "session_id": sess["id"],
                "plate": sess["plate"],
                "time_in": sess["time_in"],
                "active": 1,
                "is_estimated": True,
                "formula": f"số giờ × {rate:,} VND".replace(",", "."),
                **fee_info,
            })

        if time_in and time_out:
            parsed_min = None
            for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%dT%H:%M", "%Y-%m-%d %H:%M", "%H:%M:%S", "%H:%M"):
                try:
                    t1 = datetime.strptime(str(time_in).strip(), fmt)
                    t2 = datetime.strptime(str(time_out).strip(), fmt)
                    diff_sec = (t2 - t1).total_seconds()
                    if diff_sec < 0 and fmt in ("%H:%M:%S", "%H:%M"):
                        diff_sec += 86400
                    if diff_sec < 0:
                        return jsonify({"success": False, "error": "Thời gian ra phải sau thời gian vào."}), 400
                    parsed_min = diff_sec / 60.0
                    break
                except ValueError:
                    continue
            if parsed_min is None:
                return jsonify({"success": False, "error": "Định dạng time_in/time_out không hợp lệ."}), 400
            fee_info = calculate_parking_fee(parsed_min, rate_per_hour=rate)
            return jsonify({
                "success": True,
                "source": "time_range",
                "formula": f"số giờ × {rate:,} VND".replace(",", "."),
                **fee_info,
            })

        if hours is not None and str(hours).strip() != "":
            try:
                hrs_val = float(hours)
            except (ValueError, TypeError):
                return jsonify({"success": False, "error": "Giá trị số giờ không hợp lệ."}), 400
            if hrs_val < 0:
                return jsonify({"success": False, "error": "Số giờ không được âm."}), 400
            fee_info = calculate_parking_fee(hrs_val * 60.0, rate_per_hour=rate)
            return jsonify({
                "success": True,
                "source": "hours",
                "formula": f"số giờ × {rate:,} VND".replace(",", "."),
                **fee_info,
            })

        if duration_minutes is not None and str(duration_minutes).strip() != "":
            try:
                min_val = float(duration_minutes)
            except (ValueError, TypeError):
                return jsonify({"success": False, "error": "Giá trị số phút không hợp lệ."}), 400
            if min_val < 0:
                return jsonify({"success": False, "error": "Số phút không được âm."}), 400
            fee_info = calculate_parking_fee(min_val, rate_per_hour=rate)
            return jsonify({
                "success": True,
                "source": "minutes",
                "formula": f"số giờ × {rate:,} VND".replace(",", "."),
                **fee_info,
            })

        return jsonify({
            "success": False,
            "error": "Vui lòng cung cấp hours, duration_minutes, time_in & time_out, session_id hoặc plate.",
        }), 400

    @app.route("/api/action/<action_name>", methods=["POST"])
    def api_action(action_name: str):
        action_name = action_name.lower().strip()
        valid_actions = [
            "checkin",
            "checkout",
            "find_car",
            "open_entry_barrier",
            "open_exit_barrier",
            "close_barriers",
        ]
        if action_name not in valid_actions:
            return jsonify({"success": False, "error": f"Invalid action. Choice: {valid_actions}"}), 400

        web_state.push_action(action_name)
        return jsonify({"success": True, "message": f"Action '{action_name}' queued successfully."})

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
    return sorted(ip for ip in ips if not ip.startswith("127."))


def ensure_self_signed_cert(cert_path: Path, key_path: Path) -> Tuple[str, str]:
    """Create a persistent self-signed SSL certificate for LAN HTTPS access."""
    cert_path = Path(cert_path)
    key_path = Path(key_path)
    if cert_path.exists() and key_path.exists():
        return str(cert_path), str(key_path)

    cert_path.parent.mkdir(parents=True, exist_ok=True)
    key_path.parent.mkdir(parents=True, exist_ok=True)

    from cryptography import x509
    from cryptography.hazmat.primitives import hashes, serialization
    from cryptography.hazmat.primitives.asymmetric import rsa
    from cryptography.x509.oid import NameOID

    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    subject = issuer = x509.Name([
        x509.NameAttribute(NameOID.COMMON_NAME, "Pi5-Smart-Parking"),
    ])

    san_entries: List[x509.GeneralName] = [
        x509.DNSName("localhost"),
        x509.IPAddress(ipaddress.ip_address("127.0.0.1")),
    ]
    for ip_str in _get_local_ips():
        try:
            san_entries.append(x509.IPAddress(ipaddress.ip_address(ip_str)))
        except ValueError:
            pass

    now = datetime.now(timezone.utc)
    cert = (
        x509.CertificateBuilder()
        .subject_name(subject)
        .issuer_name(issuer)
        .public_key(key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now - timedelta(days=1))
        .not_valid_after(now + timedelta(days=825))
        .add_extension(x509.SubjectAlternativeName(san_entries), critical=False)
        .sign(key, hashes.SHA256())
    )

    with open(key_path, "wb") as f:
        f.write(
            key.private_bytes(
                encoding=serialization.Encoding.PEM,
                format=serialization.PrivateFormat.TraditionalOpenSSL,
                encryption_algorithm=serialization.NoEncryption(),
            )
        )

    with open(cert_path, "wb") as f:
        f.write(cert.public_bytes(serialization.Encoding.PEM))

    return str(cert_path), str(key_path)


def run_web_server(host: str = "0.0.0.0", port: int = 5000, use_https: Optional[bool] = None):
    app = create_app()
    # Suppress verbose Flask default logging for performance
    import logging
    log = logging.getLogger("werkzeug")
    log.setLevel(logging.ERROR)

    enable_https = use_https if use_https is not None else getattr(config, "WEB_ENABLE_HTTPS", False)
    ssl_ctx = None
    scheme = "http"
    if enable_https:
        cert_file = getattr(config, "WEB_SSL_CERT", config.BASE_DIR / "certs" / "cert.pem")
        key_file = getattr(config, "WEB_SSL_KEY", config.BASE_DIR / "certs" / "key.pem")
        ssl_ctx = ensure_self_signed_cert(cert_file, key_file)
        scheme = "https"

    print(f"\n[Web Server] Running Dashboard on {scheme}://0.0.0.0:{port} (Access via {scheme}://<PI_IP>:{port})")
    app.run(host=host, port=port, debug=False, use_reloader=False, threaded=True, ssl_context=ssl_ctx)


def start_web_server_thread(
    host: str = "0.0.0.0",
    port: int = 5000,
    use_https: Optional[bool] = None,
) -> threading.Thread:
    thread = threading.Thread(target=run_web_server, args=(host, port, use_https), daemon=True)
    thread.start()
    return thread
