"""
Multi-threaded Camera Stream Manager with Auto-Reconnect.
Supports USB Webcams, Picamera2 (Raspberry Pi Camera Module v2/v3/HQ),
RTSP streams, and video files with minimal latency and automatic recovery
when a camera disconnects or drops frames.
"""

import os
import threading
import time
from typing import Dict, Any, Optional, Tuple, Union, List
import cv2
import numpy as np

import config


def _is_v4l_device_path(src: Union[int, str]) -> bool:
    """Return True if source is a Linux V4L2 device node or /dev/v4l symlink."""
    return isinstance(src, str) and src.startswith("/dev/")


class CameraStream:
    def __init__(
        self,
        source: Union[int, str] = 0,
        width: int = 640,
        height: int = 480,
        fps: int = 30,
        use_picamera2: bool = False,
        auto_reconnect: bool = True,
        reconnect_interval: Optional[float] = None,
        max_failures: Optional[int] = None,
    ):
        self.source = source
        self.actual_source: Union[int, str] = source
        self.width = width
        self.height = height
        self.fps = fps
        self.use_picamera2 = use_picamera2

        self.auto_reconnect = auto_reconnect
        self.reconnect_interval = float(
            reconnect_interval
            if reconnect_interval is not None
            else getattr(config, "CAMERA_RECONNECT_INTERVAL", 2.0)
        )
        self.max_failures = max(
            1,
            int(
                max_failures
                if max_failures is not None
                else getattr(config, "CAMERA_MAX_FAILURES_BEFORE_RECONNECT", 15)
            ),
        )

        # Detect local video file source (do not endlessly reconnect after EOF)
        self._is_file_source = (
            isinstance(source, str)
            and not source.isdigit()
            and not _is_v4l_device_path(source)
            and not source.lower().startswith(("rtsp://", "http://", "https://"))
        )

        self.cap = None
        self.picam2 = None
        self.frame: Optional[np.ndarray] = None
        self.ret: bool = False
        self.connected: bool = False
        self.reconnect_count: int = 0
        self.last_frame_time: float = 0.0
        self._consecutive_failures: int = 0

        self.stopped = False
        self.lock = threading.Lock()
        self.thread: Optional[threading.Thread] = None

        self._start_camera()

    def _interruptible_sleep(self, seconds: float) -> None:
        """Sleep in short slices so release() stops the thread promptly."""
        deadline = time.time() + max(0.0, seconds)
        while not self.stopped and time.time() < deadline:
            time.sleep(min(0.1, max(0.0, deadline - time.time())))

    def _close_capture(self) -> None:
        """Safely release underlying OpenCV or Picamera2 handles without stopping the worker thread."""
        if self.picam2 is not None:
            try:
                self.picam2.stop()
                self.picam2.close()
            except Exception:
                pass
            self.picam2 = None

        if self.cap is not None:
            try:
                self.cap.release()
            except Exception:
                pass
            self.cap = None

        with self.lock:
            self.connected = False
            self.ret = False

    def _build_candidate_sources(self, is_reconnect: bool) -> List[Union[int, str]]:
        """Build ordered list of device indices / paths / URIs to attempt opening."""
        src = self.source
        if isinstance(src, str) and src.isdigit():
            src = int(src)

        candidates: List[Union[int, str]] = []
        # For pinned /dev/v4l/by-id paths, always prefer the configured symlink first on reconnect
        # because Linux may assign a new /dev/videoN index after a USB unplug/replug.
        if _is_v4l_device_path(src):
            candidates.append(src)
            if is_reconnect and self.actual_source is not None and self.actual_source not in candidates:
                candidates.append(self.actual_source)
            return candidates

        if is_reconnect and self.actual_source is not None:
            candidates.append(self.actual_source)
        if src not in candidates:
            candidates.append(src)

        # During initial startup for non-zero integer webcam index, allow fallback scan
        if not is_reconnect and isinstance(src, int) and src != 0:
            for alt in [2, 4, 1, 3]:
                if alt not in candidates:
                    candidates.append(alt)

        return candidates

    def _configure_capture(self, cap: cv2.VideoCapture) -> None:
        """Apply consistent low-latency MJPG/resolution/FPS settings to any opened V4L2 capture."""
        try:
            cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        except Exception:
            pass
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        if self.fps and self.fps > 0:
            cap.set(cv2.CAP_PROP_FPS, self.fps)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    def _open_capture(self, is_reconnect: bool = False) -> bool:
        """Attempt to open Picamera2 or OpenCV VideoCapture."""
        self._close_capture()

        if self.use_picamera2:
            try:
                from picamera2 import Picamera2

                self.picam2 = Picamera2()
                cam_cfg = self.picam2.create_preview_configuration(
                    main={"size": (self.width, self.height), "format": "RGB888"}
                )
                self.picam2.configure(cam_cfg)
                self.picam2.start()
                with self.lock:
                    self.ret = True
                    self.connected = True
                    self.last_frame_time = time.time()
                print("[CameraStream] Picamera2 started successfully.")
                return True
            except Exception as e:
                print(f"[CameraStream] Picamera2 init failed: {e}. Falling back to OpenCV VideoCapture...")
                self.use_picamera2 = False

        candidates = self._build_candidate_sources(is_reconnect=is_reconnect)
        for candidate in candidates:
            if self.stopped:
                return False

            if isinstance(candidate, int):
                cap_test = cv2.VideoCapture(candidate, cv2.CAP_V4L2)
                if not cap_test.isOpened():
                    cap_test = cv2.VideoCapture(candidate)
            elif _is_v4l_device_path(candidate):
                if not os.path.exists(candidate):
                    continue
                resolved = os.path.realpath(candidate)
                cap_test = cv2.VideoCapture(resolved, cv2.CAP_V4L2)
                if not cap_test.isOpened():
                    cap_test = cv2.VideoCapture(candidate, cv2.CAP_V4L2)
                if not cap_test.isOpened():
                    cap_test = cv2.VideoCapture(resolved)
            else:
                cap_test = cv2.VideoCapture(candidate)

            if cap_test.isOpened():
                self._configure_capture(cap_test)

                ret, frame = cap_test.read()
                if ret and frame is not None:
                    self.cap = cap_test
                    self.actual_source = candidate
                    with self.lock:
                        self.ret = True
                        self.frame = frame
                        self.connected = True
                        self.last_frame_time = time.time()
                    action = "Reconnected to" if is_reconnect else "Successfully opened"
                    resolved_note = f" -> {os.path.realpath(candidate)}" if _is_v4l_device_path(candidate) else ""
                    print(f"[CameraStream] {action} video stream on camera source '{candidate}'{resolved_note}")
                    return True
                cap_test.release()

        # Final fallback to index 0 only on initial startup for integer sources
        if not is_reconnect and isinstance(self.source, int) and self.source != 0:
            print(f"[CameraStream] Requested source {self.source} unavailable. Attempting fallback to index 0...")
            cap0 = cv2.VideoCapture(0, cv2.CAP_V4L2)
            if not cap0.isOpened():
                cap0 = cv2.VideoCapture(0)
            if cap0.isOpened():
                self._configure_capture(cap0)
                ret, frame = cap0.read()
                if ret and frame is not None:
                    self.cap = cap0
                    self.actual_source = 0
                    with self.lock:
                        self.ret = True
                        self.frame = frame
                        self.connected = True
                        self.last_frame_time = time.time()
                    print("[CameraStream] Fallback opened video stream on camera source '0'")
                    return True
                cap0.release()

        if not is_reconnect:
            print(f"[CameraStream] WARNING: Could not open camera source '{self.source}'.")
        return False

    def _start_camera(self) -> None:
        opened = self._open_capture(is_reconnect=False)

        # Always start background capture thread if opened OR if auto_reconnect is enabled
        if opened or (self.auto_reconnect and not self._is_file_source):
            self.thread = threading.Thread(target=self._update_loop, daemon=True)
            self.thread.start()

    def _trigger_reconnect(self) -> None:
        """Close dead capture handle, wait reconnect_interval, and attempt reopening."""
        self._close_capture()
        if self.stopped:
            return
        self._interruptible_sleep(self.reconnect_interval)
        if self.stopped:
            return

        if self._open_capture(is_reconnect=True):
            self.reconnect_count += 1
            self._consecutive_failures = 0
            print(
                f"[CameraStream] Auto-reconnect succeeded for source '{self.actual_source}' "
                f"(total reconnects: {self.reconnect_count})."
            )

    def _update_loop(self) -> None:
        while not self.stopped:
            if self.use_picamera2:
                if self.picam2 is None:
                    if self.auto_reconnect:
                        self._trigger_reconnect()
                        continue
                    break

                try:
                    img_rgb = self.picam2.capture_array()
                    img_bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)
                    with self.lock:
                        self.frame = img_bgr
                        self.ret = True
                        self.connected = True
                        self.last_frame_time = time.time()
                    self._consecutive_failures = 0
                except Exception as e:
                    self._consecutive_failures += 1
                    with self.lock:
                        self.ret = False
                    if self.auto_reconnect and self._consecutive_failures >= self.max_failures:
                        print(
                            f"[CameraStream] Picamera2 signal lost ({self._consecutive_failures} failures: {e}). "
                            f"Reconnecting in {self.reconnect_interval}s..."
                        )
                        self._trigger_reconnect()
                        continue
                time.sleep(1.0 / max(1, self.fps))
                continue

            # OpenCV capture path
            if self.cap is None or not self.cap.isOpened():
                if self.auto_reconnect and not self._is_file_source:
                    self._trigger_reconnect()
                    continue
                with self.lock:
                    self.ret = False
                    self.connected = False
                break

            try:
                ret, frame = self.cap.read()
            except Exception:
                ret, frame = False, None

            if ret and frame is not None:
                self._consecutive_failures = 0
                with self.lock:
                    self.ret = True
                    self.frame = frame
                    self.connected = True
                    self.last_frame_time = time.time()
            else:
                self._consecutive_failures += 1
                with self.lock:
                    self.ret = False

                if self._is_file_source:
                    # Video file reached EOF
                    time.sleep(0.01)
                    continue

                if self.auto_reconnect and self._consecutive_failures >= self.max_failures:
                    print(
                        f"[CameraStream] Lost signal on camera '{self.actual_source}' "
                        f"({self._consecutive_failures} consecutive failures). "
                        f"Reconnecting in {self.reconnect_interval}s..."
                    )
                    self._trigger_reconnect()
                else:
                    time.sleep(0.02)

    def is_opened(self) -> bool:
        """Check if camera stream is currently connected and opened."""
        if self.use_picamera2:
            return self.picam2 is not None and self.connected
        return self.cap is not None and self.cap.isOpened() and self.connected

    def read(self) -> Tuple[bool, Optional[np.ndarray]]:
        """Get the most recent frame."""
        with self.lock:
            if self.frame is not None:
                return self.ret, self.frame.copy()
            return self.ret, None

    def get_status(self) -> Dict[str, Any]:
        """Return live health & reconnect telemetry for diagnostics."""
        with self.lock:
            age = round(time.time() - self.last_frame_time, 2) if self.last_frame_time > 0 else None
            return {
                "source": self.source,
                "actual_source": self.actual_source,
                "connected": self.connected,
                "ret": self.ret,
                "reconnect_count": self.reconnect_count,
                "consecutive_failures": self._consecutive_failures,
                "last_frame_age_s": age,
            }

    def release(self) -> None:
        """Stop background capture and release resources."""
        self.stopped = True
        if self.thread is not None and self.thread.is_alive():
            self.thread.join(timeout=1.5)
        self._close_capture()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.release()
