"""
Interactive 4-Corner Per-Zone Perspective ROI Calibrator for Smart Parking System.
Allows dragging the 4 corners of each Parking Zone (A, B, C, D) independently to match
fisheye/perspective distortion on the physical parking model, then subdivides each zone
into 3 perspective-accurate slots (A1..D3) with zero runtime CPU overhead.
"""

import argparse
import os
import re
import time
from typing import Dict, List, Optional, Tuple
import cv2
import numpy as np

import config
from core.camera_stream import CameraStream


ZONE_NAMES = {
    "A": "Khu A (Trái Trên)",
    "B": "Khu B (Phải Trên)",
    "C": "Khu C (Trái Dưới)",
    "D": "Khu D (Phải Dưới)",
}

ZONE_COLORS = {
    "A": (0, 255, 0),
    "B": (0, 220, 255),
    "C": (255, 200, 0),
    "D": (255, 120, 255),
}


def subdivide_zone_quad(quad: List[List[int]], num_slots: int = 3) -> List[List[List[int]]]:
    """
    Subdivide a 4-corner zone polygon [TL, TR, BR, BL] into `num_slots` perspective-correct
    sub-polygons using homography (handles camera tilt and mild fisheye distortion accurately).
    """
    dst_pts = np.array(quad, dtype=np.float32)
    src_unit = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]], dtype=np.float32)
    H = cv2.getPerspectiveTransform(src_unit, dst_pts)

    slots: List[List[List[int]]] = []
    for i in range(num_slots):
        u0 = i / float(num_slots)
        u1 = (i + 1) / float(num_slots)
        unit_poly = np.array([[[u0, 0.0], [u1, 0.0], [u1, 1.0], [u0, 1.0]]], dtype=np.float32)
        mapped = cv2.perspectiveTransform(unit_poly, H)[0]
        slots.append([[int(round(pt[0])), int(round(pt[1]))] for pt in mapped])
    return slots


def build_zones_from_quads(zone_quads: Dict[str, List[List[int]]]) -> Dict[str, Dict]:
    """Build full PARKING_ZONES dictionary from 4-corner quads for zones A, B, C, D."""
    zones = {}
    for z_id in ("A", "B", "C", "D"):
        quad = zone_quads[z_id]
        sub_polys = subdivide_zone_quad(quad, num_slots=3)
        zones[z_id] = {
            "name": ZONE_NAMES[z_id],
            "slots": {
                f"{z_id}1": sub_polys[0],
                f"{z_id}2": sub_polys[1],
                f"{z_id}3": sub_polys[2],
            },
        }
    return zones


def load_zone_quads_from_config() -> Tuple[Dict[str, List[List[int]]], int]:
    """Extract current 4-corner quads [TL, TR, BR, BL] for zones A..D from config.PARKING_ZONES."""
    quads: Dict[str, List[List[int]]] = {}
    cfg_zones = getattr(config, "PARKING_ZONES", {})

    for z_id in ("A", "B", "C", "D"):
        slots = cfg_zones.get(z_id, {}).get("slots", {})
        s1 = slots.get(f"{z_id}1")
        s3 = slots.get(f"{z_id}3")
        if s1 and s3 and len(s1) == 4 and len(s3) == 4:
            quads[z_id] = [
                [int(s1[0][0]), int(s1[0][1])],  # TL
                [int(s3[1][0]), int(s3[1][1])],  # TR
                [int(s3[2][0]), int(s3[2][1])],  # BR
                [int(s1[3][0]), int(s1[3][1])],  # BL
            ]
        else:
            # Sensible fallback defaults for 640x480
            defaults = {
                "A": [[77, 147], [255, 147], [255, 234], [77, 234]],
                "B": [[395, 147], [574, 147], [574, 234], [395, 234]],
                "C": [[77, 352], [255, 352], [255, 440], [77, 440]],
                "D": [[395, 352], [574, 352], [574, 440], [395, 440]],
            }
            quads[z_id] = [pt[:] for pt in defaults[z_id]]

    crossing_y = int(getattr(config, "CROSSING_LINE_Y", 147))
    return quads, crossing_y


def compute_proportional_layout(x1: int, y1: int, x2: int, y2: int):
    """Legacy helper: compute proportional rectangular layout from outer [x1, y1, x2, y2]."""
    w = max(10, x2 - x1)
    h = max(10, y2 - y1)
    top_y2 = int(y1 + 0.30 * h)
    bot_y1 = int(y2 - 0.30 * h)
    left_x2 = int(x1 + 0.36 * w)
    right_x1 = int(x2 - 0.36 * w)

    quads = {
        "A": [[x1, y1], [left_x2, y1], [left_x2, top_y2], [x1, top_y2]],
        "B": [[right_x1, y1], [x2, y1], [x2, top_y2], [right_x1, top_y2]],
        "C": [[x1, bot_y1], [left_x2, bot_y1], [left_x2, y2], [x1, y2]],
        "D": [[right_x1, bot_y1], [x2, bot_y1], [x2, y2], [right_x1, y2]],
    }
    return build_zones_from_quads(quads), y1


def save_to_config_file(zones: Dict, crossing_y: int, cfg_path: Optional[str] = None) -> bool:
    """Update config.py directly with the calibrated 4-corner perspective parking slots."""
    target_path = cfg_path or os.path.join(os.path.dirname(__file__), "config.py")
    if not os.path.exists(target_path):
        print(f"[Error] config.py not found at {target_path}")
        return False

    with open(target_path, "r", encoding="utf-8") as f:
        content = f.read()

    zones_str = "PARKING_ZONES = {\n"
    for z_id, z_data in zones.items():
        zones_str += f'    "{z_id}": {{\n'
        zones_str += f'        "name": "{z_data["name"]}",\n'
        zones_str += '        "slots": {\n'
        for s_id, pts in z_data["slots"].items():
            zones_str += f'            "{s_id}": {pts},\n'
        zones_str += "        },\n    },\n"
    zones_str += "}"

    content = re.sub(r"CROSSING_LINE_Y\s*=\s*\d+", f"CROSSING_LINE_Y = {int(crossing_y)}", content)
    new_content, count = re.subn(
        r"PARKING_ZONES\s*=\s*\{.*?\n\}(?=\n\n# Legacy)",
        zones_str,
        content,
        flags=re.DOTALL,
    )
    if count == 0:
        new_content = re.sub(r"PARKING_ZONES\s*=\s*\{.*?\n\}", zones_str, content, flags=re.DOTALL)

    with open(target_path, "w", encoding="utf-8") as f:
        f.write(new_content)

    print("\n[SUCCESS] Đã lưu tọa độ 4 góc từng Khu (A..D) & 12 ô đỗ vào config.py!")
    print(f"  - CROSSING_LINE_Y = {int(crossing_y)}")
    return True


def main():
    parser = argparse.ArgumentParser(description="4-Corner Per-Zone Perspective Parking ROI Calibrator")
    parser.add_argument("-s", "--source", default="", help="Camera index or image/video file path")
    args = parser.parse_args()

    cam_src = args.source if args.source else getattr(config, "TRACKING_CAMERA_SOURCE", config.CAMERA_SOURCE)

    camera = None
    frame = None
    if isinstance(cam_src, str) and (cam_src.lower().endswith(".jpg") or cam_src.lower().endswith(".png")):
        frame = cv2.imread(cam_src)
        if frame is not None and (frame.shape[1] != 640 or frame.shape[0] != 480):
            frame = cv2.resize(frame, (640, 480))
    else:
        print(f"[Init] Đang mở camera stream từ nguồn: {cam_src}...")
        camera = CameraStream(
            source=cam_src,
            width=config.CAMERA_WIDTH,
            height=config.CAMERA_HEIGHT,
            fps=config.CAMERA_FPS,
            use_picamera2=config.USE_PICAMERA2,
        )
        if not camera.is_opened():
            print(f"[Error] Không thể mở camera source {cam_src}")
            return

        for _ in range(25):
            ret, frame = camera.read()
            if ret and frame is not None:
                break
            time.sleep(0.02)

    if frame is None and camera is None:
        print("[Error] Failed to capture frame.")
        return

    h, w = (480, 640) if frame is None else frame.shape[:2]

    zone_quads, crossing_y = load_zone_quads_from_config()

    drag_mode: Optional[str] = None   # "corner" | "zone" | "line"
    drag_zone: Optional[str] = None
    drag_corner_idx: int = -1
    drag_last_pt: Tuple[int, int] = (0, 0)
    hover_target: Optional[Tuple[str, int]] = None
    save_flash_until: float = 0.0

    print("\n=====================================================================")
    print("  CÔNG CỤ CĂN CHỈNH 4 GÓC TỪNG KHU (KHẮC PHỤC LỆCH FISHEYE / GÓC CAM)")
    print("=====================================================================")
    print("  - KÉO CHẤM TRÒN GÓC : Kéo từng góc (4 góc / khu) bám khít vạch trắng")
    print("  - KÉO TRONG Ô KHU   : Di chuyển toàn bộ khu A / B / C / D")
    print("  - KÉO VẠCH VÀNG     : Di chuyển vạch CROSSING_LINE_Y lên/xuống")
    print("  - Phím [L]          : Tự căn CROSSING_LINE_Y theo mép trên Khu A & B")
    print("  - Phím [S]          : LƯU 12 ô tứ giác chuẩn phối cảnh vào config.py")
    print("  - Phím [R]          : Tải lại tọa độ đang lưu trong config.py")
    print("  - Phím [Q] / ESC    : Thoát\n")

    def find_nearest_corner(mx: int, my: int, radius: int = 14) -> Optional[Tuple[str, int]]:
        best = None
        best_dist = float(radius)
        for z_id in ("A", "B", "C", "D"):
            for idx, (px, py) in enumerate(zone_quads[z_id]):
                dist = float(np.hypot(mx - px, my - py))
                if dist <= best_dist:
                    best_dist = dist
                    best = (z_id, idx)
        return best

    def mouse_callback(event, x, y, _flags, _param):
        nonlocal drag_mode, drag_zone, drag_corner_idx, drag_last_pt, hover_target, crossing_y
        x = max(0, min(w - 1, x))
        y = max(0, min(h - 1, y))

        if event == cv2.EVENT_MOUSEMOVE:
            if drag_mode == "corner" and drag_zone is not None:
                zone_quads[drag_zone][drag_corner_idx] = [x, y]
            elif drag_mode == "zone" and drag_zone is not None:
                dx = x - drag_last_pt[0]
                dy = y - drag_last_pt[1]
                for pt in zone_quads[drag_zone]:
                    pt[0] = max(0, min(w - 1, pt[0] + dx))
                    pt[1] = max(0, min(h - 1, pt[1] + dy))
                drag_last_pt = (x, y)
            elif drag_mode == "line":
                crossing_y = max(20, min(h - 40, y))
            else:
                hover_target = find_nearest_corner(x, y)

        elif event == cv2.EVENT_LBUTTONDOWN:
            hit = find_nearest_corner(x, y)
            if hit is not None:
                drag_mode = "corner"
                drag_zone, drag_corner_idx = hit
                return

            # Check if clicking inside one of the 4 zones to move the whole zone
            for z_id in ("A", "B", "C", "D"):
                poly = np.array(zone_quads[z_id], dtype=np.int32)
                if cv2.pointPolygonTest(poly, (float(x), float(y)), False) >= 0:
                    drag_mode = "zone"
                    drag_zone = z_id
                    drag_last_pt = (x, y)
                    return

            # Check if clicking near the horizontal crossing line
            if abs(y - crossing_y) <= 10:
                drag_mode = "line"

        elif event == cv2.EVENT_LBUTTONUP:
            drag_mode = None
            drag_zone = None
            drag_corner_idx = -1

    win_name = "4-Corner Perspective ROI Calibrator (A..D)"
    cv2.namedWindow(win_name, cv2.WINDOW_AUTOSIZE)
    cv2.setMouseCallback(win_name, mouse_callback)

    try:
        while True:
            if camera is not None:
                ret, live_frame = camera.read()
                if not ret or live_frame is None:
                    time.sleep(0.01)
                    continue
                frame = live_frame

            display = frame.copy()
            zones = build_zones_from_quads(zone_quads)

            # 1. Draw Horizontal Crossing Line
            cv2.line(display, (0, crossing_y), (w, crossing_y), (0, 255, 255), 2, cv2.LINE_AA)
            cv2.putText(
                display,
                f"CROSSING_LINE_Y = {crossing_y}",
                (10, max(20, crossing_y - 8)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.48,
                (0, 255, 255),
                1,
                cv2.LINE_AA,
            )

            # 2. Draw 12 Perspective Parking Slots & 16 Draggable Zone Corners
            for z_id in ("A", "B", "C", "D"):
                color = ZONE_COLORS[z_id]
                for s_id, pts in zones[z_id]["slots"].items():
                    poly = np.array(pts, dtype=np.int32)
                    cv2.polylines(display, [poly], isClosed=True, color=color, thickness=2, lineType=cv2.LINE_AA)
                    cx, cy = int(np.mean(poly[:, 0])), int(np.mean(poly[:, 1]))
                    cv2.putText(display, s_id, (cx - 10, cy + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1, cv2.LINE_AA)

                # Draw 4 draggable corner handles per zone
                for idx, (px, py) in enumerate(zone_quads[z_id]):
                    is_active = (drag_mode == "corner" and drag_zone == z_id and drag_corner_idx == idx) or (
                        hover_target == (z_id, idx)
                    )
                    r = 8 if is_active else 5
                    fill = (255, 255, 255) if is_active else color
                    cv2.circle(display, (px, py), r, fill, -1, cv2.LINE_AA)
                    cv2.circle(display, (px, py), r, (0, 0, 0), 1, cv2.LINE_AA)

            # Save confirmation banner
            if time.time() < save_flash_until:
                cv2.rectangle(display, (160, 10), (w - 160, 42), (25, 140, 50), -1)
                cv2.putText(display, "DA LUU VAO CONFIG.PY!", (215, 31), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (255, 255, 255), 2, cv2.LINE_AA)

            # Bottom HUD
            cv2.rectangle(display, (0, h - 32), (w, h), (18, 18, 18), -1)
            cv2.putText(
                display,
                "KEO 4 GOC TUNG KHU | [L] CAN VACH | [S] LUU CONFIG | [R] HOAN TAC | [Q] THOAT",
                (10, h - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.42,
                (0, 255, 255),
                1,
                cv2.LINE_AA,
            )

            cv2.imshow(win_name, display)
            key = cv2.waitKey(15) & 0xFF

            if key in (ord("s"), ord("S")):
                if save_to_config_file(zones, crossing_y):
                    save_flash_until = time.time() + 2.0

            elif key in (ord("l"), ord("L")):
                top_ys = [zone_quads["A"][0][1], zone_quads["A"][1][1], zone_quads["B"][0][1], zone_quads["B"][1][1]]
                crossing_y = int(min(top_ys))
                print(f"[Calibrator] Synced CROSSING_LINE_Y = {crossing_y}")

            elif key in (ord("r"), ord("R")):
                zone_quads, crossing_y = load_zone_quads_from_config()
                print("[Calibrator] Đã khôi phục tọa độ từ config.py.")

            elif key in (27, ord("q"), ord("Q")):
                break
    finally:
        if camera is not None:
            camera.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
