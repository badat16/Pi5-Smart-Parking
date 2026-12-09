"""
License Plate Recognition (ALPR) Engine for Raspberry Pi 5.
Uses pure ONNX Runtime YOLOv5 Nano Plate Detector (zero PyTorch overhead) +
fast-plate-ocr ONNX OCR, with automatic fallback to legacy PyTorch YOLOv5 if needed.
"""

from collections import defaultdict
import os
import math
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple
import cv2
import numpy as np
import onnxruntime as ort

import config
from database import normalize_plate
from .utils_rotate import deskew

try:
    from fast_plate_ocr import LicensePlateRecognizer
    HAS_FAST_OCR = True
except ImportError:
    HAS_FAST_OCR = False


class PlateEngine:
    def __init__(
        self,
        detector_path: Optional[str] = None,
        ocr_path: Optional[str] = None,
        yolov5_dir: Optional[str] = None,
        det_conf: Optional[float] = None,
        ocr_conf: Optional[float] = None,
        img_size: Optional[int] = None,
        device: str = "cpu",
    ):
        if detector_path is None:
            detector_path = str(config.PLATE_DETECTOR_MODEL)
        if ocr_path is None:
            ocr_path = str(config.PLATE_OCR_MODEL)
        if yolov5_dir is None:
            yolov5_dir = str(config.YOLOV5_DIR)

        self.det_conf = det_conf if det_conf is not None else getattr(config, "PLATE_DET_CONF", 0.25)
        self.ocr_conf = ocr_conf if ocr_conf is not None else getattr(config, "PLATE_OCR_CONF", 0.25)
        self.img_size = img_size if img_size is not None else getattr(config, "PLATE_IMG_SIZE", 640)
        self.device = device
        self.det_iou_thresh = 0.45

        detector_path = str(Path(detector_path).resolve())
        ocr_path = str(Path(ocr_path).resolve())
        yolov5_dir = str(Path(yolov5_dir).resolve())

        # Automatically prefer sibling .onnx weight when a .pt path is passed (matches VehicleTracker)
        onnx_candidate = str(Path(detector_path).with_suffix(".onnx"))
        if detector_path.lower().endswith(".onnx") and os.path.exists(detector_path):
            resolved_detector = detector_path
            use_onnx = True
        elif os.path.exists(onnx_candidate):
            resolved_detector = onnx_candidate
            use_onnx = True
        elif os.path.exists(detector_path):
            resolved_detector = detector_path
            use_onnx = False
        else:
            raise FileNotFoundError(f"Detector weight not found: {detector_path}")

        self.detector = None
        self.onnx_detector = None
        self._onnx_input_name: str = "images"
        self._onnx_input_size: Tuple[int, int] = (int(self.img_size), int(self.img_size))

        if use_onnx:
            num_threads = max(1, int(getattr(config, "ONNX_NUM_THREADS", 4)))
            opts = ort.SessionOptions()
            opts.intra_op_num_threads = num_threads
            opts.inter_op_num_threads = 1
            opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
            opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

            print(f"[PlateEngine] Loading optimized ONNX plate detector: {resolved_detector} (threads={num_threads})...")
            self.onnx_detector = ort.InferenceSession(
                resolved_detector,
                sess_options=opts,
                providers=["CPUExecutionProvider"],
            )
            inp = self.onnx_detector.get_inputs()[0]
            self._onnx_input_name = inp.name
            if len(inp.shape) == 4 and isinstance(inp.shape[2], int) and isinstance(inp.shape[3], int):
                self._onnx_input_size = (int(inp.shape[2]), int(inp.shape[3]))
                self.img_size = int(inp.shape[2])
            print(f"[PlateEngine] ONNX plate detector ready (input={self._onnx_input_name} {inp.shape}).")
        else:
            import torch

            print(f"[PlateEngine] Loading legacy PyTorch YOLOv5 detector on {device} (img_size={self.img_size})...")
            if device == "cpu":
                try:
                    torch.set_num_threads(max(1, int(getattr(config, "ONNX_NUM_THREADS", 4))))
                except Exception:
                    pass

            self.detector = torch.hub.load(
                yolov5_dir,
                "custom",
                path=resolved_detector,
                source="local",
                force_reload=False,
                device=device,
            )
            self.detector.conf = self.det_conf

        # Initialize fast-plate-ocr ONNX engine if installed
        self.fast_ocr = None
        if HAS_FAST_OCR:
            try:
                ocr_model_name = getattr(config, "FAST_OCR_MODEL", "cct-xs-v2-global-model")
                print(f"[PlateEngine] Initializing fast-plate-ocr ONNX engine ({ocr_model_name})...")
                self.fast_ocr = LicensePlateRecognizer(
                    hub_ocr_model=ocr_model_name,
                    device="auto" if device != "cpu" else "cpu",
                )
                print("[PlateEngine] Fast-plate-ocr ONNX engine loaded successfully.")
            except Exception as e:
                print(f"[PlateEngine] fast-plate-ocr init error: {e}. Will fallback to legacy YOLOv5 OCR.")

        # Only load legacy PyTorch YOLOv5 OCR when fast-plate-ocr ONNX is unavailable (saves ~100MB RAM & startup time)
        self.ocr = None
        if self.fast_ocr is None and os.path.exists(ocr_path):
            try:
                import torch

                self.ocr = torch.hub.load(
                    yolov5_dir,
                    "custom",
                    path=ocr_path,
                    source="local",
                    force_reload=False,
                    device=device,
                )
                self.ocr.conf = self.ocr_conf
            except Exception as e:
                print(f"[PlateEngine] Legacy YOLOv5 OCR load failed: {e}")

        print("[PlateEngine] Plate Engine initialized.")

    @staticmethod
    def _linear_equation(x1: float, y1: float, x2: float, y2: float) -> Tuple[float, float]:
        if abs(x2 - x1) < 1e-5:
            return 0.0, y1
        a = (y2 - y1) / (x2 - x1)
        b = y1 - a * x1
        return a, b

    @staticmethod
    def _check_point_linear(x: float, y: float, x1: float, y1: float, x2: float, y2: float) -> bool:
        a, b = PlateEngine._linear_equation(x1, y1, x2, y2)
        y_pred = a * x + b
        return math.isclose(y_pred, y, abs_tol=3.0)

    def _read_characters(self, plate_crop: np.ndarray) -> str:
        """Run OCR on cropped plate and format 1-line or 2-line Vietnamese plate text."""
        if self.ocr is None or plate_crop is None or plate_crop.size == 0 or plate_crop.shape[0] < 10 or plate_crop.shape[1] < 10:
            return "unknown"

        import torch

        with torch.inference_mode():
            results = self.ocr(plate_crop)
        raw_tensor = results.xyxy[0]
        if raw_tensor is None or len(raw_tensor) < 2 or len(raw_tensor) > 14:
            return "unknown"

        boxes_np = raw_tensor.detach().cpu().numpy()
        names = getattr(self.ocr, "names", {})
        center_list = []
        y_sum = 0.0
        for bb in boxes_np:
            x_c = float((bb[0] + bb[2]) * 0.5)
            y_c = float((bb[1] + bb[3]) * 0.5)
            y_sum += y_c
            cls_idx = int(bb[5])
            char_label = str(names[cls_idx] if cls_idx in names else cls_idx)
            center_list.append([x_c, y_c, char_label])

        # Find leftmost and rightmost points to test linearity
        l_point = min(center_list, key=lambda cp: cp[0])
        r_point = max(center_list, key=lambda cp: cp[0])

        lp_type = "1"  # 1-line plate by default
        if l_point[0] != r_point[0]:
            for ct in center_list:
                if not self._check_point_linear(ct[0], ct[1], l_point[0], l_point[1], r_point[0], r_point[1]):
                    lp_type = "2"  # 2-line plate
                    break

        y_mean = y_sum / len(center_list)

        if lp_type == "2":
            line_1 = []
            line_2 = []
            for c in center_list:
                if c[1] > y_mean:
                    line_2.append(c)
                else:
                    line_1.append(c)

            plate_text = ""
            for l1 in sorted(line_1, key=lambda x: x[0]):
                plate_text += str(l1[2])
            if line_1 and line_2:
                plate_text += "-"
            for l2 in sorted(line_2, key=lambda x: x[0]):
                plate_text += str(l2[2])
        else:
            plate_text = ""
            for l in sorted(center_list, key=lambda x: x[0]):
                plate_text += str(l[2])

        return plate_text.strip()

    def recognize_crop_with_confidence(self, crop_img: np.ndarray) -> Tuple[str, float]:
        """Deskew and OCR plate image, returning (plate_text, ocr_confidence)."""
        if crop_img is None or crop_img.size == 0 or crop_img.shape[0] < 10 or crop_img.shape[1] < 10:
            return "unknown", 0.0

        min_fast_conf = float(getattr(config, "PLATE_FAST_OCR_MIN_CONF", 0.35))

        # 1. Try fast-plate-ocr ONNX first (direct, then 1 lightweight deskew retry if low conf)
        if self.fast_ocr is not None:
            for candidate_img in (crop_img, None):
                try:
                    img_in = crop_img if candidate_img is not None else deskew(crop_img, change_cons=0, center_thres=0)
                    pred = self.fast_ocr.run_one(img_in, return_confidence=True)
                    if pred and pred.plate:
                        plate_text = str(pred.plate).strip().replace("_", "")
                        if pred.char_probs is not None and len(pred.char_probs) > 0:
                            ocr_conf = float(np.mean(pred.char_probs))
                        else:
                            ocr_conf = 0.8

                        if len(plate_text) >= 2 and ocr_conf >= min_fast_conf:
                            return plate_text, ocr_conf
                except Exception:
                    continue

        # 2. Try legacy YOLOv5 OCR direct
        if self.ocr is not None:
            raw_text = self._read_characters(crop_img)
            if raw_text != "unknown" and len(raw_text) >= 2:
                return raw_text, float(self.ocr_conf)

            # 3. Try deskewing tests with legacy OCR
            for change_cons in (0, 1):
                for center_thres in (0, 1):
                    try:
                        rotated = deskew(crop_img, change_cons=change_cons, center_thres=center_thres)
                        text = self._read_characters(rotated)
                        if text != "unknown" and len(text) >= 2:
                            return text, float(self.ocr_conf)
                    except Exception:
                        pass
            if raw_text != "unknown":
                return raw_text, float(self.ocr_conf)

        return "unknown", 0.0

    def recognize_crop(self, crop_img: np.ndarray) -> str:
        """Deskew and OCR plate image directly in memory using fast ONNX engine or YOLOv5 fallback."""
        plate_text, _ = self.recognize_crop_with_confidence(crop_img)
        return plate_text

    def _detect_boxes_onnx(self, frame: np.ndarray) -> List[Tuple[int, int, int, int, float]]:
        """Run pure ONNX Runtime YOLOv5 plate detection with letterbox + NMS."""
        h_img, w_img = frame.shape[:2]
        in_h, in_w = self._onnx_input_size

        # Standard YOLOv5 letterbox resize
        r = min(in_h / float(h_img), in_w / float(w_img))
        new_w = int(round(w_img * r))
        new_h = int(round(h_img * r))
        dw = (in_w - new_w) * 0.5
        dh = (in_h - new_h) * 0.5

        if (w_img, h_img) != (new_w, new_h):
            resized = cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
        else:
            resized = frame

        top = int(round(dh - 0.1))
        bottom = int(round(dh + 0.1))
        left = int(round(dw - 0.1))
        right = int(round(dw + 0.1))
        padded = cv2.copyMakeBorder(
            resized, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(114, 114, 114)
        )

        # BGR -> RGB, HWC -> NCHW float32 in [0, 1]
        blob = cv2.cvtColor(padded, cv2.COLOR_BGR2RGB).astype(np.float32) * (1.0 / 255.0)
        blob = np.ascontiguousarray(np.transpose(blob, (2, 0, 1))[None, ...])

        outputs = self.onnx_detector.run(None, {self._onnx_input_name: blob})
        preds = np.squeeze(outputs[0], axis=0)  # (25200, 6) for YOLOv5 1-class
        if preds.ndim != 2 or preds.shape[0] == 0:
            return []

        obj_conf = preds[:, 4]
        if preds.shape[1] > 5:
            cls_conf = preds[:, 5:].max(axis=1)
            scores = obj_conf * cls_conf
        else:
            scores = obj_conf

        mask = scores >= self.det_conf
        if not np.any(mask):
            return []

        filt_preds = preds[mask]
        filt_scores = scores[mask]

        cx = filt_preds[:, 0]
        cy = filt_preds[:, 1]
        bw = filt_preds[:, 2]
        bh = filt_preds[:, 3]

        x1 = np.clip((cx - bw * 0.5 - dw) / r, 0, w_img)
        y1 = np.clip((cy - bh * 0.5 - dh) / r, 0, h_img)
        x2 = np.clip((cx + bw * 0.5 - dw) / r, 0, w_img)
        y2 = np.clip((cy + bh * 0.5 - dh) / r, 0, h_img)

        nms_boxes = [
            [int(bx1), int(by1), max(1, int(bx2 - bx1)), max(1, int(by2 - by1))]
            for bx1, by1, bx2, by2 in zip(x1, y1, x2, y2)
        ]
        keep = cv2.dnn.NMSBoxes(
            nms_boxes,
            filt_scores.tolist(),
            float(self.det_conf),
            float(self.det_iou_thresh),
        )
        if len(keep) == 0:
            return []

        indices = np.asarray(keep).flatten().tolist()
        results = [
            (int(x1[i]), int(y1[i]), int(x2[i]), int(y2[i]), float(filt_scores[i]))
            for i in indices
        ]
        results.sort(key=lambda item: item[4], reverse=True)
        return results

    def detect_and_read(self, frame: np.ndarray) -> List[Dict[str, Any]]:
        """
        Detect plates in frame, deskew, and read characters.
        Returns list of dicts: [{'bbox': (x1, y1, x2, y2), 'plate': '29A12345', 'conf': 0.85, 'ocr_conf': 0.92, 'crop': crop_img}]
        """
        if frame is None or frame.size == 0:
            return []

        h_img, w_img = frame.shape[:2]
        if self.onnx_detector is not None:
            raw_boxes = self._detect_boxes_onnx(frame)
        elif self.detector is not None:
            import torch

            with torch.inference_mode():
                plates_res = self.detector(frame, size=self.img_size)
            raw_tensor = plates_res.xyxy[0]
            if raw_tensor is None or len(raw_tensor) == 0:
                return []
            raw_boxes = [
                (
                    max(0, int(p[0])),
                    max(0, int(p[1])),
                    min(w_img, int(p[2])),
                    min(h_img, int(p[3])),
                    float(p[4]),
                )
                for p in raw_tensor.detach().cpu().numpy()
            ]
        else:
            return []

        detected = []
        for x1, y1, x2, y2, conf in raw_boxes:
            if (x2 - x1) < 20 or (y2 - y1) < 10:
                continue

            crop = frame[y1:y2, x1:x2]
            plate_text, ocr_conf = self.recognize_crop_with_confidence(crop)

            detected.append({
                "bbox": (x1, y1, x2, y2),
                "plate": plate_text,
                "conf": conf,
                "ocr_conf": round(ocr_conf, 4),
                "crop": crop,
            })

        return detected

    @staticmethod
    def aggregate_plate_votes(
        frame_detections: List[List[Dict[str, Any]]],
        min_length: Optional[int] = None,
    ) -> Dict[str, Any]:
        """
        Aggregate OCR predictions across multiple frames using majority voting + confidence tie-breaking.
        Format-agnostic (works for random/arbitrary alphanumeric plates as well as standard plates).
        """
        min_len = int(min_length if min_length is not None else getattr(config, "PLATE_MIN_LENGTH", 4))

        stats: Dict[str, Dict[str, Any]] = defaultdict(
            lambda: {"votes": 0, "total_score": 0.0, "best_conf": 0.0, "display": ""}
        )
        best_frame_detections: List[Dict[str, Any]] = []

        for detections in frame_detections:
            if detections and not best_frame_detections:
                best_frame_detections = detections

            seen_in_frame = {}
            for det in detections:
                raw_plate = str(det.get("plate", "unknown")).strip()
                clean = normalize_plate(raw_plate)
                if not clean or clean == "UNKNOWN" or len(clean) < min_len:
                    continue

                det_conf = float(det.get("conf", 0.0))
                ocr_conf = float(det.get("ocr_conf", det_conf))
                combined_score = 0.35 * det_conf + 0.65 * ocr_conf

                if clean not in seen_in_frame or combined_score > seen_in_frame[clean]["score"]:
                    seen_in_frame[clean] = {
                        "score": combined_score,
                        "ocr_conf": ocr_conf,
                        "display": raw_plate.upper(),
                    }

            if seen_in_frame:
                best_frame_detections = detections

            for clean, info in seen_in_frame.items():
                entry = stats[clean]
                entry["votes"] += 1
                entry["total_score"] += info["score"]
                if info["ocr_conf"] >= entry["best_conf"]:
                    entry["best_conf"] = info["ocr_conf"]
                    entry["display"] = info["display"]

        if not stats:
            return {
                "plate": "UNKNOWN",
                "normalized_plate": "",
                "votes": 0,
                "total_frames": len(frame_detections),
                "confidence": 0.0,
                "candidates": {},
                "detections": best_frame_detections,
            }

        winner_clean, winner_info = max(
            stats.items(),
            key=lambda kv: (kv[1]["votes"], kv[1]["total_score"], kv[1]["best_conf"]),
        )
        candidates = {k: v["votes"] for k, v in sorted(stats.items(), key=lambda kv: -kv[1]["votes"])}

        return {
            "plate": winner_info["display"],
            "normalized_plate": winner_clean,
            "votes": winner_info["votes"],
            "total_frames": len(frame_detections),
            "confidence": round(winner_info["best_conf"], 4),
            "candidates": candidates,
            "detections": best_frame_detections,
        }

    def vote_plates_across_frames(
        self,
        frames: List[np.ndarray],
        min_length: Optional[int] = None,
    ) -> Dict[str, Any]:
        """
        Run detect_and_read across multiple frames and return majority-voted plate result.
        Stops early once a plate secures an unbeatable majority with strong OCR confidence.
        """
        valid_frames = [f for f in frames if f is not None and f.size > 0]
        total_candidates = len(valid_frames)
        if total_candidates == 0:
            return self.aggregate_plate_votes([], min_length=min_length)

        min_len = int(min_length if min_length is not None else getattr(config, "PLATE_MIN_LENGTH", 4))
        majority_needed = (total_candidates // 2) + 1
        fast_votes: Dict[str, int] = defaultdict(int)
        frame_detections: List[List[Dict[str, Any]]] = []

        for frame in valid_frames:
            dets = self.detect_and_read(frame)
            frame_detections.append(dets)

            # Check for mathematically unbeatable high-confidence majority to cut ALPR latency
            if total_candidates >= 3:
                seen_high_conf = set()
                for d in dets:
                    clean = normalize_plate(str(d.get("plate", "")))
                    if clean and clean != "UNKNOWN" and len(clean) >= min_len and float(d.get("ocr_conf", 0.0)) >= 0.70:
                        seen_high_conf.add(clean)
                early_winner = False
                for clean in seen_high_conf:
                    fast_votes[clean] += 1
                    if fast_votes[clean] >= majority_needed:
                        early_winner = True
                        break
                if early_winner:
                    break

        return self.aggregate_plate_votes(frame_detections, min_length=min_length)

    @staticmethod
    def draw_plates(frame: np.ndarray, detections: List[Dict[str, Any]]) -> np.ndarray:
        """Draw bounding boxes and OCR text on the frame."""
        for d in detections:
            x1, y1, x2, y2 = d["bbox"]
            plate = d["plate"]
            conf = d["conf"]

            color = (0, 220, 0) if plate != "unknown" else (0, 165, 255)
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

            label = f"LP: {plate}" if plate != "unknown" else f"LP ({conf:.2f})"
            cv2.putText(
                frame,
                label,
                (x1, max(25, y1 - 8)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.75,
                color,
                2,
                cv2.LINE_AA,
            )
        return frame
