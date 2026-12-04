"""
Visual demo for ALPR: iterate over all images in the ALPR dataset, run detection + OCR,
draw bounding boxes and the recognized plate on the image, and show the result.
Press the **Space bar** to move to the next picture, or any other key to quit.
"""

import cv2
from pathlib import Path
import sys
# Ensure project root is on PYTHONPATH so that 'core' can be imported
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(PROJECT_ROOT))
from core.plate_engine import PlateEngine
from benchmark_tools.config_test import ALPR_IMAGES_DIR

def main() -> None:
    # Initialise the PlateEngine with the production configuration (tests use the same defaults)
    engine = PlateEngine()

    # Gather image files – support common formats
    image_paths = sorted([p for p in ALPR_IMAGES_DIR.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"}])
    if not image_paths:
        print(f"[ALPR Demo] No images found in {ALPR_IMAGES_DIR}")
        return

    print(f"[ALPR Demo] Found {len(image_paths)} image(s). Press SPACE to advance, any other key to stop.")

    for img_path in image_paths:
        # Load image
        frame = cv2.imread(str(img_path))
        if frame is None:
            print(f"[ALPR Demo] Failed to read {img_path.name}, skipping.")
            continue

        # Detect plates and recognize text
        detections = engine.detect_and_read(frame)

        # Draw results on the frame
        annotated = PlateEngine.draw_plates(frame.copy(), detections)

        # Show the image
        cv2.imshow("ALPR Demo – " + img_path.name, annotated)
        # Wait for a key – 0 means wait indefinitely
        key = cv2.waitKey(0) & 0xFF
        cv2.destroyAllWindows()
        if key != 32:  # 32 is the ASCII code for SPACE
            print("[ALPR Demo] Stopping visual test.")
            break

if __name__ == "__main__":
    main()
