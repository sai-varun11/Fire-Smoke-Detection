"""
Standalone Local Webcam Detection Script for Fire & Smoke Detection.
Supports live feed from webcam, model inference with custom YOLO checkpoints,
real-time bounding box visualization, FPS calculation, and safe camera cleanup.
Press 'q' or 'ESC' to exit cleanly.
"""

import os
import sys
import time
import argparse
from pathlib import Path
import cv2
from ultralytics import YOLO

BASE_DIR = Path("d:/DL").resolve()
WEIGHTS_DIR = BASE_DIR / "weights"

def get_best_available_checkpoint():
    priority_order = [
        WEIGHTS_DIR / "yolo11_best.pt",
        WEIGHTS_DIR / "yolov8_best.pt",
        WEIGHTS_DIR / "yolo26_best.pt",
        WEIGHTS_DIR / "yolov9_best.pt",
        WEIGHTS_DIR / "yolov5_best.pt",
        WEIGHTS_DIR / "yolov10_best.pt",
        WEIGHTS_DIR / "yolo12_best.pt"
    ]
    for p in priority_order:
        if p.exists():
            return str(p)
    return None

def run_webcam(weights=None, cam_id=0, conf=0.25, imgsz=640, device="cpu"):
    if weights is None or not Path(weights).exists():
        weights = get_best_available_checkpoint()
        if not weights:
            print("ERROR: No custom-trained fire/smoke checkpoints found in weights/ directory.")
            return

    weights_path = Path(weights)
    print("=" * 65)
    print("  FIRE & SMOKE DETECTION — LIVE WEBCAM DEMONSTRATION")
    print(f"  Model Checkpoint: {weights_path.name}")
    print(f"  Camera Index:     {cam_id}")
    print(f"  Confidence:       {conf * 100:.1f}%")
    print(f"  Device:           {device}")
    print("  Press 'q' or 'ESC' on the video window to quit.")
    print("=" * 65)

    try:
        model = YOLO(str(weights_path))
    except Exception as e:
        print(f"ERROR: Failed to load model from {weights_path}: {e}")
        return

    # Verify custom fire and smoke classes
    nc = len(model.names) if hasattr(model, "names") else 0
    if nc == 80:
        print("WARNING: Loaded checkpoint appears to be an 80-class COCO base model, not a custom fire-and-smoke model.")
    else:
        print(f"Loaded verified custom model with classes: {model.names}")

    cap = cv2.VideoCapture(cam_id)
    if not cap.isOpened():
        print(f"\n[CAMERA ERROR] Could not open camera with index {cam_id}.")
        print("Troubleshooting steps:")
        print("1. Ensure a physical webcam is connected and recognized by Windows.")
        print("2. Check Windows Settings -> Privacy & security -> Camera permissions.")
        print("3. Ensure another application (e.g., Zoom, Teams, Chrome) is not using the camera.")
        print(f"4. Try a different camera index, e.g., --cam 1 or --cam 2.")
        return

    # Set camera resolution if supported
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    prev_time = time.time()
    fps_display = 0.0

    try:
        while True:
            ret, frame = cap.read()
            if not ret or frame is None:
                print("Warning: Empty frame received from webcam. Exiting loop.")
                break

            curr_time = time.time()
            time_diff = curr_time - prev_time
            if time_diff > 0:
                fps_display = 0.9 * fps_display + 0.1 * (1.0 / time_diff) if fps_display > 0 else (1.0 / time_diff)
            prev_time = curr_time

            # Predict
            results = model.predict(
                source=frame,
                conf=conf,
                imgsz=imgsz,
                device=device,
                verbose=False
            )

            result = results[0]
            annotated_frame = result.plot()

            # Count detections
            boxes = result.boxes
            num_fire = 0
            num_smoke = 0
            for b in boxes:
                cls_id = int(b.cls[0])
                cls_name = model.names.get(cls_id, str(cls_id)).lower()
                if "fire" in cls_name:
                    num_fire += 1
                elif "smoke" in cls_name:
                    num_smoke += 1

            # Overlay telemetry
            status_text = f"Model: {weights_path.stem} | FPS: {fps_display:.1f} | Fire: {num_fire} | Smoke: {num_smoke}"
            cv2.putText(
                annotated_frame,
                status_text,
                (10, 25),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (0, 255, 0),
                2,
                cv2.LINE_AA
            )

            cv2.imshow("Fire & Smoke Detection — YOLO Live Webcam", annotated_frame)

            key = cv2.waitKey(1) & 0xFF
            if key == ord('q') or key == 27:
                print("Exit requested by user.")
                break

    except Exception as e:
        print(f"Runtime error during webcam execution: {e}")
    finally:
        print("Releasing camera and closing windows...")
        cap.release()
        cv2.destroyAllWindows()
        print("Webcam session cleanly closed.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Live Webcam Fire & Smoke Detection")
    parser.add_argument("--weights", type=str, default=None, help="Path to custom model checkpoint")
    parser.add_argument("--cam", type=int, default=0, help="Camera index (default 0)")
    parser.add_argument("--conf", type=float, default=0.25, help="Confidence threshold (default 0.25)")
    parser.add_argument("--imgsz", type=int, default=640, help="Inference image resolution")
    parser.add_argument("--device", type=str, default="cpu", help="Device (cpu or 0)")
    args = parser.parse_args()

    run_webcam(
        weights=args.weights,
        cam_id=args.cam,
        conf=args.conf,
        imgsz=args.imgsz,
        device=args.device
    )
