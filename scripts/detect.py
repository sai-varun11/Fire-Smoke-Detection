"""
Inference and demonstration script for Fire and Smoke Detection.
Runs detection using the best verified YOLO model (YOLO11) on test/val images,
visualizes bounding boxes with class labels and confidence scores,
and saves the output to outputs/final_prediction.jpg.
"""

import os
import sys
import argparse
from pathlib import Path
from PIL import Image
from ultralytics import YOLO

BASE_DIR = Path("d:/DL").resolve()
OUTPUTS_DIR = BASE_DIR / "outputs"
WEIGHTS_DIR = BASE_DIR / "weights"

def run_detection(
    weights_path=None,
    source_image=None,
    output_path=None,
    conf=0.25,
    imgsz=640,
    device="cpu"
):
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

    # Resolve weights (Best verified model is YOLO11)
    if weights_path is None or not Path(weights_path).exists():
        candidates = [
            WEIGHTS_DIR / "yolo11_best.pt",
            WEIGHTS_DIR / "yolov8_best.pt",
            BASE_DIR / "runs" / "detect" / "train_yolo11" / "weights" / "best.pt",
            WEIGHTS_DIR / "yolov8n.pt"
        ]
        for c in candidates:
            if c.exists():
                weights_path = str(c)
                break

    if not weights_path or not Path(weights_path).exists():
        raise FileNotFoundError(f"Could not find valid checkpoint at {weights_path}")

    # Resolve source image
    if source_image is None or not Path(source_image).exists():
        test_images = list((BASE_DIR / "data" / "dataset_reduced" / "images" / "test").glob("fire_*.jpg"))
        if not test_images:
            test_images = list((BASE_DIR / "data" / "dataset" / "images" / "test").glob("fire_*.jpg"))
        if not test_images:
            test_images = list((BASE_DIR / "data" / "dataset_reduced" / "images" / "test").glob("*.*"))
        if not test_images:
            raise FileNotFoundError("No test/validation images found for demonstration.")
        source_image = str(test_images[0])

    if output_path is None:
        output_path = OUTPUTS_DIR / "final_prediction.jpg"
    else:
        output_path = Path(output_path)

    print(f"=== Fire & Smoke Detection Demonstration ===")
    print(f"Model Checkpoint: {weights_path}")
    print(f"Input Image:      {source_image}")
    print(f"Confidence:       {conf}")
    print(f"Target Output:    {output_path}")

    model = YOLO(str(weights_path))
    results = model.predict(
        source=str(source_image),
        conf=conf,
        imgsz=imgsz,
        device=device,
        save=False,
        verbose=True
    )

    result = results[0]
    # Plot annotated image with bounding boxes, labels, and confidences
    annotated_array = result.plot()
    annotated_img = Image.fromarray(annotated_array[..., ::-1])  # BGR to RGB
    annotated_img.save(str(output_path))
    print(f"Annotated prediction image successfully saved to: {output_path}")

    # Summary of detections
    boxes = result.boxes
    print(f"\nDetected {len(boxes)} object(s):")
    for box in boxes:
        cls_id = int(box.cls[0])
        cls_name = model.names.get(cls_id, str(cls_id))
        conf_score = float(box.conf[0])
        xyxy = [round(float(coord), 1) for coord in box.xyxy[0]]
        print(f" - [{cls_name.upper()}] Confidence: {conf_score * 100:.2f}% | Box Coordinates: {xyxy}")

    return str(output_path)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run Fire and Smoke Detection Inference")
    parser.add_argument("--weights", type=str, default=None, help="Path to best checkpoint")
    parser.add_argument("--source", type=str, default=None, help="Input image path")
    parser.add_argument("--output", type=str, default=None, help="Destination output path")
    parser.add_argument("--conf", type=float, default=0.25, help="Confidence threshold")
    parser.add_argument("--imgsz", type=int, default=640, help="Inference image size")
    parser.add_argument("--device", type=str, default="cpu", help="Device (cpu or 0)")
    args = parser.parse_args()

    run_detection(
        weights_path=args.weights,
        source_image=args.source,
        output_path=args.output,
        conf=args.conf,
        imgsz=args.imgsz,
        device=args.device
    )
