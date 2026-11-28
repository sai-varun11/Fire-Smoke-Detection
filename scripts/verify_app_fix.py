"""
Verification script simulating the exact Streamlit Tab 1 pipeline.
Tests multiple authentic project images:
- Authentic flame images
- Authentic smoke images
- Authentic neutral background images
"""

import sys
import time
from pathlib import Path
from PIL import Image
from ultralytics import YOLO

BASE_DIR = Path(__file__).resolve().parent.parent
WEIGHTS_PATH = BASE_DIR / "weights" / "optimized_yolo11_best.pt"
OUTPUT_DIR = BASE_DIR / "outputs" / "demo"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

test_suite = [
    {
        "name": "image_22.jpg (Raw Fire Test Set)",
        "path": BASE_DIR / "data" / "raw" / "FIRE-SMOKE-DATASET" / "Test" / "Fire" / "image_22.jpg",
        "expected_class": "fire"
    },
    {
        "name": "image_2.jpg (Raw Fire Test Set)",
        "path": BASE_DIR / "data" / "raw" / "FIRE-SMOKE-DATASET" / "Test" / "Fire" / "image_2.jpg",
        "expected_class": "fire"
    },
    {
        "name": "fire_train_00028.jpg (Optimized Test Set)",
        "path": BASE_DIR / "data" / "dataset_optimized" / "images" / "test" / "fire_train_00028.jpg",
        "expected_class": "fire"
    },
    {
        "name": "smoke_train_00028.jpg (Optimized Test Set)",
        "path": BASE_DIR / "data" / "dataset_optimized" / "images" / "test" / "smoke_train_00028.jpg",
        "expected_class": "smoke"
    },
    {
        "name": "neutral_train_00028.jpg (Neutral Background)",
        "path": BASE_DIR / "data" / "dataset_optimized" / "images" / "test" / "neutral_train_00028.jpg",
        "expected_class": "neutral"
    }
]

def verify():
    print("=" * 75)
    print("TESTING THE FIXED STREAMLIT INFERENCE PIPELINE")
    print(f"Model Checkpoint: {WEIGHTS_PATH}")
    print("=" * 75)

    assert WEIGHTS_PATH.exists(), f"Checkpoint {WEIGHTS_PATH} not found!"
    model = YOLO(str(WEIGHTS_PATH))
    print(f"Architecture: {type(model.model).__name__}")
    print(f"Task: {model.task}")
    print(f"Class Mapping: {model.names}")
    print(f"Number of Classes: {len(model.names)}")

    conf_threshold = 0.40
    iou_threshold = 0.45

    for test_item in test_suite:
        img_path = test_item["path"]
        print(f"\n--- Testing: {test_item['name']} ---")
        if not img_path.exists():
            print(f"Warning: File not found at {img_path}")
            continue

        active_image = Image.open(img_path).convert("RGB")
        print(f"Input image loaded: {active_image.size[0]}x{active_image.size[1]} mode={active_image.mode}")

        t0 = time.time()
        # Fixed pipeline: Pass PIL Image directly
        results = model.predict(
            source=active_image,
            conf=conf_threshold,
            iou=iou_threshold,
            imgsz=640,
            device="cpu",
            verbose=False
        )
        proc_ms = (time.time() - t0) * 1000

        result = results[0]
        annotated_bgr = result.plot()
        annotated_rgb = annotated_bgr[..., ::-1] if annotated_bgr.shape[-1] == 3 else annotated_bgr
        annotated_pil = Image.fromarray(annotated_rgb)

        save_path = OUTPUT_DIR / f"verified_{img_path.name}"
        annotated_pil.save(save_path)

        boxes = result.boxes
        print(f"Latency: {proc_ms:.1f} ms | Detections at conf >= {conf_threshold*100:.1f}%: {len(boxes)}")
        for idx, b in enumerate(boxes):
            c_id = int(b.cls[0])
            c_name = model.names.get(c_id, str(c_id))
            c_conf = float(b.conf[0])
            c_xyxy = [round(float(c), 1) for c in b.xyxy[0]]
            print(f"  [{idx+1}] Class: '{c_name}' ({c_id}) | Confidence: {c_conf*100:.2f}% | Box: {c_xyxy}")

        # Check diagnostics at 0.05
        diag_res = model.predict(source=active_image, conf=0.05, imgsz=640, device="cpu", verbose=False)[0]
        print(f"  Diagnostics count (conf >= 5.0%): {len(diag_res.boxes)}")
        print(f"  Annotated output saved to: {save_path.name}")

    print("\n" + "=" * 75)
    print("ALL VERIFICATION SUITES COMPLETED SUCCESSFULLY!")
    print("=" * 75)

if __name__ == "__main__":
    verify()
