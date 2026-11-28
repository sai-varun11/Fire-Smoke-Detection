"""
Task 7: Real-Time Detection Verification Script
Tests models across 6 critical real-world fire and smoke detection scenarios:
1. Fire detection (standard flame)
2. Smoke detection (diffuse smoke plume)
3. Small flame detection (distant/incipient fire)
4. Multiple fire regions (multi-instance flames)
5. Smoke without fire (early warning detection)
6. Images without fire or smoke (neutral background negative control)

Saves annotated images and bounding box telemetry to outputs/realtime_verification/.
"""

import json
from pathlib import Path
from PIL import Image
import cv2
import numpy as np
from ultralytics import YOLO

BASE_DIR = Path("d:/DL").resolve()
OUTPUT_DIR = BASE_DIR / "outputs" / "realtime_verification"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Select 6 scenario images from test sets
SCENARIOS = {
    "1_standard_fire": {
        "description": "Standard prominent fire flame",
        "path": BASE_DIR / "data" / "dataset_optimized" / "images" / "test" / "fire_train_00028.jpg"
    },
    "2_diffuse_smoke": {
        "description": "Dense diffuse smoke plume",
        "path": BASE_DIR / "data" / "dataset_optimized" / "images" / "test" / "smoke_train_00028.jpg"
    },
    "3_small_flame": {
        "description": "Small localized flame / incipient fire",
        "path": BASE_DIR / "data" / "dataset_optimized" / "images" / "test" / "fire_train_00030.jpg"
    },
    "4_multiple_fire": {
        "description": "Multiple dispersed fire regions",
        "path": BASE_DIR / "data" / "dataset_optimized" / "images" / "test" / "fire_train_00033.jpg"
    },
    "5_smoke_without_fire": {
        "description": "Pure smoke scenario without visible flames",
        "path": BASE_DIR / "data" / "dataset_optimized" / "images" / "test" / "smoke_train_00031.jpg"
    },
    "6_neutral_background": {
        "description": "Clean scene with no fire and no smoke (negative control)",
        "path": BASE_DIR / "data" / "dataset_optimized" / "images" / "test" / "neutral_train_00028.jpg"
    }
}

MODELS_TO_VERIFY = [
    ("YOLO11_Optimized", BASE_DIR / "weights" / "optimized_yolo11_best.pt"),
    ("YOLOv8", BASE_DIR / "weights" / "yolov8_best.pt"),
    ("YOLO26_Optimized", BASE_DIR / "weights" / "optimized_yolo26_best.pt"),
    ("YOLOv5_Optimized", BASE_DIR / "weights" / "optimized_yolov5_best.pt"),
    ("YOLOv9", BASE_DIR / "weights" / "yolov9_best.pt"),
    ("YOLOv10", BASE_DIR / "weights" / "yolov10_best.pt"),
    ("YOLOv12", BASE_DIR / "weights" / "yolo12_best.pt")
]

def run_realtime_verification():
    print("=" * 70)
    print("RUNNING REAL-TIME DETECTION VERIFICATION ON REPRESENTATIVE SCENARIOS")
    print("=" * 70)

    results_summary = {}

    for scenario_key, sc_info in SCENARIOS.items():
        img_path = sc_info["path"]
        if not img_path.exists():
            print(f"Warning: Scenario image not found: {img_path}")
            continue

        print(f"\nEvaluating Scenario [{scenario_key}]: {sc_info['description']}")
        scenario_dir = OUTPUT_DIR / scenario_key
        scenario_dir.mkdir(parents=True, exist_ok=True)

        results_summary[scenario_key] = {
            "description": sc_info["description"],
            "image": img_path.name,
            "predictions": {}
        }

        # Original image
        im = Image.open(img_path).convert("RGB")

        for model_name, ckpt_path in MODELS_TO_VERIFY:
            if not ckpt_path.exists():
                # Fallback to base best weight if optimized not yet generated
                base_name = model_name.replace("_Optimized", "").lower() + "_best.pt"
                alt_ckpt = BASE_DIR / "weights" / base_name
                if alt_ckpt.exists():
                    ckpt_path = alt_ckpt
                else:
                    continue

            try:
                model = YOLO(str(ckpt_path))
                preds = model.predict(source=im, conf=0.25, iou=0.45, verbose=False)[0]

                boxes_data = []
                for b in preds.boxes:
                    cls_id = int(b.cls[0])
                    conf = float(b.conf[0])
                    cls_name = model.names.get(cls_id, str(cls_id))
                    xyxy = [round(float(c), 1) for c in b.xyxy[0]]
                    boxes_data.append({
                        "class": cls_name,
                        "class_id": cls_id,
                        "confidence": round(conf, 3),
                        "bbox_xyxy": xyxy
                    })

                # Plot and save annotated visualization
                annotated_bgr = preds.plot()
                annotated_rgb = cv2.cvtColor(annotated_bgr, cv2.COLOR_BGR2RGB)
                out_img_path = scenario_dir / f"{model_name}.jpg"
                Image.fromarray(annotated_rgb).save(out_img_path, quality=92)

                results_summary[scenario_key]["predictions"][model_name] = {
                    "count": len(boxes_data),
                    "boxes": boxes_data,
                    "annotated_path": str(out_img_path)
                }

                print(f"  {model_name:20s}: Found {len(boxes_data)} object(s) -> {[b['class'] + ' (' + str(b['confidence']) + ')' for b in boxes_data]}")

            except Exception as e:
                print(f"  {model_name}: Error {e}")

    summary_file = OUTPUT_DIR / "realtime_verification_report.json"
    with open(summary_file, "w") as f:
        json.dump(results_summary, f, indent=4)
    print(f"\nReal-time verification telemetry saved to: {summary_file}")
    return results_summary

if __name__ == "__main__":
    run_realtime_verification()

