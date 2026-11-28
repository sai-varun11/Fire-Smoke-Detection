import json
from pathlib import Path
from PIL import Image
import numpy as np
from ultralytics import YOLO

BASE_DIR = Path(__file__).resolve().parent.parent
CKPT_PATH = BASE_DIR / "weights" / "optimized_yolo11_best.pt"

def run_diagnostics():
    print("=" * 70)
    print("STEP 1 & 2: VERIFY MODEL LOADING AND METADATA")
    print("=" * 70)
    print(f"Checkpoint Path: {CKPT_PATH}")
    print(f"Checkpoint Exists: {CKPT_PATH.exists()}")
    if not CKPT_PATH.exists():
        print("ERROR: Checkpoint not found!")
        return

    model = YOLO(str(CKPT_PATH))
    print(f"Model Architecture: {type(model.model).__name__}")
    print(f"Model Task: {model.task}")
    print(f"Class Names Mapping: {model.names}")
    print(f"Number of Classes: {len(model.names)}")
    imgsz = model.overrides.get("imgsz", 640)
    print(f"Model Native Imgsz: {imgsz}")

    # Test images to examine
    test_candidates = [
        BASE_DIR / "data" / "raw" / "FIRE-SMOKE-DATASET" / "Test" / "Fire" / "image_22.jpg",
        BASE_DIR / "data" / "raw" / "FIRE-SMOKE-DATASET" / "Test" / "Fire" / "image_2.jpg",
        BASE_DIR / "data" / "raw" / "FIRE-SMOKE-DATASET" / "Test" / "Fire" / "image_37.jpg",
        BASE_DIR / "data" / "dataset_optimized" / "images" / "test" / "fire_train_00028.jpg",
        BASE_DIR / "data" / "dataset" / "images" / "test" / "fire_test_00022.jpg"
    ]

    thresholds = [0.05, 0.10, 0.15, 0.25, 0.40]

    print("\n" + "=" * 70)
    print("STEP 3 & 4: TEST PREDICTIONS & PREPROCESSING")
    print("=" * 70)

    for img_path in test_candidates:
        if not img_path.exists():
            continue
        print(f"\nTarget Test Image: {img_path}")
        pil_img = Image.open(img_path).convert("RGB")
        w, h = pil_img.size
        print(f"Image Dimensions: {w}x{h} (RGB)")

        # 1. Inspect raw prediction (very low conf=0.001)
        raw_res = model.predict(source=pil_img, conf=0.001, imgsz=640, device="cpu", verbose=False)[0]
        raw_boxes = raw_res.boxes
        print(f"Raw Detections (conf >= 0.001): {len(raw_boxes)}")
        for idx, b in enumerate(raw_boxes[:5]):
            c = int(b.cls[0])
            conf = float(b.conf[0])
            coords = [round(float(x), 1) for x in b.xyxy[0]]
            print(f"  Raw #{idx+1}: Class {c} ({model.names[c]}) | Conf: {conf*100:.2f}% | Box: {coords}")

        # 2. Test across the requested thresholds
        print("Predictions across confidence thresholds:")
        for t in thresholds:
            res = model.predict(source=pil_img, conf=t, imgsz=640, device="cpu", verbose=False)[0]
            boxes = res.boxes
            print(f"  Threshold >= {t:.2f} ({t*100:.0f}%): {len(boxes)} detection(s)")
            for b in boxes:
                c = int(b.cls[0])
                conf = float(b.conf[0])
                coords = [round(float(x), 1) for x in b.xyxy[0]]
                print(f"    -> Class {c} ({model.names[c]}) | Confidence: {conf*100:.2f}% | Box: {coords}")

        # 3. Test array formats: PIL vs np.array(RGB) vs BGR cv2
        np_rgb = np.array(pil_img)
        res_np_rgb = model.predict(source=np_rgb, conf=0.25, imgsz=640, device="cpu", verbose=False)[0]
        
        cv_bgr = np.array(pil_img)[..., ::-1]
        res_cv_bgr = model.predict(source=cv_bgr, conf=0.25, imgsz=640, device="cpu", verbose=False)[0]
        print(f"  Input Source Comparison (conf=0.25):")
        print(f"    source=PIL:           {len(res.boxes)} boxes")
        print(f"    source=np.array(RGB): {len(res_np_rgb.boxes)} boxes")
        print(f"    source=np.array(BGR): {len(res_cv_bgr.boxes)} boxes")

if __name__ == "__main__":
    run_diagnostics()
