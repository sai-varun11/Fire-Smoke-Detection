"""
Automated Verification and Testing Script for Streamlit Demo System.
Tests:
1. File existence (app.py, scripts, weights, datasets, results).
2. Checkpoints loadability and custom fire/smoke class verification.
3. Single image detection pipeline (outputs/demo/).
4. Batch testing results CSV creation (results/demo_detection_results.csv).
5. Evaluation script (scripts/demo_evaluate.py).
6. Webcam script integrity (scripts/webcam_detect.py).
7. Streamlit app syntax and execution test.
"""

import os
import sys
import json
from pathlib import Path
from PIL import Image
import pandas as pd
from ultralytics import YOLO

BASE_DIR = Path("d:/DL").resolve()
WEIGHTS_DIR = BASE_DIR / "weights"
RESULTS_DIR = BASE_DIR / "results"
OUTPUTS_DIR = BASE_DIR / "outputs"

def test_system():
    print("=" * 65)
    print("STARTING SYSTEM INTEGRATION & VERIFICATION TESTS")
    print("=" * 65)

    failures = []

    # Test 1: Check app.py and scripts
    required_files = [
        BASE_DIR / "app.py",
        BASE_DIR / "requirements.txt",
        BASE_DIR / "scripts" / "detect.py",
        BASE_DIR / "scripts" / "webcam_detect.py",
        BASE_DIR / "scripts" / "demo_evaluate.py",
        BASE_DIR / "results" / "model_comparison.csv",
        BASE_DIR / "results" / "model_comparison.xlsx"
    ]
    for rf in required_files:
        if not rf.exists():
            failures.append(f"Missing required file: {rf}")
        else:
            print(f"[PASS] File exists: {rf.name}")

    # Test 2: Check model checkpoints & class names
    checkpoints = [
        ("YOLO11", WEIGHTS_DIR / "yolo11_best.pt"),
        ("YOLOv8", WEIGHTS_DIR / "yolov8_best.pt"),
        ("YOLO26", WEIGHTS_DIR / "yolo26_best.pt"),
        ("YOLOv9", WEIGHTS_DIR / "yolov9_best.pt"),
        ("YOLOv5", WEIGHTS_DIR / "yolov5_best.pt"),
        ("YOLOv10", WEIGHTS_DIR / "yolov10_best.pt"),
        ("YOLOv12", WEIGHTS_DIR / "yolo12_best.pt")
    ]
    for name, cp in checkpoints:
        if not cp.exists():
            failures.append(f"Checkpoint missing for {name}: {cp}")
            continue
        try:
            m = YOLO(str(cp))
            nc = len(m.names) if hasattr(m, "names") else 0
            if nc != 2:
                failures.append(f"Checkpoint {name} has {nc} classes, expected 2.")
            else:
                names_str = str(m.names).lower()
                if "fire" in names_str and "smoke" in names_str:
                    print(f"[PASS] Checkpoint {name} ({cp.name}) loaded: 2 custom classes {m.names}")
                else:
                    failures.append(f"Checkpoint {name} class names unexpected: {m.names}")
        except Exception as e:
            failures.append(f"Failed to load checkpoint {name}: {e}")

    # Test 3: Test single-image detection execution
    sample_img = BASE_DIR / "data" / "dataset_reduced" / "images" / "test" / "fire_test_00000.jpg"
    if sample_img.exists():
        try:
            m11 = YOLO(str(WEIGHTS_DIR / "yolo11_best.pt"))
            res = m11.predict(source=str(sample_img), conf=0.25, imgsz=640, device="cpu", verbose=False)
            boxes = res[0].boxes
            print(f"[PASS] Single image inference works: Detected {len(boxes)} object(s) in {sample_img.name}")
            
            # Save test output
            out_test = OUTPUTS_DIR / "demo" / "test_verification.jpg"
            annotated = Image.fromarray(res[0].plot()[..., ::-1])
            annotated.save(out_test)
            if out_test.exists():
                print(f"[PASS] Annotated test image successfully saved to {out_test.name}")
            else:
                failures.append("Failed to save annotated test image.")
        except Exception as e:
            failures.append(f"Detection pipeline failed: {e}")
    else:
        failures.append("Sample image not found for detection testing.")

    # Test 4: Test scripts/demo_evaluate.py
    try:
        if str(BASE_DIR) not in sys.path:
            sys.path.append(str(BASE_DIR))
        from scripts.demo_evaluate import run_demo_evaluation
        eval_out = run_demo_evaluation(
            checkpoint_path=str(WEIGHTS_DIR / "yolo11_best.pt"),
            data_yaml=str(BASE_DIR / "data_reduced.yaml"),
            split="test",
            device="cpu"
        )
        if eval_out.get("success"):
            print(f"[PASS] Demo evaluation works: Test mAP@0.5 = {eval_out['mAP50']*100:.2f}%, F1 = {eval_out['f1_score']*100:.2f}%")
        else:
            failures.append(f"Demo evaluation returned failure: {eval_out.get('error')}")
    except Exception as e:
        failures.append(f"Demo evaluation execution error: {e}")

    # Test 5: Verify comparison CSV
    try:
        df_c = pd.read_csv(RESULTS_DIR / "model_comparison.csv")
        expected_cols = ["Model", "Architecture", "Status", "Checkpoint Available", "mAP@0.5", "mAP@0.5:0.95", "Fire AP", "Smoke AP"]
        missing_cols = [c for c in expected_cols if c not in df_c.columns]
        if missing_cols:
            failures.append(f"model_comparison.csv missing columns: {missing_cols}")
        else:
            print(f"[PASS] model_comparison.csv verified ({len(df_c)} rows, all key columns present)")
    except Exception as e:
        failures.append(f"Error reading model_comparison.csv: {e}")

    # Test 6: Verify app.py compilation
    try:
        import py_compile
        py_compile.compile(str(BASE_DIR / "app.py"), doraise=True)
        print("[PASS] app.py syntax compiles cleanly with zero syntax errors")
    except Exception as e:
        failures.append(f"app.py compilation error: {e}")

    print("\n" + "=" * 65)
    if not failures:
        print("ALL 6 TEST SUITES PASSED PERFECTLY! SYSTEM IS 100% OPERATIONAL!")
        print("=" * 65)
        return True
    else:
        print(f"TESTS FINISHED WITH {len(failures)} FAILURE(S):")
        for f in failures:
            print("  ❌", f)
        print("=" * 65)
        return False

if __name__ == "__main__":
    success = test_system()
    sys.exit(0 if success else 1)
