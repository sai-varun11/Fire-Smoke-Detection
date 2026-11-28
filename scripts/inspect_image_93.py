import time
from pathlib import Path
from PIL import Image
from ultralytics import YOLO

BASE_DIR = Path(__file__).resolve().parent.parent
CKPT_PATH = BASE_DIR / "weights" / "optimized_yolo11_best.pt"
model = YOLO(str(CKPT_PATH))

test_candidates = [
    BASE_DIR / "data" / "raw" / "FIRE-SMOKE-DATASET" / "Test" / "Fire" / "image_93.jpg",
    BASE_DIR / "data" / "dataset" / "images" / "test" / "fire_test_00093.jpg",
    BASE_DIR / "data" / "dataset" / "images" / "test" / "fire_test_00089.jpg"
]

thresholds = [0.05, 0.15, 0.25, 0.40]

for p in test_candidates:
    if not p.exists():
        continue
    print("=" * 70)
    print(f"Inspecting candidate: {p.name}")
    print(f"Path: {p}")
    
    # Check corresponding label file if exists
    label_path = BASE_DIR / "data" / "dataset" / "labels" / "test" / f"{p.stem}.txt"
    if label_path.exists():
        with open(label_path) as lf:
            print(f"Ground Truth Label File ({label_path.name}): {lf.read().strip()}")
    else:
        print(f"Ground truth label file: None (Raw directory: {p.parent.name})")

    im = Image.open(p).convert("RGB")
    print(f"Image Resolution: {im.size[0]}x{im.size[1]} (mode={im.mode})")

    t0 = time.time()
    res = model.predict(source=im, conf=0.01, verbose=False)[0]
    lat_ms = (time.time() - t0) * 1000
    print(f"Inference latency: {lat_ms:.1f} ms")

    print("\nAll Raw Bounding Boxes (conf >= 0.01):")
    for idx, b in enumerate(res.boxes):
        cid = int(b.cls[0])
        cname = model.names[cid]
        cconf = float(b.conf[0])
        xyxy = [round(float(x), 1) for x in b.xyxy[0]]
        print(f"  [{idx+1}] Class: {cid} ({cname}) | Conf: {cconf:.4f} ({cconf*100:.2f}%) | Box: {xyxy}")

    print("\nPredictions at user requested thresholds:")
    for t in thresholds:
        res_t = model.predict(source=im, conf=t, verbose=False)[0]
        boxes_t = res_t.boxes
        print(f"  At threshold >= {t:.2f}: {len(boxes_t)} detection(s)")
        for b in boxes_t:
            cid = int(b.cls[0])
            cname = model.names[cid]
            cconf = float(b.conf[0])
            xyxy = [round(float(x), 1) for x in b.xyxy[0]]
            print(f"    -> Class: {cid} ({cname}) | Conf: {cconf:.4f} ({cconf*100:.2f}%) | Box: {xyxy}")
