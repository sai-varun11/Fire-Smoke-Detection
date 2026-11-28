from pathlib import Path
from PIL import Image
from ultralytics import YOLO

BASE_DIR = Path(__file__).resolve().parent.parent
CKPT_PATH = BASE_DIR / "weights" / "optimized_yolo11_best.pt"
model = YOLO(str(CKPT_PATH))

search_dirs = [
    BASE_DIR / "data" / "raw" / "FIRE-SMOKE-DATASET" / "Test" / "Fire",
    BASE_DIR / "data" / "dataset" / "images" / "test",
    BASE_DIR / "data" / "dataset_optimized" / "images" / "test",
    BASE_DIR / "data" / "dataset_reduced" / "images" / "test"
]

all_images = []
for d in search_dirs:
    if d.exists():
        for f in d.glob("*.jpg"):
            if "fire" in f.name.lower() or "fire" in str(f).lower():
                all_images.append(f)

# Deduplicate by path
all_images = list(set(all_images))
print(f"Scanning {len(all_images)} fire images for predictions classified as smoke with conf near 0.45...")

found_matches = []
for p in all_images:
    try:
        pil_im = Image.open(p).convert("RGB")
        res = model.predict(source=pil_im, conf=0.10, verbose=False)[0]
        for b in res.boxes:
            cid = int(b.cls[0])
            cname = model.names[cid]
            cconf = float(b.conf[0])
            if cname == "smoke":
                found_matches.append((p, cconf, [round(float(x), 1) for x in b.xyxy[0]]))
                print(f"MATCH: {p.name} -> {cname} {cconf:.2f} ({cconf*100:.1f}%) | Path: {p}")
    except Exception as e:
        pass

print(f"\nTotal fire images predicted as smoke: {len(found_matches)}")
for m in sorted(found_matches, key=lambda x: abs(x[1] - 0.45)):
    print(f"  {m[0].name}: smoke {m[1]:.2f} (diff from 0.45: {abs(m[1]-0.45):.3f}) | Path: {m[0]}")
