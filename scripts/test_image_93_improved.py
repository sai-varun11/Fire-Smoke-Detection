from pathlib import Path
from PIL import Image
from ultralytics import YOLO

BASE_DIR = Path(__file__).resolve().parent.parent

original_ckpt = BASE_DIR / "weights" / "optimized_yolo11_best.pt"
improved_ckpt = BASE_DIR / "weights" / "yolo11_finetuned_best.pt"

m_orig = YOLO(str(original_ckpt))
m_imp = YOLO(str(improved_ckpt))

img_path = BASE_DIR / "data" / "raw" / "FIRE-SMOKE-DATASET" / "Test" / "Fire" / "image_93.jpg"
im = Image.open(img_path).convert("RGB")

print("=" * 70)
print(f"TESTING EXACT IMAGE: {img_path.name}")
print("=" * 70)

print("\n1. Original Checkpoint (optimized_yolo11_best.pt):")
res_orig = m_orig.predict(source=im, conf=0.25, verbose=False)[0]
for b in res_orig.boxes:
    cid = int(b.cls[0])
    cname = m_orig.names[cid]
    conf = float(b.conf[0])
    print(f"   -> [{cname.upper()}] Conf: {conf:.4f} ({conf*100:.2f}%) | Box: {[round(float(x), 1) for x in b.xyxy[0]]}")

print("\n2. Improved Checkpoint (yolo11_finetuned_best.pt):")
res_imp = m_imp.predict(source=im, conf=0.25, verbose=False)[0]
for b in res_imp.boxes:
    cid = int(b.cls[0])
    cname = m_imp.names[cid]
    conf = float(b.conf[0])
    print(f"   -> [{cname.upper()}] Conf: {conf:.4f} ({conf*100:.2f}%) | Box: {[round(float(x), 1) for x in b.xyxy[0]]}")

print("\nPredictions at conf >= 0.40 on Improved Checkpoint:")
res_imp40 = m_imp.predict(source=im, conf=0.40, verbose=False)[0]
for b in res_imp40.boxes:
    cid = int(b.cls[0])
    cname = m_imp.names[cid]
    conf = float(b.conf[0])
    print(f"   -> [{cname.upper()}] Conf: {conf:.4f} ({conf*100:.2f}%) | Box: {[round(float(x), 1) for x in b.xyxy[0]]}")
