from pathlib import Path
from PIL import Image
import numpy as np
from ultralytics import YOLO

BASE_DIR = Path(__file__).resolve().parent.parent
m = YOLO(str(BASE_DIR / "weights" / "optimized_yolo11_best.pt"))

img_path = BASE_DIR / "data" / "raw" / "FIRE-SMOKE-DATASET" / "Test" / "Fire" / "image_22.jpg"
pil_img = Image.open(img_path).convert("RGB")
np_rgb = np.array(pil_img)
np_bgr = np.array(pil_img)[..., ::-1]

print("=== Testing image_22.jpg with different input formats ===")

# 1. PIL Image directly
res_pil = m.predict(source=pil_img, conf=0.25, verbose=False)[0]
print(f"1. source=pil_img (PIL Image): {len(res_pil.boxes)} boxes")
for b in res_pil.boxes:
    print(f"   -> class {int(b.cls[0])} ({m.names[int(b.cls[0])]}), conf {float(b.conf[0])*100:.2f}%")

# 2. np.array(RGB) (CURRENT APP.PY IMPLEMENTATION)
res_nprgb = m.predict(source=np_rgb, conf=0.25, verbose=False)[0]
print(f"2. source=np_rgb (RGB NumPy array - current app.py): {len(res_nprgb.boxes)} boxes")
for b in res_nprgb.boxes:
    print(f"   -> class {int(b.cls[0])} ({m.names[int(b.cls[0])]}), conf {float(b.conf[0])*100:.2f}%")

# 3. np_bgr (BGR NumPy array)
res_npbgr = m.predict(source=np_bgr, conf=0.25, verbose=False)[0]
print(f"3. source=np_bgr (BGR NumPy array): {len(res_npbgr.boxes)} boxes")
for b in res_npbgr.boxes:
    print(f"   -> class {int(b.cls[0])} ({m.names[int(b.cls[0])]}), conf {float(b.conf[0])*100:.2f}%")

# 4. Same test on image_2.jpg
img_path2 = BASE_DIR / "data" / "raw" / "FIRE-SMOKE-DATASET" / "Test" / "Fire" / "image_2.jpg"
pil_img2 = Image.open(img_path2).convert("RGB")
print("\n=== Testing image_2.jpg ===")
res_pil2 = m.predict(source=pil_img2, conf=0.25, verbose=False)[0]
print(f"1. source=pil_img: {len(res_pil2.boxes)} boxes, conf: {[round(float(b.conf[0])*100, 2) for b in res_pil2.boxes]}")
res_nprgb2 = m.predict(source=np.array(pil_img2), conf=0.25, verbose=False)[0]
print(f"2. source=np_rgb:  {len(res_nprgb2.boxes)} boxes, conf: {[round(float(b.conf[0])*100, 2) for b in res_nprgb2.boxes]}")
