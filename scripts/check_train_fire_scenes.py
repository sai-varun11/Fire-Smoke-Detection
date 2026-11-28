from pathlib import Path
from PIL import Image
import numpy as np

BASE_DIR = Path(__file__).resolve().parent.parent
train_fire_dir = BASE_DIR / "data" / "dataset_optimized" / "images" / "train"
fire_imgs = sorted(list(train_fire_dir.glob("fire_*.jpg")))

print(f"Total training fire images in dataset_optimized: {len(fire_imgs)}")
brightness_vals = []
for p in fire_imgs:
    im = Image.open(p).convert("L")
    mean_b = np.mean(np.array(im))
    brightness_vals.append(mean_b)

print(f"Mean brightness across 20 training fire images: {np.mean(brightness_vals):.1f}")
print("Dark images (mean brightness < 60):", sum(1 for b in brightness_vals if b < 60))

im93 = Image.open(BASE_DIR / "data" / "raw" / "FIRE-SMOKE-DATASET" / "Test" / "Fire" / "image_93.jpg").convert("L")
print(f"image_93.jpg mean brightness: {np.mean(np.array(im93)):.1f} (Very dark night background!)")
