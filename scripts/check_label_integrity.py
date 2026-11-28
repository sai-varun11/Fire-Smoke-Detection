import yaml
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

def check_annotations(label_dir):
    p = Path(label_dir)
    if not p.exists():
        return
    txt_files = list(p.glob("*.txt"))
    print(f"\nChecking {len(txt_files)} label files in {p}:")
    
    class_counts = {}
    mismatches = []
    
    for f in txt_files:
        with open(f) as fp:
            lines = [l.strip() for l in fp if l.strip()]
        if not lines:
            class_counts["empty_background"] = class_counts.get("empty_background", 0) + 1
            if "fire" in f.name or "smoke" in f.name:
                mismatches.append(f"{f.name} is empty but has fire/smoke in filename")
            continue
            
        for line in lines:
            parts = line.split()
            cid = int(parts[0])
            class_counts[cid] = class_counts.get(cid, 0) + 1
            
            # Check name consistency
            if "fire_" in f.name and cid != 0:
                mismatches.append(f"INCONSISTENCY: {f.name} contains class_id {cid} (expected 0 for fire)")
            elif "smoke_" in f.name and cid != 1:
                mismatches.append(f"INCONSISTENCY: {f.name} contains class_id {cid} (expected 1 for smoke)")
            elif "neutral_" in f.name and cid in (0, 1):
                mismatches.append(f"INCONSISTENCY: {f.name} contains class_id {cid} (expected empty for neutral)")

    print(f"  Class counts: {class_counts}")
    if mismatches:
        print(f"  Found {len(mismatches)} inconsistencies:")
        for m in mismatches[:10]:
            print(f"    - {m}")
    else:
        print("  Zero filename-to-class-id mismatches found in this directory.")

print("=== CHECKING DATASET_OPTIMIZED LABELS ===")
for split in ["train", "val", "test"]:
    check_annotations(BASE_DIR / "data" / "dataset_optimized" / "labels" / split)

print("\n=== CHECKING LEGACY DATASET LABELS ===")
for split in ["train", "val", "test"]:
    check_annotations(BASE_DIR / "data" / "dataset" / "labels" / split)
