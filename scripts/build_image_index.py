import os
import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# Try multiple possible locations for the image directory
POSSIBLE_IMG_PATHS = [
    ROOT / "data" / "raw" / "images" / "Insurance-Fraud-Detection" / "Insurance-Fraud-Detection" / "train",
    ROOT / "data" / "raw" / "images" / "Insurance-Fraud-Detection" / "train",
    ROOT / "data" / "raw" / "images" / "train",
    Path("D:/PSG/Semester 5/Machine Learning/Project/fraud-mm/data/raw/images/Insurance-Fraud-Detection/Insurance-Fraud-Detection/train")
]

OUT_CSV = ROOT / "data" / "processed" / "image_index.csv"

def find_image_directory():
    """Find the image directory in possible locations"""
    for path in POSSIBLE_IMG_PATHS:
        if path.exists() and (path / "Fraud").exists() and (path / "Non-Fraud").exists():
            return path
    return None

CLASS_TO_LABEL = {
    "Fraud": 1,
    "Non-Fraud": 0,
}

def is_image(p: Path) -> bool:
    return p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

def main():
    # Find image directory
    IMG_ROOT = find_image_directory()
    if IMG_ROOT is None:
        print("Image directory not found in any of the expected locations:")
        for path in POSSIBLE_IMG_PATHS:
            print(f"  - {path}")
        raise FileNotFoundError("Please ensure the image directory with Fraud/ and Non-Fraud/ folders exists")
    
    print(f"Using image directory: {IMG_ROOT}")
    
    rows = []
    for cls in ["Fraud", "Non-Fraud"]:
        cls_dir = IMG_ROOT / cls
        if not cls_dir.exists():
            raise FileNotFoundError(f"Missing folder: {cls_dir}")
        
        image_count = 0
        for p in cls_dir.rglob("*"):
            if p.is_file() and is_image(p):
                rows.append({
                    "image_path": str(p.relative_to(ROOT)),  # store relative path from project root
                    "label_text": cls,
                    "label": CLASS_TO_LABEL[cls],
                    "filename": p.name
                })
                image_count += 1
        
        print(f"[INFO] Found {image_count} {cls} images")

    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["image_path","label_text","label","filename"])
        writer.writeheader()
        writer.writerows(rows)

    print(f"[OK] Wrote {len(rows)} rows to {OUT_CSV}")

if __name__ == "__main__":
    main()
