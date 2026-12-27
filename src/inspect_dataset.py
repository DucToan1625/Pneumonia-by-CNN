
from pathlib import Path
import pandas as pd
from PIL import Image

DATA_DIR = Path("dataset/chest_xray")

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}

def inspect_dataset():
    results = []

    for split in ["train", "val", "test"]:
        for label in ["NORMAL", "PNEUMONIA"]:

            folder = DATA_DIR / split / label

            if not folder.exists():
                print(f"[ERROR] Khong tim thay: {folder}")
                continue

            images = [
                p for p in folder.iterdir()
                if p.suffix.lower() in IMAGE_EXTENSIONS
            ]

            valid = 0
            invalid = 0

            for image_path in images:
                try:
                    with Image.open(image_path) as img:
                        img.verify()
                    valid += 1

                except Exception:
                    invalid += 1

            results.append({
                "Dataset": split,
                "Class": label,
                "Total": len(images),
                "Valid": valid,
                "Invalid": invalid
            })

    if not results:
        print("Khong tim thay du lieu!")
        return

    df = pd.DataFrame(results)

    print("\n===== DATASET STATISTICS =====")
    print(df.to_string(index=False))

    print("\n===== TOTAL IMAGES =====")
    print("Total:", df["Total"].sum())
    print("Valid:", df["Valid"].sum())
    print("Invalid:", df["Invalid"].sum())

    print("\n===== CLASS DISTRIBUTION =====")
    print(
        df.groupby("Class")["Total"]
        .sum()
        .to_string()
    )

    print("\nKiem tra Dataset hoan tat!")

if __name__ == "__main__":
    inspect_dataset()
