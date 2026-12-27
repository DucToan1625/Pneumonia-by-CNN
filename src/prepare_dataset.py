
from pathlib import Path
import shutil
import hashlib

from sklearn.model_selection import train_test_split

# ==========================================
# 1. CAU HINH DUONG DAN
# ==========================================

PROJECT_DIR = Path(__file__).resolve().parents[1]

SOURCE_DIR = PROJECT_DIR / "dataset" / "chest_xray"
OUTPUT_DIR = PROJECT_DIR / "dataset" / "chest_xray_split"

CLASSES = ["NORMAL", "PNEUMONIA"]

RANDOM_STATE = 42
VAL_RATIO = 0.175

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}


# ==========================================
# 2. LAY DANH SACH ANH
# ==========================================

def get_images(folder):
    return sorted([
        path for path in folder.iterdir()
        if path.is_file()
        and path.suffix.lower() in IMAGE_EXTENSIONS
    ])


# ==========================================
# 3. KIEM TRA ANH TRUNG LAP
# ==========================================

def calculate_hash(image_path):
    sha256 = hashlib.sha256()

    with open(image_path, "rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            sha256.update(chunk)

    return sha256.hexdigest()


def check_duplicates():
    print("\n========== KIEM TRA ANH TRUNG LAP ==========")

    hashes = {}

    for split in ["train", "val", "test"]:
        for label in CLASSES:
            folder = SOURCE_DIR / split / label

            for image_path in get_images(folder):
                image_hash = calculate_hash(image_path)

                if image_hash in hashes:
                    previous = hashes[image_hash]
                    if previous[0] != split:
                        print("Phat hien anh trung giua cac tap:")
                        print(previous[1])
                        print(image_path)
                        return False

                else:
                    hashes[image_hash] = (split, image_path)

    print("Khong phat hien anh trung lap chinh xac giua cac tap.")
    return True


# ==========================================
# 4. TAO THU MUC
# ==========================================

def create_directories():
    for split in ["train", "val", "test"]:
        for label in CLASSES:
            folder = OUTPUT_DIR / split / label
            folder.mkdir(parents=True, exist_ok=True)


# ==========================================
# 5. CHIA TRAIN VA VALIDATION
# ==========================================

def split_train_validation():
    for label in CLASSES:

        # Lay anh tu train va val goc
        images = (
            get_images(SOURCE_DIR / "train" / label)
            + get_images(SOURCE_DIR / "val" / label)
        )

        labels = [label] * len(images)

        train_images, val_images = train_test_split(
            images,
            test_size=VAL_RATIO,
            random_state=RANDOM_STATE,
            stratify=labels
        )

        # Sao chep anh train
        for image_path in train_images:
            destination = OUTPUT_DIR / "train" / label / image_path.name
            shutil.copy2(image_path, destination)

        # Sao chep anh validation
        for image_path in val_images:
            destination = OUTPUT_DIR / "val" / label / image_path.name
            shutil.copy2(image_path, destination)

        print(f"\nClass: {label}")
        print("Train:", len(train_images))
        print("Validation:", len(val_images))


# ==========================================
# 6. GIU NGUYEN TAP TEST
# ==========================================

def copy_test_dataset():
    for label in CLASSES:

        source_folder = SOURCE_DIR / "test" / label
        destination_folder = OUTPUT_DIR / "test" / label

        images = get_images(source_folder)

        for image_path in images:
            shutil.copy2(
                image_path,
                destination_folder / image_path.name
            )

        print(f"Test {label}: {len(images)} anh")


# ==========================================
# 7. KIEM TRA KET QUA
# ==========================================

def verify_dataset():
    print("\n========== KET QUA PHAN CHIA ==========")

    total = 0

    for split in ["train", "val", "test"]:

        split_total = 0

        for label in CLASSES:
            folder = OUTPUT_DIR / split / label
            count = len(get_images(folder))

            split_total += count

            print(f"{split:5s} | {label:10s} | {count:5d}")

        total += split_total
        print(f"Tong {split}: {split_total}")

    print("\nTong so anh:", total)
    print("Thu muc Dataset moi:", OUTPUT_DIR)


# ==========================================
# 8. CHUONG TRINH CHINH
# ==========================================

def main():

    print("=" * 55)
    print("CHUAN BI DATASET CHO MO HINH CNN")
    print("=" * 55)

    if not SOURCE_DIR.exists():
        raise FileNotFoundError(
            f"Khong tim thay Dataset goc: {SOURCE_DIR}"
        )

    if OUTPUT_DIR.exists() and any(OUTPUT_DIR.iterdir()):
        raise FileExistsError(
            "Thu muc chest_xray_split da co du lieu. "
            "Hay doi ten hoac xoa thu muc nay truoc khi chay lai."
        )

    # Kiem tra du lieu nguon
    for split in ["train", "val", "test"]:
        for label in CLASSES:
            folder = SOURCE_DIR / split / label

            if not folder.exists():
                raise FileNotFoundError(
                    f"Khong tim thay thu muc: {folder}"
                )

    # Kiem tra trung lap chinh xac
    if not check_duplicates():
        raise RuntimeError(
            "Co anh trung lap giua cac tap. "
            "Dung lai de kiem tra truoc khi chia du lieu."
        )

    create_directories()

    split_train_validation()
    copy_test_dataset()

    verify_dataset()

    print("\nHOAN THANH CHIA DATASET!")


if __name__ == "__main__":
    main()
