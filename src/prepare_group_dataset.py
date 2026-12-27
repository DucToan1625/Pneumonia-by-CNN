
import hashlib
import re
import shutil

import pandas as pd

from pathlib import Path
from sklearn.model_selection import GroupShuffleSplit

from src.config import PROJECT_ROOT


SOURCE_DIR = PROJECT_ROOT / "dataset" / "chest_xray"

OUTPUT_DIR = (
    PROJECT_ROOT / "dataset" / "chest_xray_group_split"
)

RESULT_DIR = PROJECT_ROOT / "results" / "patient_leakage"

SPLITS = ["train", "val", "test"]
CLASSES = ["NORMAL", "PNEUMONIA"]

SEED = 42
TEST_RATIO = 0.15
VAL_RATIO = 0.15


def sha256_file(path):
    digest = hashlib.sha256()

    with open(path, "rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)

    return digest.hexdigest()


def extract_group_id(filename, class_name):
    name = Path(filename).stem

    if class_name == "PNEUMONIA":
        match = re.match(
            r"^(person\d+)_",
            name,
            flags=re.IGNORECASE
        )

        if not match:
            raise ValueError(
                f"Cannot extract PNEUMONIA group: {filename}"
            )

        return match.group(1).lower()

    if class_name == "NORMAL":
        match = re.match(
            r"^(NORMAL\d*-)?(IM-\d+)",
            name,
            flags=re.IGNORECASE
        )

        if match:
            prefix = match.group(1) or ""
            image_id = match.group(2)

            return (prefix + image_id).lower()

        raise ValueError(
            f"Cannot extract NORMAL group: {filename}"
        )

    raise ValueError(f"Unknown class: {class_name}")


def collect_images():
    records = []
    seen_hashes = {}

    for original_split in SPLITS:
        for class_name in CLASSES:

            folder = SOURCE_DIR / original_split / class_name

            if not folder.exists():
                raise FileNotFoundError(folder)

            for image_path in sorted(folder.iterdir()):

                if image_path.suffix.lower() not in [
                    ".jpg", ".jpeg", ".png"
                ]:
                    continue

                file_hash = sha256_file(image_path)

                if file_hash in seen_hashes:
                    print(
                        "DUPLICATE SKIPPED:",
                        image_path.name,
                        "matches",
                        seen_hashes[file_hash]
                    )
                    continue

                seen_hashes[file_hash] = image_path.name

                group_id = extract_group_id(
                    image_path.name,
                    class_name
                )

                records.append({
                    "filename": image_path.name,
                    "source_path": str(image_path),
                    "class_name": class_name,
                    "group_id": group_id,
                    "sha256": file_hash,
                    "original_split": original_split
                })

    return pd.DataFrame(records)


def split_one_class(class_df):
    groups = class_df["group_id"].values

    # First, reserve the test groups.
    first_split = GroupShuffleSplit(
        n_splits=1,
        test_size=TEST_RATIO,
        random_state=SEED
    )

    remaining_idx, test_idx = next(
        first_split.split(class_df, groups=groups)
    )

    remaining_df = class_df.iloc[remaining_idx].copy()
    test_df = class_df.iloc[test_idx].copy()

    # Then reserve validation groups from the remaining data.
    relative_val_ratio = VAL_RATIO / (1.0 - TEST_RATIO)

    second_split = GroupShuffleSplit(
        n_splits=1,
        test_size=relative_val_ratio,
        random_state=SEED
    )

    train_idx, val_idx = next(
        second_split.split(
            remaining_df,
            groups=remaining_df["group_id"].values
        )
    )

    train_df = remaining_df.iloc[train_idx].copy()
    val_df = remaining_df.iloc[val_idx].copy()

    train_df["new_split"] = "train"
    val_df["new_split"] = "val"
    test_df["new_split"] = "test"

    return pd.concat(
        [train_df, val_df, test_df],
        ignore_index=True
    )


def verify_group_separation(df):
    print("\n========== GROUP LEAKAGE VERIFICATION ==========")

    for group_id, group in df.groupby(
        ["class_name", "group_id"]
    ):
        split_count = group["new_split"].nunique()

        if split_count > 1:
            raise RuntimeError(
                f"Group leakage detected: {group_id}"
            )

    print("PASS: No group appears in multiple splits.")


def save_dataset(df):
    if OUTPUT_DIR.exists():
        raise FileExistsError(
            f"Output directory already exists: {OUTPUT_DIR}\n"
            "Rename or move it before running again. "
            "The script will not overwrite existing data."
        )

    for split in SPLITS:
        for class_name in CLASSES:
            (
                OUTPUT_DIR / split / class_name
            ).mkdir(parents=True, exist_ok=True)

    for _, row in df.iterrows():
        source = Path(row["source_path"])

        destination = (
            OUTPUT_DIR
            / row["new_split"]
            / row["class_name"]
            / row["filename"]
        )

        shutil.copy2(source, destination)

    manifest_path = RESULT_DIR / "group_split_manifest.csv"
    manifest_path.parent.mkdir(parents=True, exist_ok=True)

    df.to_csv(
        manifest_path,
        index=False,
        encoding="utf-8-sig"
    )

    print("\nManifest saved:", manifest_path)


def print_statistics(df):
    print("\n========== NEW DATASET STATISTICS ==========")

    summary = pd.crosstab(
        df["new_split"],
        df["class_name"]
    ).reindex(
        index=SPLITS,
        columns=CLASSES,
        fill_value=0
    )

    print(summary)

    print("\nTotal images:", len(df))

    print(
        "Unique groups:",
        df.groupby("class_name")["group_id"].nunique().to_dict()
    )

    print(
        "\nUnique group counts per split:"
    )

    for split in SPLITS:
        subset = df[df["new_split"] == split]

        print(
            split,
            subset.groupby("class_name")["group_id"]
            .nunique().to_dict()
        )


def main():
    print("=" * 65)
    print("PATIENT/GROUP-LEVEL DATASET PREPARATION")
    print("=" * 65)

    if not SOURCE_DIR.exists():
        raise FileNotFoundError(SOURCE_DIR)

    if OUTPUT_DIR.exists():
        raise FileExistsError(
            f"{OUTPUT_DIR} already exists. "
            "No files were changed."
        )

    df = collect_images()

    print("\nCollected images:", len(df))

    print(
        "\nOriginal image counts:\n",
        pd.crosstab(df["original_split"], df["class_name"])
    )

    split_frames = []

    for class_name in CLASSES:
        class_df = df[
            df["class_name"] == class_name
        ].reset_index(drop=True)

        print(
            f"\nSplitting {class_name}:",
            len(class_df),
            "images,",
            class_df["group_id"].nunique(),
            "groups"
        )

        split_frames.append(
            split_one_class(class_df)
        )

    result = pd.concat(
        split_frames,
        ignore_index=True
    )

    verify_group_separation(result)

    save_dataset(result)
    print_statistics(result)

    print("\nGROUP DATASET PREPARATION COMPLETED!")


if __name__ == "__main__":
    main()
