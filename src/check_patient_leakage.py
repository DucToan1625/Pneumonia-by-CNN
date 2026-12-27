
import re
import pandas as pd

from pathlib import Path
from collections import defaultdict

from src.config import DATA_DIR, RESULTS_DIR

SPLITS = ["train", "val", "test"]
CLASSES = ["NORMAL", "PNEUMONIA"]

OUTPUT_DIR = RESULTS_DIR / "patient_leakage"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def extract_patient_id(filename):
    """
    Extract a conservative patient/study identifier
    from the original Chest X-Ray dataset filename.

    PNEUMONIA:
        person100_bacteria_475.jpeg
        -> person100

    NORMAL:
        NORMAL2-IM-0198-0001.jpeg
        -> NORMAL2-IM-0198

        IM-0005-0001.jpeg
        -> IM-0005
    """

    name = Path(filename).stem

    pneumonia_match = re.match(
        r"^(person\d+)_",
        name,
        flags=re.IGNORECASE
    )

    if pneumonia_match:
        return pneumonia_match.group(1).lower()

    normal_match = re.match(
        r"^(NORMAL\d*-)?(IM-\d+)",
        name,
        flags=re.IGNORECASE
    )

    if normal_match:
        prefix = normal_match.group(1) or ""
        image_id = normal_match.group(2)

        return (prefix + image_id).lower()

    # Unknown filename format: do not silently merge files.
    return "UNKNOWN_" + name.lower()


def collect_dataset():
    records = []

    for split in SPLITS:
        for class_name in CLASSES:

            folder = DATA_DIR / split / class_name

            if not folder.exists():
                raise FileNotFoundError(
                    f"Missing directory: {folder}"
                )

            for image_path in folder.iterdir():

                if image_path.suffix.lower() not in [
                    ".jpg", ".jpeg", ".png"
                ]:
                    continue

                patient_id = extract_patient_id(
                    image_path.name
                )

                records.append({
                    "patient_id": patient_id,
                    "filename": image_path.name,
                    "class_name": class_name,
                    "split": split,
                    "image_path": str(image_path)
                })

    return pd.DataFrame(records)


def main():
    print("=" * 65)
    print("PATIENT-LEVEL DATA LEAKAGE CHECK")
    print("=" * 65)

    df = collect_dataset()

    print("\nTotal images:", len(df))

    print("\n========== IMAGE COUNTS ==========")

    print(
        pd.crosstab(
            df["split"],
            df["class_name"]
        )
    )

    print("\n========== PATIENT IDENTIFIERS ==========")

    print(
        "Unique filename-based IDs:",
        df["patient_id"].nunique()
    )

    print(
        "Unknown IDs:",
        df["patient_id"].str.startswith(
            "UNKNOWN_"
        ).sum()
    )

    patient_splits = (
        df.groupby("patient_id")["split"]
        .agg(lambda x: sorted(set(x)))
        .reset_index()
    )

    patient_splits["number_of_splits"] = (
        patient_splits["split"].apply(len)
    )

    leaked_patients = patient_splits[
        patient_splits["number_of_splits"] > 1
    ]

    print("\n========== LEAKAGE SUMMARY ==========")

    print(
        "IDs appearing in multiple splits:",
        len(leaked_patients)
    )

    print(
        "Images belonging to overlapping IDs:",
        df[
            df["patient_id"].isin(
                leaked_patients["patient_id"]
            )
        ].shape[0]
    )

    if len(leaked_patients) > 0:

        print("\nOverlapping identifiers:")
        print(leaked_patients.to_string(index=False))

        leaked_images = df[
            df["patient_id"].isin(
                leaked_patients["patient_id"]
            )
        ]

        leaked_images.to_csv(
            OUTPUT_DIR / "overlapping_images.csv",
            index=False,
            encoding="utf-8-sig"
        )

        leaked_patients.to_csv(
            OUTPUT_DIR / "overlapping_patients.csv",
            index=False,
            encoding="utf-8-sig"
        )

    else:
        print(
            "\nNo filename-based ID overlap detected."
        )

    df.to_csv(
        OUTPUT_DIR / "all_patient_ids.csv",
        index=False,
        encoding="utf-8-sig"
    )

    print("\n========== OUTPUT ==========")

    print(
        "Patient ID file:",
        OUTPUT_DIR / "all_patient_ids.csv"
    )

    print("\nPATIENT LEAKAGE CHECK COMPLETED!")


if __name__ == "__main__":
    main()
