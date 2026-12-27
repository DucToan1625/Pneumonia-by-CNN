
import json
import shutil
import numpy as np
import pandas as pd
import torch

from pathlib import Path
from src.config import MODEL_DIR, RESULTS_DIR, NUM_CLASSES
from src.dataset import get_dataloaders
from src.model import PneumoniaCNN


DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

MODEL_PATH = MODEL_DIR / "best_model.pth"
THRESHOLD_PATH = RESULTS_DIR / "best_threshold.json"

OUTPUT_DIR = RESULTS_DIR / "error_analysis"
FP_DIR = OUTPUT_DIR / "false_positive"
FN_DIR = OUTPUT_DIR / "false_negative"


def load_model():
    model = PneumoniaCNN(num_classes=NUM_CLASSES).to(DEVICE)

    try:
        checkpoint = torch.load(
            MODEL_PATH,
            map_location=DEVICE,
            weights_only=False
        )
    except TypeError:
        checkpoint = torch.load(
            MODEL_PATH,
            map_location=DEVICE
        )

    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    print("Checkpoint Epoch:", checkpoint["epoch"])
    print("Validation Loss:", checkpoint["val_loss"])

    return model


def load_threshold():
    with open(THRESHOLD_PATH, "r", encoding="utf-8") as file:
        data = json.load(file)

    threshold = float(data["threshold"])

    print("Threshold:", threshold)

    return threshold


def main():
    print("=" * 60)
    print("ERROR ANALYSIS - TEST DATASET")
    print("=" * 60)

    # Create output directories
    FP_DIR.mkdir(parents=True, exist_ok=True)
    FN_DIR.mkdir(parents=True, exist_ok=True)

    loaders = get_dataloaders()
    test_loader = loaders["test"]

    model = load_model()
    threshold = load_threshold()

    # Get image paths in the same order as the test DataLoader
    test_dataset = test_loader.dataset
    image_paths = [sample[0] for sample in test_dataset.samples]

    y_true = []
    y_prob = []

    # Predict
    with torch.no_grad():
        for images, labels in test_loader:
            images = images.to(DEVICE)

            outputs = model(images)
            probabilities = torch.softmax(outputs, dim=1)

            y_true.extend(labels.numpy())
            y_prob.extend(probabilities[:, 1].cpu().numpy())

    y_true = np.array(y_true)
    y_prob = np.array(y_prob)

    if len(image_paths) != len(y_true):
        raise ValueError(
            "So luong duong dan anh khong khop voi so du doan!"
        )

    # Apply threshold selected on Validation
    y_pred = (y_prob >= threshold).astype(int)

    class_names = ["NORMAL", "PNEUMONIA"]

    records = []

    for index in range(len(y_true)):
        true_label = int(y_true[index])
        predicted_label = int(y_pred[index])
        probability = float(y_prob[index])

        if predicted_label == true_label:
            error_type = "CORRECT"
        elif true_label == 0 and predicted_label == 1:
            error_type = "FALSE_POSITIVE"
        else:
            error_type = "FALSE_NEGATIVE"

        records.append({
            "image_path": str(image_paths[index]),
            "true_label": class_names[true_label],
            "predicted_label": class_names[predicted_label],
            "p_normal": 1.0 - probability,
            "p_pneumonia": probability,
            "threshold": threshold,
            "error_type": error_type
        })

        # Copy misclassified images
        if error_type == "FALSE_POSITIVE":
            destination_dir = FP_DIR
        elif error_type == "FALSE_NEGATIVE":
            destination_dir = FN_DIR
        else:
            continue

        source_path = Path(image_paths[index])

        destination_name = (
            f"{index:04d}_{source_path.name}"
        )

        shutil.copy2(
            source_path,
            destination_dir / destination_name
        )

    # Save all predictions
    df = pd.DataFrame(records)

    all_path = OUTPUT_DIR / "all_predictions.csv"
    df.to_csv(all_path, index=False, encoding="utf-8-sig")

    # Save misclassified images
    errors = df[df["error_type"] != "CORRECT"].copy()

    error_path = OUTPUT_DIR / "misclassified.csv"
    errors.to_csv(error_path, index=False, encoding="utf-8-sig")

    # Statistics
    false_positive = int(
        (df["error_type"] == "FALSE_POSITIVE").sum()
    )

    false_negative = int(
        (df["error_type"] == "FALSE_NEGATIVE").sum()
    )

    correct = int(
        (df["error_type"] == "CORRECT").sum()
    )

    print("\n========== ERROR ANALYSIS RESULTS ==========")
    print("Total test images:", len(df))
    print("Correct predictions:", correct)
    print("False Positive:", false_positive)
    print("False Negative:", false_negative)
    print("Total misclassified:", len(errors))

    print("\n========== OUTPUT FILES ==========")
    print("All predictions:", all_path)
    print("Misclassified:", error_path)
    print("False Positive images:", FP_DIR)
    print("False Negative images:", FN_DIR)

    print("\nERROR ANALYSIS COMPLETED!")


if __name__ == "__main__":
    main()
