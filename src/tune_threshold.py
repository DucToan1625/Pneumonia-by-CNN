
import json

import numpy as np
import torch

from sklearn.metrics import (
    roc_curve,
    confusion_matrix,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score
)

from src.config import MODEL_DIR, RESULTS_DIR, NUM_CLASSES
from src.dataset import get_dataloaders
from src.model import PneumoniaCNN


DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

MODEL_PATH = MODEL_DIR / "best_model.pth"


def load_model():

    model = PneumoniaCNN(
        num_classes=NUM_CLASSES
    ).to(DEVICE)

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

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model.eval()

    print("Checkpoint Epoch:", checkpoint["epoch"])
    print("Validation Loss:", checkpoint["val_loss"])

    return model


def get_validation_probabilities(model, loader):

    y_true = []
    y_prob = []

    with torch.no_grad():

        for images, labels in loader:

            images = images.to(DEVICE)

            outputs = model(images)

            probabilities = torch.softmax(
                outputs,
                dim=1
            )

            y_true.extend(labels.numpy())
            y_prob.extend(
                probabilities[:, 1].cpu().numpy()
            )

    return np.array(y_true), np.array(y_prob)


def main():

    print("=" * 55)
    print("THRESHOLD TUNING ON VALIDATION")
    print("=" * 55)

    loaders = get_dataloaders()

    model = load_model()

    y_true, y_prob = get_validation_probabilities(
        model,
        loaders["val"]
    )

    # Tinh ROC
    fpr, tpr, thresholds = roc_curve(
        y_true,
        y_prob
    )

    # Youden J
    youden_j = tpr - fpr

    # Loai bo nguong vo cuc neu co
    valid_indices = np.isfinite(thresholds)

    best_index = np.argmax(
        youden_j[valid_indices]
    )

    valid_thresholds = thresholds[valid_indices]
    best_threshold = float(
        valid_thresholds[best_index]
    )

    # Danh gia Validation tai nguong moi
    y_pred = (
        y_prob >= best_threshold
    ).astype(int)

    cm = confusion_matrix(
        y_true,
        y_pred,
        labels=[0, 1]
    )

    tn, fp, fn, tp = cm.ravel()

    specificity = tn / (tn + fp)
    sensitivity = recall_score(
        y_true,
        y_pred,
        zero_division=0
    )

    auc = roc_auc_score(
        y_true,
        y_prob
    )

    print("\n========== BEST THRESHOLD ==========")
    print(f"Threshold: {best_threshold:.4f}")
    print(f"Youden J: {youden_j[valid_indices][best_index]:.4f}")

    print("\n========== VALIDATION METRICS ==========")
    print(f"Accuracy: {accuracy_score(y_true, y_pred):.4f}")
    print(f"Precision: {precision_score(y_true, y_pred, zero_division=0):.4f}")
    print(f"Recall/Sensitivity: {sensitivity:.4f}")
    print(f"Specificity: {specificity:.4f}")
    print(f"F1-score: {f1_score(y_true, y_pred, zero_division=0):.4f}")
    print(f"ROC-AUC: {auc:.4f}")

    print("\nConfusion Matrix:")
    print(cm)

    # Luu nguong
    result = {
        "threshold": best_threshold,
        "selection_method": "Youden J",
        "validation_auc": float(auc),
        "validation_sensitivity": float(sensitivity),
        "validation_specificity": float(specificity)
    }

    output_path = RESULTS_DIR / "best_threshold.json"

    with open(output_path, "w", encoding="utf-8") as file:
        json.dump(
            result,
            file,
            indent=4,
            ensure_ascii=False
        )

    print("\nDa luu nguong tai:", output_path)
    print("\nTHRESHOLD TUNING COMPLETED!")


if __name__ == "__main__":
    main()
