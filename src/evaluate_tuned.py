
import json
import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report,
    ConfusionMatrixDisplay
)

from src.config import MODEL_DIR, RESULTS_DIR, NUM_CLASSES
from src.dataset import get_dataloaders
from src.model import PneumoniaCNN


DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

MODEL_PATH = MODEL_DIR / "best_model.pth"
THRESHOLD_PATH = RESULTS_DIR / "best_threshold.json"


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

    print("Threshold selected on Validation:", threshold)

    return threshold


def predict(model, loader):
    y_true = []
    y_prob = []

    with torch.no_grad():
        for images, labels in loader:
            images = images.to(DEVICE)

            outputs = model(images)
            probabilities = torch.softmax(outputs, dim=1)

            y_true.extend(labels.numpy())
            y_prob.extend(probabilities[:, 1].cpu().numpy())

    return np.array(y_true), np.array(y_prob)


def main():
    print("=" * 60)
    print("TEST EVALUATION WITH TUNED THRESHOLD")
    print("=" * 60)

    loaders = get_dataloaders()
    model = load_model()
    threshold = load_threshold()

    y_true, y_prob = predict(model, loaders["test"])

    # Apply the threshold selected on Validation
    y_pred = (y_prob >= threshold).astype(int)

    # Confusion matrix
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()

    # Metrics
    accuracy = accuracy_score(y_true, y_pred)
    precision = precision_score(y_true, y_pred, zero_division=0)
    recall = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
    auc = roc_auc_score(y_true, y_prob)

    print("\n========== TEST METRICS ==========")
    print(f"Threshold: {threshold:.4f}")
    print(f"Accuracy: {accuracy:.4f} ({accuracy * 100:.2f}%)")
    print(f"Precision: {precision:.4f}")
    print(f"Recall/Sensitivity: {recall:.4f}")
    print(f"Specificity: {specificity:.4f}")
    print(f"F1-score: {f1:.4f}")
    print(f"ROC-AUC: {auc:.4f}")

    print("\n========== CONFUSION MATRIX ==========")
    print(cm)

    print("\nTN:", tn)
    print("FP:", fp)
    print("FN:", fn)
    print("TP:", tp)

    # Classification report
    report = classification_report(
        y_true,
        y_pred,
        labels=[0, 1],
        target_names=["NORMAL", "PNEUMONIA"],
        output_dict=True,
        zero_division=0
    )

    print("\n========== CLASSIFICATION REPORT ==========")
    print(
        classification_report(
            y_true,
            y_pred,
            labels=[0, 1],
            target_names=["NORMAL", "PNEUMONIA"],
            zero_division=0
        )
    )

    # Save metrics
    metrics = {
        "threshold": threshold,
        "accuracy": accuracy,
        "precision": precision,
        "recall_sensitivity": recall,
        "specificity": specificity,
        "f1_score": f1,
        "roc_auc": auc,
        "true_negative": int(tn),
        "false_positive": int(fp),
        "false_negative": int(fn),
        "true_positive": int(tp)
    }

    pd.DataFrame([metrics]).to_csv(
        RESULTS_DIR / "test_metrics_tuned.csv",
        index=False
    )

    pd.DataFrame(report).transpose().to_csv(
        RESULTS_DIR / "classification_report_tuned.csv"
    )

    # Save confusion matrix image
    display = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=["NORMAL", "PNEUMONIA"]
    )

    display.plot(cmap="Blues", values_format="d")
    plt.title(f"Test Confusion Matrix (Threshold = {threshold:.4f})")
    plt.tight_layout()
    plt.savefig(
        RESULTS_DIR / "confusion_matrix_tuned.png",
        dpi=300
    )
    plt.close()

    print("\nSaved results:")
    print(RESULTS_DIR / "test_metrics_tuned.csv")
    print(RESULTS_DIR / "classification_report_tuned.csv")
    print(RESULTS_DIR / "confusion_matrix_tuned.png")

    print("\nTEST EVALUATION WITH TUNED THRESHOLD COMPLETED!")


if __name__ == "__main__":
    main()
