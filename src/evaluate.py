
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import torch

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
    roc_auc_score,
    roc_curve
)

from src.config import (
    MODEL_DIR,
    RESULTS_DIR,
    NUM_CLASSES
)
from src.dataset import get_dataloaders
from src.model import PneumoniaCNN


# ==========================================
# 1. CAU HINH
# ==========================================

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

MODEL_PATH = MODEL_DIR / "best_model.pth"

CLASS_NAMES = ["NORMAL", "PNEUMONIA"]


# ==========================================
# 2. LOAD MO HINH TOT NHAT
# ==========================================

def load_model():

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Khong tim thay checkpoint: {MODEL_PATH}"
        )

    model = PneumoniaCNN(
        num_classes=NUM_CLASSES
    ).to(DEVICE)

    # Tuong thich cac phien ban PyTorch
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

    print("Da tai mo hinh thanh cong!")
    print("Best Epoch:", checkpoint["epoch"])
    print("Best Validation Loss:", checkpoint["val_loss"])

    return model


# ==========================================
# 3. DU DOAN TREN TAP TEST
# ==========================================

def predict_test(model, test_loader):

    all_labels = []
    all_predictions = []
    all_probabilities = []

    model.eval()

    with torch.no_grad():

        for images, labels in test_loader:

            images = images.to(DEVICE)

            outputs = model(images)

            probabilities = torch.softmax(
                outputs,
                dim=1
            )

            predictions = torch.argmax(
                probabilities,
                dim=1
            )

            all_labels.extend(labels.numpy())
            all_predictions.extend(
                predictions.cpu().numpy()
            )
            all_probabilities.extend(
                probabilities.cpu().numpy()
            )

    return (
        np.array(all_labels),
        np.array(all_predictions),
        np.array(all_probabilities)
    )


# ==========================================
# 4. TINH CAC CHI SO DANH GIA
# ==========================================

def calculate_metrics(y_true, y_pred, y_prob):

    accuracy = accuracy_score(
        y_true,
        y_pred
    )

    precision = precision_score(
        y_true,
        y_pred,
        pos_label=1,
        zero_division=0
    )

    recall = recall_score(
        y_true,
        y_pred,
        pos_label=1,
        zero_division=0
    )

    f1 = f1_score(
        y_true,
        y_pred,
        pos_label=1,
        zero_division=0
    )

    cm = confusion_matrix(
        y_true,
        y_pred,
        labels=[0, 1]
    )

    tn, fp, fn, tp = cm.ravel()

    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0

    auc = roc_auc_score(
        y_true,
        y_prob[:, 1]
    )

    metrics = {
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall_Sensitivity": recall,
        "Specificity": specificity,
        "F1_score": f1,
        "ROC_AUC": auc,
        "True_Negative": tn,
        "False_Positive": fp,
        "False_Negative": fn,
        "True_Positive": tp
    }

    print("\n========== TEST METRICS ==========")

    for name, value in metrics.items():

        if isinstance(value, (int, np.integer)):
            print(f"{name}: {value}")
        else:
            print(f"{name}: {value:.4f} ({value * 100:.2f}%)")

    return metrics, cm


# ==========================================
# 5. CLASSIFICATION REPORT
# ==========================================

def save_classification_report(y_true, y_pred):

    report = classification_report(
        y_true,
        y_pred,
        target_names=CLASS_NAMES,
        digits=4,
        zero_division=0
    )

    print("\n========== CLASSIFICATION REPORT ==========")
    print(report)

    report_dict = classification_report(
        y_true,
        y_pred,
        target_names=CLASS_NAMES,
        output_dict=True,
        zero_division=0
    )

    df = pd.DataFrame(report_dict).transpose()

    df.to_csv(
        RESULTS_DIR / "classification_report.csv"
    )

    return report


# ==========================================
# 6. VE CONFUSION MATRIX
# ==========================================

def plot_confusion_matrix(cm):

    plt.figure(figsize=(7, 6))

    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=CLASS_NAMES,
        yticklabels=CLASS_NAMES
    )

    plt.xlabel("Predicted Label")
    plt.ylabel("True Label")
    plt.title("Confusion Matrix - Test Dataset")

    plt.tight_layout()

    plt.savefig(
        RESULTS_DIR / "confusion_matrix.png",
        dpi=150
    )

    plt.close()


# ==========================================
# 7. VE ROC CURVE
# ==========================================

def plot_roc_curve(y_true, y_prob, auc):

    fpr, tpr, thresholds = roc_curve(
        y_true,
        y_prob[:, 1]
    )

    plt.figure(figsize=(7, 6))

    plt.plot(
        fpr,
        tpr,
        label=f"CNN (AUC = {auc:.4f})"
    )

    plt.plot(
        [0, 1],
        [0, 1],
        linestyle="--",
        label="Random Classifier"
    )

    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curve - Test Dataset")

    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        RESULTS_DIR / "roc_curve.png",
        dpi=150
    )

    plt.close()


# ==========================================
# 8. LUU KET QUA
# ==========================================

def save_metrics(metrics):

    df = pd.DataFrame(
        [metrics]
    )

    df.to_csv(
        RESULTS_DIR / "test_metrics.csv",
        index=False
    )

    print("\nDa luu test_metrics.csv")


# ==========================================
# 9. CHUONG TRINH CHINH
# ==========================================

def main():

    print("=" * 60)
    print("EVALUATE PNEUMONIA CNN ON TEST DATASET")
    print("=" * 60)

    print("Device:", DEVICE)

    # Load checkpoint
    model = load_model()

    # Load Test
    loaders = get_dataloaders()

    test_loader = loaders["test"]

    print("\nSo anh Test:", len(test_loader.dataset))

    # Du doan
    y_true, y_pred, y_prob = predict_test(
        model,
        test_loader
    )

    # Metrics
    metrics, cm = calculate_metrics(
        y_true,
        y_pred,
        y_prob
    )

    # Classification report
    save_classification_report(
        y_true,
        y_pred
    )

    # Confusion Matrix
    plot_confusion_matrix(cm)

    # ROC Curve
    plot_roc_curve(
        y_true,
        y_prob,
        metrics["ROC_AUC"]
    )

    # Save metrics
    save_metrics(metrics)

    print("\n" + "=" * 60)
    print("HOAN THANH DANH GIA TEST")
    print("=" * 60)

    print("Ket qua duoc luu trong:", RESULTS_DIR)


if __name__ == "__main__":
    main()
