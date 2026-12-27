
from pathlib import Path
import json

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    roc_curve,
    classification_report,
)

from src.config import MODEL_DIR, RESULTS_DIR, NUM_CLASSES
from src.dataset import get_dataloaders
from src.model import PneumoniaCNN


# ============================================================
# 1. CONFIGURATION
# ============================================================

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

CHECKPOINT_PATH = Path(MODEL_DIR) / "group_split" / "best_model.pth"
OUTPUT_DIR = Path(RESULTS_DIR) / "group_split"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

CLASS_NAMES = ["NORMAL", "PNEUMONIA"]


# ============================================================
# 2. LOAD MODEL
# ============================================================

def load_model():
    if not CHECKPOINT_PATH.exists():
        raise FileNotFoundError(
            f"Checkpoint not found: {CHECKPOINT_PATH}"
        )

    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location=DEVICE,
        weights_only=False
    )

    model = PneumoniaCNN(num_classes=NUM_CLASSES)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(DEVICE)
    model.eval()

    print("Loaded checkpoint:", CHECKPOINT_PATH)
    print("Best epoch:", checkpoint["epoch"])
    print("Best validation loss:", checkpoint["best_val_loss"])

    return model


# ============================================================
# 3. PREDICTION
# ============================================================

@torch.no_grad()
def predict(model, loader):
    all_labels = []
    all_probabilities = []

    for images, labels in loader:
        images = images.to(DEVICE)

        outputs = model(images)
        probabilities = torch.softmax(outputs, dim=1)

        all_labels.extend(labels.numpy().tolist())
        all_probabilities.extend(
            probabilities[:, 1].cpu().numpy().tolist()
        )

    return (
        np.array(all_labels),
        np.array(all_probabilities)
    )


# ============================================================
# 4. METRICS
# ============================================================

def calculate_metrics(y_true, probabilities, threshold):
    predictions = (probabilities >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_true,
        predictions,
        labels=[0, 1]
    ).ravel()

    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0

    return {
        "threshold": float(threshold),
        "accuracy": float(accuracy_score(y_true, predictions)),
        "precision": float(
            precision_score(y_true, predictions, zero_division=0)
        ),
        "recall_sensitivity": float(
            recall_score(y_true, predictions, zero_division=0)
        ),
        "specificity": float(specificity),
        "f1_score": float(
            f1_score(y_true, predictions, zero_division=0)
        ),
        "roc_auc": float(
            roc_auc_score(y_true, probabilities)
        ),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


# ============================================================
# 5. MAIN
# ============================================================

def main():
    print("=" * 65)
    print("GROUP-BASED CNN - INDEPENDENT TEST EVALUATION")
    print("=" * 65)

    print("Device:", DEVICE)

    dataloaders = get_dataloaders()

    model = load_model()

    # Validation predictions: only used to select threshold
    print("\nPredicting validation set...")
    y_val, p_val = predict(model, dataloaders["val"])

    # Test predictions: independent final evaluation
    print("Predicting test set...")
    y_test, p_test = predict(model, dataloaders["test"])

    print("\nValidation images:", len(y_val))
    print("Test images:", len(y_test))

    # Select threshold by Youden's J on validation set
    fpr, tpr, thresholds = roc_curve(y_val, p_val)
    valid = np.isfinite(thresholds)

    best_index = np.argmax(
        (tpr - fpr)[valid]
    )

    optimal_threshold = float(thresholds[valid][best_index])

    print("\nValidation-selected threshold:", optimal_threshold)

    # Evaluate both thresholds on TEST
    results = {
        "threshold_0.5": calculate_metrics(
            y_test, p_test, 0.5
        ),
        "validation_youden_threshold": calculate_metrics(
            y_test, p_test, optimal_threshold
        )
    }

    # Print results
    for name, metrics in results.items():
        print("\n" + "=" * 65)
        print(name.upper())
        print("=" * 65)

        for key, value in metrics.items():
            print(f"{key}: {value}")

    # Classification report at default threshold
    predictions_05 = (p_test >= 0.5).astype(int)

    print("\nClassification report - threshold 0.5:")
    print(
        classification_report(
            y_test,
            predictions_05,
            target_names=CLASS_NAMES,
            zero_division=0
        )
    )

    # Save metrics
    output_json = OUTPUT_DIR / "test_metrics.json"

    with open(output_json, "w", encoding="utf-8") as file:
        json.dump(
            {
                "checkpoint": str(CHECKPOINT_PATH),
                "test_images": len(y_test),
                "validation_images": len(y_val),
                "validation_selected_threshold": optimal_threshold,
                "results": results,
            },
            file,
            indent=4
        )

    # Save individual predictions
    prediction_df = pd.DataFrame({
        "true_label": y_test,
        "true_class": [
            CLASS_NAMES[int(x)] for x in y_test
        ],
        "p_normal": 1 - p_test,
        "p_pneumonia": p_test,
        "prediction_0.5": predictions_05,
        "prediction_youden": (
            p_test >= optimal_threshold
        ).astype(int),
    })

    prediction_df.to_csv(
        OUTPUT_DIR / "test_predictions.csv",
        index=False,
        encoding="utf-8-sig"
    )

    print("\nSaved metrics:", output_json)
    print(
        "Saved predictions:",
        OUTPUT_DIR / "test_predictions.csv"
    )

    print("\nEVALUATION COMPLETED")


if __name__ == "__main__":
    main()
