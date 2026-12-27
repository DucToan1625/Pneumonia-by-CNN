
from pathlib import Path
import copy
import json
import random

import numpy as np
import torch
import torch.nn as nn
from torch.optim import Adam
from torch.optim.lr_scheduler import ReduceLROnPlateau
from tqdm import tqdm

from src.config import (
    MODEL_DIR,
    RESULTS_DIR,
    NUM_CLASSES,
    SEED,
)
from src.dataset import get_dataloaders
from src.model import PneumoniaCNN


# ============================================================
# 1. REPRODUCIBILITY
# ============================================================

def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ============================================================
# 2. CONFIGURATION
# ============================================================

EPOCHS = 20
LEARNING_RATE = 0.001
PATIENCE = 5

GROUP_MODEL_DIR = Path(MODEL_DIR) / "group_split"
GROUP_RESULTS_DIR = Path(RESULTS_DIR) / "group_split"

GROUP_MODEL_DIR.mkdir(parents=True, exist_ok=True)
GROUP_RESULTS_DIR.mkdir(parents=True, exist_ok=True)

CHECKPOINT_PATH = GROUP_MODEL_DIR / "best_model.pth"
HISTORY_PATH = GROUP_RESULTS_DIR / "training_history.json"

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


# ============================================================
# 3. TRAINING FUNCTION
# ============================================================

def train_one_epoch(model, loader, criterion, optimizer):
    model.train()

    running_loss = 0.0
    correct = 0
    total = 0

    progress = tqdm(loader, desc="Training", leave=False)

    for images, labels in progress:
        images = images.to(DEVICE)
        labels = labels.to(DEVICE)

        optimizer.zero_grad()

        outputs = model(images)
        loss = criterion(outputs, labels)

        loss.backward()
        optimizer.step()

        running_loss += loss.item() * images.size(0)

        predictions = outputs.argmax(dim=1)
        correct += (predictions == labels).sum().item()
        total += labels.size(0)

        progress.set_postfix(loss=loss.item())

    epoch_loss = running_loss / total
    epoch_accuracy = correct / total

    return epoch_loss, epoch_accuracy


# ============================================================
# 4. VALIDATION FUNCTION
# ============================================================

@torch.no_grad()
def validate(model, loader, criterion):
    model.eval()

    running_loss = 0.0
    correct = 0
    total = 0

    for images, labels in tqdm(
        loader, desc="Validation", leave=False
    ):
        images = images.to(DEVICE)
        labels = labels.to(DEVICE)

        outputs = model(images)
        loss = criterion(outputs, labels)

        running_loss += loss.item() * images.size(0)

        predictions = outputs.argmax(dim=1)
        correct += (predictions == labels).sum().item()
        total += labels.size(0)

    val_loss = running_loss / total
    val_accuracy = correct / total

    return val_loss, val_accuracy


# ============================================================
# 5. MAIN
# ============================================================

def main():
    set_seed(SEED)

    print("=" * 65)
    print("CNN TRAINING - GROUP-BASED DATASET")
    print("=" * 65)

    print("Device:", DEVICE)
    print("Epochs:", EPOCHS)
    print("Learning rate:", LEARNING_RATE)
    print("Early stopping patience:", PATIENCE)
    print("Checkpoint:", CHECKPOINT_PATH)

    # Load data
    dataloaders = get_dataloaders()

    train_loader = dataloaders["train"]
    val_loader = dataloaders["val"]

    # Build model
    model = PneumoniaCNN(num_classes=NUM_CLASSES)
    model = model.to(DEVICE)

    print("\nModel parameters:",
          sum(p.numel() for p in model.parameters()))

    # Class weights calculated from training set only
    class_counts = torch.zeros(NUM_CLASSES)

    for _, labels in train_loader:
        for class_id in range(NUM_CLASSES):
            class_counts[class_id] += (
                labels == class_id
            ).sum().item()

    class_weights = (
        class_counts.sum() /
        (NUM_CLASSES * class_counts)
    )

    class_weights = class_weights.to(DEVICE)

    print("\nClass counts:", class_counts.tolist())
    print("Class weights:", class_weights.tolist())

    criterion = nn.CrossEntropyLoss(
        weight=class_weights
    )

    optimizer = Adam(
        model.parameters(),
        lr=LEARNING_RATE
    )

    scheduler = ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=0.5,
        patience=2
    )

    best_val_loss = float("inf")
    best_epoch = 0
    epochs_without_improvement = 0

    history = []

    # Training loop
    for epoch in range(1, EPOCHS + 1):
        print("\n" + "=" * 65)
        print(f"EPOCH {epoch}/{EPOCHS}")
        print("=" * 65)

        train_loss, train_acc = train_one_epoch(
            model,
            train_loader,
            criterion,
            optimizer
        )

        val_loss, val_acc = validate(
            model,
            val_loader,
            criterion
        )

        scheduler.step(val_loss)

        current_lr = optimizer.param_groups[0]["lr"]

        record = {
            "epoch": epoch,
            "train_loss": train_loss,
            "train_accuracy": train_acc,
            "val_loss": val_loss,
            "val_accuracy": val_acc,
            "learning_rate": current_lr
        }

        history.append(record)

        print(f"Train Loss: {train_loss:.6f}")
        print(f"Train Accuracy: {train_acc:.4f}")
        print(f"Validation Loss: {val_loss:.6f}")
        print(f"Validation Accuracy: {val_acc:.4f}")
        print(f"Learning Rate: {current_lr:.8f}")

        # Save best model using validation loss
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_epoch = epoch
            epochs_without_improvement = 0

            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "best_val_loss": best_val_loss,
                    "class_weights": class_weights.cpu(),
                    "seed": SEED,
                },
                CHECKPOINT_PATH
            )

            print("Saved new best checkpoint.")

        else:
            epochs_without_improvement += 1
            print(
                "No improvement:",
                epochs_without_improvement,
                "/",
                PATIENCE
            )

        if epochs_without_improvement >= PATIENCE:
            print("\nEARLY STOPPING!")
            break

    # Save training history
    with open(HISTORY_PATH, "w", encoding="utf-8") as file:
        json.dump(history, file, indent=4)

    print("\n" + "=" * 65)
    print("TRAINING COMPLETED")
    print("=" * 65)

    print("Best Epoch:", best_epoch)
    print("Best Validation Loss:", best_val_loss)
    print("Checkpoint:", CHECKPOINT_PATH)
    print("History:", HISTORY_PATH)


if __name__ == "__main__":
    main()
