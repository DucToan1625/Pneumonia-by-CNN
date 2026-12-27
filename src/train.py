
import random
import copy

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
import torch.nn as nn

from torch.optim import Adam
from torch.optim.lr_scheduler import ReduceLROnPlateau
from tqdm import tqdm

from src.config import (
    MODEL_DIR,
    RESULTS_DIR,
    SEED,
    NUM_CLASSES
)
from src.dataset import get_dataloaders
from src.model import PneumoniaCNN


# ==========================================
# 1. CAU HINH HUAN LUYEN
# ==========================================

EPOCHS = 20
LEARNING_RATE = 0.001
PATIENCE = 5

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


# ==========================================
# 2. CO DINH RANDOM SEED
# ==========================================

def set_seed(seed=42):

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ==========================================
# 3. TINH CLASS WEIGHTS
# ==========================================

def calculate_class_weights(train_dataset):

    targets = torch.tensor(train_dataset.targets)

    class_counts = torch.bincount(
        targets,
        minlength=NUM_CLASSES
    ).float()

    if torch.any(class_counts == 0):
        raise ValueError("Co lop khong co du lieu Train.")

    total_samples = class_counts.sum()

    weights = total_samples / (
        NUM_CLASSES * class_counts
    )

    print("\n========== CLASS WEIGHTS ==========")

    for class_name, count, weight in zip(
        train_dataset.classes,
        class_counts,
        weights
    ):
        print(
            f"{class_name}: "
            f"{int(count.item())} anh | "
            f"Weight: {weight.item():.4f}"
        )

    return weights.to(DEVICE)


# ==========================================
# 4. HUAN LUYEN MOT EPOCH
# ==========================================

def train_one_epoch(model, loader, criterion, optimizer):

    model.train()

    running_loss = 0.0
    correct = 0
    total = 0

    progress = tqdm(
        loader,
        desc="Training",
        leave=False
    )

    for images, labels in progress:

        images = images.to(DEVICE)
        labels = labels.to(DEVICE)

        optimizer.zero_grad()

        outputs = model(images)

        loss = criterion(outputs, labels)

        loss.backward()

        optimizer.step()

        batch_size = labels.size(0)

        running_loss += loss.item() * batch_size

        predictions = torch.argmax(outputs, dim=1)

        correct += (predictions == labels).sum().item()
        total += batch_size

        progress.set_postfix(
            loss=f"{loss.item():.4f}"
        )

    epoch_loss = running_loss / total
    epoch_accuracy = correct / total

    return epoch_loss, epoch_accuracy


# ==========================================
# 5. DANH GIA TREN VALIDATION
# ==========================================

def validate_one_epoch(model, loader, criterion):

    model.eval()

    running_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():

        progress = tqdm(
            loader,
            desc="Validation",
            leave=False
        )

        for images, labels in progress:

            images = images.to(DEVICE)
            labels = labels.to(DEVICE)

            outputs = model(images)

            loss = criterion(outputs, labels)

            batch_size = labels.size(0)

            running_loss += loss.item() * batch_size

            predictions = torch.argmax(outputs, dim=1)

            correct += (predictions == labels).sum().item()
            total += batch_size

    epoch_loss = running_loss / total
    epoch_accuracy = correct / total

    return epoch_loss, epoch_accuracy


# ==========================================
# 6. VE BIEU DO HUAN LUYEN
# ==========================================

def save_training_plots(history):

    df = pd.DataFrame(history)

    df.to_csv(
        RESULTS_DIR / "training_history.csv",
        index=False
    )

    # Loss
    plt.figure(figsize=(9, 5))

    plt.plot(
        df["epoch"],
        df["train_loss"],
        label="Train Loss"
    )

    plt.plot(
        df["epoch"],
        df["val_loss"],
        label="Validation Loss"
    )

    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Training and Validation Loss")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        RESULTS_DIR / "loss_curve.png",
        dpi=150
    )

    plt.close()

    # Accuracy
    plt.figure(figsize=(9, 5))

    plt.plot(
        df["epoch"],
        df["train_accuracy"],
        label="Train Accuracy"
    )

    plt.plot(
        df["epoch"],
        df["val_accuracy"],
        label="Validation Accuracy"
    )

    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.title("Training and Validation Accuracy")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        RESULTS_DIR / "accuracy_curve.png",
        dpi=150
    )

    plt.close()

    print("\nDa luu cac bieu do huan luyen.")


# ==========================================
# 7. CHUONG TRINH HUAN LUYEN CHINH
# ==========================================

def main():

    set_seed(SEED)

    print("=" * 60)
    print("TRAINING PNEUMONIA CNN")
    print("=" * 60)

    print("Device:", DEVICE)

    # Load Dataset
    loaders = get_dataloaders()

    train_loader = loaders["train"]
    val_loader = loaders["val"]

    train_dataset = train_loader.dataset

    # Khoi tao mo hinh
    model = PneumoniaCNN(
        num_classes=NUM_CLASSES
    ).to(DEVICE)

    # Class Weights
    class_weights = calculate_class_weights(
        train_dataset
    )

    criterion = nn.CrossEntropyLoss(
        weight=class_weights
    )

    # Optimizer
    optimizer = Adam(
        model.parameters(),
        lr=LEARNING_RATE
    )

    # Learning Rate Scheduler
    scheduler = ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=0.5,
        patience=2
    )

    best_val_loss = float("inf")
    best_epoch = 0
    patience_counter = 0

    history = []

    best_model_path = MODEL_DIR / "best_model.pth"

    print("\nBat dau huan luyen...\n")

    # Training loop
    for epoch in range(1, EPOCHS + 1):

        print(f"\n========== EPOCH {epoch}/{EPOCHS} ==========")

        train_loss, train_accuracy = train_one_epoch(
            model,
            train_loader,
            criterion,
            optimizer
        )

        val_loss, val_accuracy = validate_one_epoch(
            model,
            val_loader,
            criterion
        )

        scheduler.step(val_loss)

        current_lr = optimizer.param_groups[0]["lr"]

        print(f"Train Loss:      {train_loss:.4f}")
        print(f"Train Accuracy:  {train_accuracy * 100:.2f}%")
        print(f"Val Loss:        {val_loss:.4f}")
        print(f"Val Accuracy:    {val_accuracy * 100:.2f}%")
        print(f"Learning Rate:   {current_lr:.6f}")

        history.append({
            "epoch": epoch,
            "train_loss": train_loss,
            "train_accuracy": train_accuracy,
            "val_loss": val_loss,
            "val_accuracy": val_accuracy,
            "learning_rate": current_lr
        })

        # Luu mo hinh tot nhat theo Validation Loss
        if val_loss < best_val_loss:

            best_val_loss = val_loss
            best_epoch = epoch
            patience_counter = 0

            checkpoint = {
                "epoch": epoch,
                "model_state_dict": copy.deepcopy(
                    model.state_dict()
                ),
                "optimizer_state_dict": optimizer.state_dict(),
                "val_loss": val_loss,
                "class_to_idx": train_dataset.class_to_idx,
                "class_names": train_dataset.classes
            }

            torch.save(
                checkpoint,
                best_model_path
            )

            print("Da luu mo hinh tot nhat!")

        else:

            patience_counter += 1

            print(
                f"Validation khong cai thien: "
                f"{patience_counter}/{PATIENCE}"
            )

        # Early stopping
        if patience_counter >= PATIENCE:

            print("\nEarly stopping!")
            break

    # Luu lich su huan luyen
    save_training_plots(history)

    print("\n" + "=" * 60)
    print("HOAN THANH HUAN LUYEN")
    print("=" * 60)

    print("Best Epoch:", best_epoch)
    print(f"Best Validation Loss: {best_val_loss:.4f}")
    print("Model:", best_model_path)

    print("\nKet qua da luu trong thu muc results/")


if __name__ == "__main__":
    main()
