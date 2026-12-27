
import argparse
from pathlib import Path

import torch
from PIL import Image
from torchvision import transforms

from src.config import NUM_CLASSES
from src.model import PneumoniaCNN


# ============================================================
# 1. CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

CHECKPOINT_PATH = (
    PROJECT_ROOT
    / "models"
    / "group_split"
    / "best_model.pth"
)

CLASS_NAMES = ["NORMAL", "PNEUMONIA"]
IMAGE_SIZE = 224
THRESHOLD = 0.5

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


# ============================================================
# 2. LOAD MODEL
# ============================================================

def load_model():

    if not CHECKPOINT_PATH.exists():
        raise FileNotFoundError(
            f"Khong tim thay checkpoint: {CHECKPOINT_PATH}"
        )

    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location=DEVICE,
        weights_only=False
    )

    model = PneumoniaCNN(
        num_classes=NUM_CLASSES
    ).to(DEVICE)

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model.eval()

    print("=" * 55)
    print("PNEUMONIA CNN - GROUP SPLIT MODEL")
    print("=" * 55)

    print("Checkpoint:", CHECKPOINT_PATH)
    print("Best epoch:", checkpoint["epoch"])
    print("Best validation loss:", checkpoint["best_val_loss"])
    print("Device:", DEVICE)

    return model


# ============================================================
# 3. IMAGE PREPROCESSING
# ============================================================

def preprocess_image(image_path):

    image_path = Path(image_path)

    if not image_path.exists():
        raise FileNotFoundError(
            f"Khong tim thay anh: {image_path}"
        )

    transform = transforms.Compose([
        transforms.Grayscale(num_output_channels=1),
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.5],
            std=[0.5]
        )
    ])

    image = Image.open(image_path).convert("RGB")

    tensor = transform(image).unsqueeze(0)

    return tensor.to(DEVICE)


# ============================================================
# 4. PREDICTION
# ============================================================

@torch.no_grad()
def predict(image_path):

    model = load_model()

    tensor = preprocess_image(image_path)

    outputs = model(tensor)

    probabilities = torch.softmax(
        outputs,
        dim=1
    )[0]

    p_normal = float(probabilities[0])
    p_pneumonia = float(probabilities[1])

    predicted_class = (
        1 if p_pneumonia >= THRESHOLD else 0
    )

    predicted_label = CLASS_NAMES[predicted_class]

    # Display result
    print("\n" + "=" * 55)
    print("PREDICTION RESULT")
    print("=" * 55)

    print("Image:", image_path)
    print("Threshold:", THRESHOLD)

    print("\nProbabilities:")
    print(f"NORMAL:     {p_normal:.6f}")
    print(f"PNEUMONIA:  {p_pneumonia:.6f}")

    print("\nPredicted class:", predicted_label)

    print("=" * 55)

    return {
        "predicted_class": predicted_label,
        "p_normal": p_normal,
        "p_pneumonia": p_pneumonia,
        "threshold": THRESHOLD
    }


# ============================================================
# 5. COMMAND LINE
# ============================================================

if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description="Pneumonia CNN prediction"
    )

    parser.add_argument(
        "--image_path",
        required=True,
        help="Path to chest X-ray image"
    )

    args = parser.parse_args()

    predict(args.image_path)
