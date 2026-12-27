
from pathlib import Path
import io

import torch
from PIL import Image, UnidentifiedImageError
from torchvision import transforms
from flask import Blueprint, render_template, request, jsonify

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

transform = transforms.Compose([
    transforms.Grayscale(num_output_channels=1),
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.5], std=[0.5])
])


# ============================================================
# 2. LOAD MODEL ONCE
# ============================================================

def load_model():

    if not CHECKPOINT_PATH.exists():
        raise FileNotFoundError(
            f"Không tìm thấy checkpoint: {CHECKPOINT_PATH}"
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
    print("PNEUMONIA CNN - FLASK WEB DEMO")
    print("=" * 55)
    print("Checkpoint:", CHECKPOINT_PATH)
    print("Best epoch:", checkpoint["epoch"])
    print("Device:", DEVICE)
    print("=" * 55)

    return model


model = load_model()


# ============================================================
# 3. FLASK ROUTES
# ============================================================

main = Blueprint("main", __name__)


@main.route("/")
def index():
    return render_template("index.html")


@main.route("/predict", methods=["POST"])
def predict():

    if "image" not in request.files:
        return jsonify({
            "error": "Vui lòng tải lên ảnh X-quang."
        }), 400

    file = request.files["image"]

    if file.filename == "":
        return jsonify({
            "error": "Chưa chọn ảnh."
        }), 400

    try:
        image = Image.open(io.BytesIO(file.read()))
        image = image.convert("RGB")

        tensor = transform(image).unsqueeze(0).to(DEVICE)

        with torch.no_grad():
            outputs = model(tensor)

            probabilities = torch.softmax(
                outputs,
                dim=1
            )[0]

        p_normal = float(probabilities[0].item())
        p_pneumonia = float(probabilities[1].item())

        predicted_class = (
            1 if p_pneumonia >= THRESHOLD else 0
        )

        return jsonify({
            "predicted_class": CLASS_NAMES[predicted_class],
            "p_normal": p_normal,
            "p_pneumonia": p_pneumonia,
            "threshold": THRESHOLD,
            "device": str(DEVICE)
        })

    except UnidentifiedImageError:
        return jsonify({
            "error": "Tệp tải lên không phải ảnh hợp lệ."
        }), 400

    except Exception as error:
        return jsonify({
            "error": f"Không thể xử lý ảnh: {str(error)}"
        }), 500
