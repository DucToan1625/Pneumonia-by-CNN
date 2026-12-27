
import json
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt

from pathlib import Path
from PIL import Image

from src.config import MODEL_DIR, RESULTS_DIR, NUM_CLASSES
from src.model import PneumoniaCNN


DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

CSV_PATH = RESULTS_DIR / "error_analysis" / "all_predictions.csv"
MODEL_PATH = MODEL_DIR / "best_model.pth"
THRESHOLD_PATH = RESULTS_DIR / "best_threshold.json"

OUTPUT_DIR = RESULTS_DIR / "error_analysis" / "gradcam_controls"

IMAGE_SIZE = 224
CLASS_NAMES = ["NORMAL", "PNEUMONIA"]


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

    return model


def load_threshold():
    with open(THRESHOLD_PATH, "r", encoding="utf-8") as file:
        return float(json.load(file)["threshold"])


def preprocess_image(image_path):
    image = Image.open(image_path).convert("L")
    image = image.resize(
        (IMAGE_SIZE, IMAGE_SIZE),
        Image.Resampling.BILINEAR
    )

    image_array = np.asarray(image, dtype=np.float32) / 255.0

    tensor = torch.from_numpy(image_array)
    tensor = tensor.unsqueeze(0).unsqueeze(0)

    # Same normalization as the dataset pipeline
    tensor = (tensor - 0.5) / 0.5

    return tensor.to(DEVICE), image_array


def generate_gradcam(model, image_tensor, target_layer, target_class):
    activations = {}

    def forward_hook(module, inputs, output):
        activations["features"] = output
        output.retain_grad()

    handle = target_layer.register_forward_hook(forward_hook)

    model.zero_grad(set_to_none=True)

    outputs = model(image_tensor)
    probabilities = torch.softmax(outputs, dim=1)

    score = outputs[0, target_class]
    score.backward()

    features = activations["features"]
    gradients = features.grad

    if gradients is None:
        handle.remove()
        raise RuntimeError("Khong lay duoc gradient cho Grad-CAM.")

    weights = gradients.mean(dim=(2, 3), keepdim=True)

    cam = (weights * features).sum(dim=1, keepdim=True)
    cam = F.relu(cam)

    cam = F.interpolate(
        cam,
        size=(IMAGE_SIZE, IMAGE_SIZE),
        mode="bilinear",
        align_corners=False
    )

    cam = cam[0, 0].detach().cpu().numpy()

    cam_min = cam.min()
    cam_max = cam.max()

    if cam_max > cam_min:
        cam = (cam - cam_min) / (cam_max - cam_min)
    else:
        cam = np.zeros_like(cam)

    handle.remove()

    return cam, probabilities[0].detach().cpu().numpy()


def save_contact_sheet(model, target_layer, samples, group_name, threshold):
    if samples.empty:
        print("No samples for:", group_name)
        return []

    rows = len(samples)

    fig, axes = plt.subplots(
        rows,
        3,
        figsize=(12, 4 * rows),
        squeeze=False
    )

    records = []

    for index, (_, row) in enumerate(samples.iterrows()):
        image_path = Path(row["image_path"])

        image_tensor, original = preprocess_image(image_path)

        true_label = int(CLASS_NAMES.index(row["true_label"]))

        with torch.no_grad():
            output = model(image_tensor)
            predicted_label = int(output.argmax(dim=1).item())

        # Explain the class predicted by the model.
        # For correctly classified samples, this is also the true class.
        target_class = predicted_label

        cam, probabilities = generate_gradcam(
            model,
            image_tensor,
            target_layer,
            target_class
        )

        predicted_probability = float(probabilities[target_class])

        axes[index, 0].imshow(original, cmap="gray")
        axes[index, 0].set_title(
            f"Original: {image_path.name}"
        )

        axes[index, 1].imshow(original, cmap="gray")
        axes[index, 1].imshow(
            cam,
            cmap="jet",
            alpha=0.45,
            vmin=0,
            vmax=1
        )
        axes[index, 1].set_title(
            f"Grad-CAM: {CLASS_NAMES[target_class]}"
        )

        axes[index, 2].imshow(cam, cmap="jet", vmin=0, vmax=1)
        axes[index, 2].set_title("Heatmap")

        for column in range(3):
            axes[index, column].axis("off")

        records.append({
            "image_path": str(image_path),
            "true_label": CLASS_NAMES[true_label],
            "predicted_label": CLASS_NAMES[predicted_label],
            "p_normal": float(probabilities[0]),
            "p_pneumonia": float(probabilities[1]),
            "explained_class": CLASS_NAMES[target_class],
            "explained_probability": predicted_probability,
            "threshold": threshold
        })

    plt.tight_layout()

    output_path = OUTPUT_DIR / f"{group_name}.png"

    plt.savefig(
        output_path,
        dpi=200,
        bbox_inches="tight"
    )

    plt.close(fig)

    print("Saved:", output_path)

    return records


def main():
    print("=" * 60)
    print("GRAD-CAM CONTROL GROUP ANALYSIS")
    print("=" * 60)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    threshold = load_threshold()
    model = load_model()

    # Target layer used in the previous Grad-CAM experiment
    target_layer = model.conv4[0]

    print("Grad-CAM target layer: conv4.0")
    print("Threshold:", threshold)

    df = pd.read_csv(CSV_PATH)

    # First five correctly classified NORMAL images
    normal_samples = df[
        (df["true_label"] == "NORMAL") &
        (df["predicted_label"] == "NORMAL")
    ].head(5)

    # First five correctly classified PNEUMONIA images
    pneumonia_samples = df[
        (df["true_label"] == "PNEUMONIA") &
        (df["predicted_label"] == "PNEUMONIA")
    ].head(5)

    print("\nNORMAL control images:", len(normal_samples))
    print("PNEUMONIA control images:", len(pneumonia_samples))

    records = []

    normal_records = save_contact_sheet(
        model,
        target_layer,
        normal_samples,
        "gradcam_correct_normal",
        threshold
    )

    pneumonia_records = save_contact_sheet(
        model,
        target_layer,
        pneumonia_samples,
        "gradcam_correct_pneumonia",
        threshold
    )

    if normal_records:
        records.extend(normal_records)

    if pneumonia_records:
        records.extend(pneumonia_records)

    if records:
        output_csv = OUTPUT_DIR / "control_predictions.csv"

        pd.DataFrame(records).to_csv(
            output_csv,
            index=False,
            encoding="utf-8-sig"
        )

        print("\nPrediction details:", output_csv)

    print("\nGRAD-CAM CONTROL ANALYSIS COMPLETED!")


if __name__ == "__main__":
    main()
