
import json
import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt

from pathlib import Path
from PIL import Image

from src.config import MODEL_DIR, RESULTS_DIR, NUM_CLASSES
from src.dataset import get_dataloaders
from src.model import PneumoniaCNN


DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

MODEL_PATH = MODEL_DIR / "best_model.pth"
THRESHOLD_PATH = RESULTS_DIR / "best_threshold.json"

ERROR_DIR = RESULTS_DIR / "error_analysis"
CSV_PATH = ERROR_DIR / "misclassified.csv"

OUTPUT_DIR = ERROR_DIR / "gradcam"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

TOP_K = 5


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
        data = json.load(file)

    return float(data["threshold"])


def find_last_conv_layer(model):
    conv_layers = [
        (name, module)
        for name, module in model.named_modules()
        if isinstance(module, torch.nn.Conv2d)
    ]

    if not conv_layers:
        raise RuntimeError("Khong tim thay Conv2d trong model!")

    layer_name, layer = conv_layers[-1]

    print("Grad-CAM target layer:", layer_name)

    return layer


def generate_gradcam(model, target_layer, image_tensor):
    activations = {}

    def forward_hook(module, inputs, output):
        activations["features"] = output

    hook = target_layer.register_forward_hook(forward_hook)

    try:
        image_tensor = image_tensor.unsqueeze(0).to(DEVICE)

        model.zero_grad(set_to_none=True)

        # Enable gradient for Grad-CAM
        with torch.enable_grad():
            output = model(image_tensor)

            # Target class: PNEUMONIA (index 1)
            score = output[:, 1]

            feature_maps = activations["features"]

            gradients = torch.autograd.grad(
                outputs=score,
                inputs=feature_maps,
                retain_graph=False
            )[0]

            # Average gradients over spatial dimensions
            weights = gradients.mean(dim=(2, 3), keepdim=True)

            # Weighted sum of feature maps
            cam = (weights * feature_maps).sum(dim=1)

            cam = torch.relu(cam)

            cam = cam[0].detach().cpu().numpy()

            # Normalize heatmap
            cam_min = cam.min()
            cam_max = cam.max()

            if cam_max > cam_min:
                cam = (cam - cam_min) / (cam_max - cam_min)
            else:
                cam = np.zeros_like(cam)

        return cam, output.detach()

    finally:
        hook.remove()


def main():
    print("=" * 60)
    print("GRAD-CAM ANALYSIS - FALSE POSITIVE")
    print("=" * 60)

    if not CSV_PATH.exists():
        raise FileNotFoundError(f"Khong tim thay: {CSV_PATH}")

    df = pd.read_csv(CSV_PATH)

    # Select only False Positive samples
    fp_df = df[df["error_type"] == "FALSE_POSITIVE"].copy()

    if len(fp_df) == 0:
        raise RuntimeError("Khong co anh False Positive!")

    # Select top 5 highest pneumonia probabilities
    fp_df = fp_df.sort_values(
        "p_pneumonia",
        ascending=False
    ).head(TOP_K)

    loaders = get_dataloaders()
    test_dataset = loaders["test"].dataset

    model = load_model()
    threshold = load_threshold()

    target_layer = find_last_conv_layer(model)

    results = []

    fig, axes = plt.subplots(
        len(fp_df),
        2,
        figsize=(10, 4 * len(fp_df))
    )

    if len(fp_df) == 1:
        axes = np.expand_dims(axes, axis=0)

    for row, (_, sample) in enumerate(fp_df.iterrows()):
        image_path = Path(sample["image_path"])

        if not image_path.exists():
            raise FileNotFoundError(image_path)

        # Load and preprocess using test dataset transform
        original_image = test_dataset.loader(str(image_path))
        image_tensor = test_dataset.transform(original_image)

        # Generate Grad-CAM
        cam, output = generate_gradcam(
            model,
            target_layer,
            image_tensor
        )

        probabilities = torch.softmax(output, dim=1)[0]

        p_normal = probabilities[0].item()
        p_pneumonia = probabilities[1].item()

        predicted_label = (
            "PNEUMONIA"
            if p_pneumonia >= threshold
            else "NORMAL"
        )

        # Convert normalized tensor back to grayscale
        display_image = (
            image_tensor[0].numpy() * 0.5 + 0.5
        )

        display_image = np.clip(display_image, 0, 1)

        # Resize CAM to image dimensions
        cam_image = Image.fromarray(
            np.uint8(cam * 255)
        ).resize(
            (display_image.shape[1], display_image.shape[0]),
            Image.Resampling.BILINEAR
        )

        cam_resized = np.asarray(cam_image) / 255.0

        # Original image
        axes[row, 0].imshow(
            display_image,
            cmap="gray"
        )
        axes[row, 0].set_title(
            f"Original: {image_path.name}"
        )
        axes[row, 0].axis("off")

        # Grad-CAM overlay
        axes[row, 1].imshow(
            display_image,
            cmap="gray"
        )
        axes[row, 1].imshow(
            cam_resized,
            cmap="jet",
            alpha=0.45,
            vmin=0,
            vmax=1
        )

        axes[row, 1].set_title(
            f"Grad-CAM | P(PNEUMONIA)={p_pneumonia:.4f}"
        )
        axes[row, 1].axis("off")

        results.append({
            "image_path": str(image_path),
            "p_normal": p_normal,
            "p_pneumonia": p_pneumonia,
            "threshold": threshold,
            "predicted_label": predicted_label,
            "true_label": "NORMAL"
        })

        print(f"\nImage {row + 1}: {image_path.name}")
        print(f"P(NORMAL): {p_normal:.6f}")
        print(f"P(PNEUMONIA): {p_pneumonia:.6f}")
        print("Predicted:", predicted_label)

    plt.tight_layout()

    output_image = OUTPUT_DIR / "gradcam_false_positive_top5.png"

    plt.savefig(
        output_image,
        dpi=250,
        bbox_inches="tight"
    )

    plt.close()

    pd.DataFrame(results).to_csv(
        OUTPUT_DIR / "gradcam_predictions.csv",
        index=False,
        encoding="utf-8-sig"
    )

    print("\n========== COMPLETED ==========")
    print("Grad-CAM image:", output_image)
    print("Prediction details:", OUTPUT_DIR / "gradcam_predictions.csv")


if __name__ == "__main__":
    main()
