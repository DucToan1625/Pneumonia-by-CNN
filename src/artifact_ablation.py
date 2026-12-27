
import json
import numpy as np
import pandas as pd
import torch

from pathlib import Path
from PIL import Image, ImageFilter, ImageDraw

from src.config import MODEL_DIR, RESULTS_DIR, NUM_CLASSES
from src.model import PneumoniaCNN


DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

MODEL_PATH = MODEL_DIR / "best_model.pth"
CSV_PATH = RESULTS_DIR / "error_analysis" / "all_predictions.csv"
THRESHOLD_PATH = RESULTS_DIR / "best_threshold.json"

OUTPUT_DIR = RESULTS_DIR / "error_analysis" / "artifact_ablation"

IMAGE_SIZE = 224
BLUR_RADIUS = 12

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

    return image


def make_corner_mask(image):
    width, height = image.size

    mask = Image.new("L", image.size, 0)
    draw = ImageDraw.Draw(mask)

    # Exploratory mask for the upper-left corner marker
    draw.rectangle(
        (
            0,
            0,
            int(width * 0.25),
            int(height * 0.18)
        ),
        fill=255
    )

    return mask.filter(ImageFilter.GaussianBlur(radius=5))


def make_border_mask(image):
    width, height = image.size

    border_x = int(width * 0.05)
    border_y = int(height * 0.05)

    mask = Image.new("L", image.size, 0)
    draw = ImageDraw.Draw(mask)

    draw.rectangle(
        (0, 0, width, border_y),
        fill=255
    )

    draw.rectangle(
        (0, height - border_y, width, height),
        fill=255
    )

    draw.rectangle(
        (0, 0, border_x, height),
        fill=255
    )

    draw.rectangle(
        (width - border_x, 0, width, height),
        fill=255
    )

    return mask.filter(ImageFilter.GaussianBlur(radius=4))


def apply_blur_mask(image, mask):
    blurred = image.filter(
        ImageFilter.GaussianBlur(radius=BLUR_RADIUS)
    )

    return Image.composite(
        blurred,
        image,
        mask
    )


def image_to_tensor(image):
    array = np.asarray(image, dtype=np.float32) / 255.0

    tensor = torch.from_numpy(array)
    tensor = tensor.unsqueeze(0).unsqueeze(0)

    # Same normalization as the training pipeline
    tensor = (tensor - 0.5) / 0.5

    return tensor.to(DEVICE)


def predict_probability(model, image):
    tensor = image_to_tensor(image)

    with torch.no_grad():
        outputs = model(tensor)
        probabilities = torch.softmax(outputs, dim=1)

    return probabilities[0].cpu().numpy()


def select_samples(df):
    false_positive = df[
        (df["true_label"] == "NORMAL") &
        (df["error_type"] == "FALSE_POSITIVE")
    ].copy()

    false_positive = false_positive.sort_values(
        "p_pneumonia",
        ascending=False
    ).head(5)

    normal_correct = df[
        (df["true_label"] == "NORMAL") &
        (df["predicted_label"] == "NORMAL")
    ].head(5)

    pneumonia_correct = df[
        (df["true_label"] == "PNEUMONIA") &
        (df["predicted_label"] == "PNEUMONIA")
    ].head(5)

    return {
        "FALSE_POSITIVE": false_positive,
        "NORMAL_CORRECT": normal_correct,
        "PNEUMONIA_CORRECT": pneumonia_correct
    }


def run_ablation(model, samples, threshold):
    records = []

    for group_name, group in samples.items():

        print("\nGROUP:", group_name)
        print("Number of images:", len(group))

        for _, row in group.iterrows():

            image_path = Path(row["image_path"])
            original = preprocess_image(image_path)

            corner_mask = make_corner_mask(original)
            border_mask = make_border_mask(original)

            corner_image = apply_blur_mask(
                original,
                corner_mask
            )

            border_image = apply_blur_mask(
                original,
                border_mask
            )

            original_prob = predict_probability(
                model,
                original
            )

            corner_prob = predict_probability(
                model,
                corner_image
            )

            border_prob = predict_probability(
                model,
                border_image
            )

            variants = {
                "original": original_prob,
                "corner_mask": corner_prob,
                "border_mask": border_prob
            }

            result = {
                "image_path": str(image_path),
                "group": group_name,
                "true_label": row["true_label"],
                "threshold": threshold
            }

            for variant_name, probability in variants.items():

                p_normal = float(probability[0])
                p_pneumonia = float(probability[1])

                predicted = (
                    "PNEUMONIA"
                    if p_pneumonia >= threshold
                    else "NORMAL"
                )

                result[f"{variant_name}_p_normal"] = p_normal
                result[f"{variant_name}_p_pneumonia"] = p_pneumonia
                result[f"{variant_name}_prediction"] = predicted

            result["delta_corner_pneumonia"] = (
                result["corner_mask_p_pneumonia"] -
                result["original_p_pneumonia"]
            )

            result["delta_border_pneumonia"] = (
                result["border_mask_p_pneumonia"] -
                result["original_p_pneumonia"]
            )

            records.append(result)

            print("\nImage:", image_path.name)
            print(
                "Original P(PNEUMONIA):",
                f"{original_prob[1]:.6f}"
            )
            print(
                "Corner Mask P(PNEUMONIA):",
                f"{corner_prob[1]:.6f}"
            )
            print(
                "Border Mask P(PNEUMONIA):",
                f"{border_prob[1]:.6f}"
            )

    return pd.DataFrame(records)


def main():
    print("=" * 60)
    print("ARTIFACT ABLATION EXPERIMENT")
    print("=" * 60)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    threshold = load_threshold()
    model = load_model()

    df = pd.read_csv(CSV_PATH)
    samples = select_samples(df)

    for name, group in samples.items():
        if len(group) != 5:
            raise ValueError(
                f"Group {name} has {len(group)} images, expected 5."
            )

    print("\nThreshold:", threshold)

    results = run_ablation(
        model,
        samples,
        threshold
    )

    output_path = OUTPUT_DIR / "ablation_results.csv"

    results.to_csv(
        output_path,
        index=False,
        encoding="utf-8-sig"
    )

    print("\n========== SUMMARY ==========")

    summary = results.groupby("group")[
        [
            "original_p_pneumonia",
            "corner_mask_p_pneumonia",
            "border_mask_p_pneumonia"
        ]
    ].mean()

    print(summary.round(4))

    print("\nSaved:", output_path)
    print("\nARTIFACT ABLATION COMPLETED!")


if __name__ == "__main__":
    main()
