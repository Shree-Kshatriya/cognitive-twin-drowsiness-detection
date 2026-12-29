
import csv
from pathlib import Path

import torch
from PIL import Image

from data_utils import build_transform
from model import load_checkpoint

ROOT = Path(__file__).resolve().parents[1]
IMAGE_DIR = ROOT / "external_test" / "Partial"
CHECKPOINT = ROOT / "models" / "best_cnn.pth"
RESULTS_DIR = ROOT / "results"

IMAGE_SIZE = 128


def main():
    if not CHECKPOINT.exists():
        raise FileNotFoundError(f"Checkpoint not found: {CHECKPOINT}")

    if not IMAGE_DIR.exists():
        raise FileNotFoundError(f"Folder not found: {IMAGE_DIR}")

    image_files = [
        p for p in sorted(IMAGE_DIR.iterdir())
        if p.is_file() and p.suffix.lower() in
        [".png", ".jpg", ".jpeg", ".bmp", ".webp"]
    ]

    if not image_files:
        raise RuntimeError("No images found in the Partial folder.")

    transform = build_transform(IMAGE_SIZE, train=False)
    model, checkpoint = load_checkpoint(
        str(CHECKPOINT), device="cpu"
    )
    model.eval()

    RESULTS_DIR.mkdir(exist_ok=True)

    results = []
    counts = {"closed": 0, "open": 0}
    skipped = []

    with torch.no_grad():
        for image_path in image_files:
            try:
                image = Image.open(image_path).convert("RGB")
                tensor = transform(image).unsqueeze(0)

                output = model(tensor)
                probabilities = torch.softmax(output, dim=1)[0]

                closed_probability = probabilities[0].item()
                open_probability = probabilities[1].item()

                predicted = (
                    "open"
                    if open_probability > closed_probability
                    else "closed"
                )

                confidence = max(
                    closed_probability, open_probability
                )

                counts[predicted] += 1

                results.append({
                    "image": image_path.name,
                    "prediction": predicted,
                    "closed_probability": round(
                        closed_probability * 100, 2
                    ),
                    "open_probability": round(
                        open_probability * 100, 2
                    ),
                    "model_confidence": round(
                        confidence * 100, 2
                    ),
                })

                print(
                    f"{image_path.name}: "
                    f"Prediction={predicted.upper()}, "
                    f"Closed={closed_probability * 100:.2f}%, "
                    f"Open={open_probability * 100:.2f}%"
                )

            except Exception as error:
                skipped.append(image_path.name)
                print(f"Skipped {image_path.name}: {error}")

    output_file = RESULTS_DIR / "partial_test_results.csv"

    with open(output_file, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=[
                "image",
                "prediction",
                "closed_probability",
                "open_probability",
                "model_confidence",
            ],
        )
        writer.writeheader()
        writer.writerows(results)

    print("\n========== PARTIAL EYE TEST RESULTS ==========")
    print(f"Images processed: {len(results)}")
    print(f"Predicted as CLOSED: {counts['closed']}")
    print(f"Predicted as OPEN: {counts['open']}")
    print(f"Skipped images: {len(skipped)}")
    print(f"Results saved to: {output_file}")


if __name__ == "__main__":
    main()
