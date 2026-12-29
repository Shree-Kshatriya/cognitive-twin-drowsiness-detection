
import json
from pathlib import Path

import torch
from PIL import Image
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
)

from data_utils import build_transform
from model import load_checkpoint

ROOT = Path(__file__).resolve().parents[1]
TEST_DIR = ROOT / "external_test"
CHECKPOINT = ROOT / "models" / "best_cnn.pth"
RESULTS_DIR = ROOT / "results"

CLASS_NAMES = ["closed", "open"]
IMAGE_SIZE = 128

def main():
    RESULTS_DIR.mkdir(exist_ok=True)

    if not CHECKPOINT.exists():
        raise FileNotFoundError(f"Checkpoint not found: {CHECKPOINT}")

    transform = build_transform(IMAGE_SIZE, train=False)
    model, checkpoint = load_checkpoint(str(CHECKPOINT), device="cpu")
    model.eval()

    true_labels = []
    predictions = []
    skipped = []

    folder_mapping = {
        "Closed": 0,
        "Open": 1,
    }

    with torch.no_grad():
        for folder, true_label in folder_mapping.items():
            folder_path = TEST_DIR / folder

            if not folder_path.exists():
                print(f"Missing folder: {folder_path}")
                continue

            for image_path in sorted(folder_path.iterdir()):
                if not image_path.is_file():
                    continue

                try:
                    image = Image.open(image_path).convert("RGB")
                    image_tensor = transform(image).unsqueeze(0)

                    output = model(image_tensor)
                    predicted_label = output.argmax(dim=1).item()

                    true_labels.append(true_label)
                    predictions.append(predicted_label)

                    print(
                        f"{image_path.name}: "
                        f"Actual={CLASS_NAMES[true_label]}, "
                        f"Predicted={CLASS_NAMES[predicted_label]}"
                    )

                except Exception as error:
                    skipped.append(str(image_path))
                    print(f"Skipped {image_path.name}: {error}")

    if not true_labels:
        raise RuntimeError("No valid external test images were found.")

    accuracy = accuracy_score(true_labels, predictions)
    balanced_accuracy = balanced_accuracy_score(
        true_labels, predictions
    )
    matrix = confusion_matrix(
        true_labels, predictions, labels=[0, 1]
    )
    report = classification_report(
        true_labels,
        predictions,
        labels=[0, 1],
        target_names=CLASS_NAMES,
        zero_division=0,
        output_dict=True,
    )

    results = {
        "test_images": len(true_labels),
        "correct_predictions": int(
            sum(a == b for a, b in zip(true_labels, predictions))
        ),
        "accuracy": float(accuracy),
        "balanced_accuracy": float(balanced_accuracy),
        "confusion_matrix": matrix.tolist(),
        "classification_report": report,
        "skipped_images": skipped,
    }

    output_file = RESULTS_DIR / "external_test_results.json"
    with open(output_file, "w", encoding="utf-8") as file:
        json.dump(results, file, indent=4)

    print("\n========== EXTERNAL TEST RESULTS ==========")
    print(f"Images tested: {len(true_labels)}")
    print(f"Accuracy: {accuracy * 100:.2f}%")
    print(f"Balanced accuracy: {balanced_accuracy * 100:.2f}%")
    print("\nConfusion Matrix:")
    print(matrix)
    print("\nClassification Report:")
    print(classification_report(
        true_labels,
        predictions,
        labels=[0, 1],
        target_names=CLASS_NAMES,
        zero_division=0,
    ))
    print(f"Results saved to: {output_file}")

if __name__ == "__main__":
    main()
