
import csv
import sys
from pathlib import Path

import torch
from PIL import Image

from data_utils import build_transform
from model import load_checkpoint


ROOT = Path(__file__).resolve().parent.parent
DATASET = ROOT / "raw_dataset"
CHECKPOINT = ROOT / "models" / "best_cnn.pth"
RESULTS = ROOT / "results"

IMAGE_SIZE = 128
DEVICE = "cpu"

CLASS_NAMES = ["Closed", "Open"]


def main():
    if not CHECKPOINT.exists():
        print("ERROR: Trained CNN checkpoint not found.")
        return

    transform = build_transform(IMAGE_SIZE, train=False)

    model, checkpoint = load_checkpoint(
        str(CHECKPOINT), device=DEVICE
    )
    model.eval()

    all_results = []
    suspicious_results = []

    total = 0
    errors = 0

    print("\nStarting dataset audit...")
    print("Model: Existing trained CNN")
    print("Device: CPU")
    print("Images: Open and Closed folders\n")

    with torch.no_grad():

        for folder_name in ["Open", "Closed"]:

            folder = DATASET / folder_name
            actual_label = folder_name

            images = sorted(folder.glob("*.png"))

            print(f"\nScanning {folder_name}: {len(images)} images")

            for index, image_path in enumerate(images, start=1):

                try:
                    image = Image.open(image_path).convert("RGB")
                    image_tensor = transform(image).unsqueeze(0)

                    output = model(image_tensor)
                    probabilities = torch.softmax(output, dim=1)[0]

                    predicted_index = probabilities.argmax().item()
                    predicted_label = CLASS_NAMES[predicted_index]
                    confidence = probabilities[predicted_index].item()

                    status = (
                        "AGREEMENT"
                        if predicted_label == actual_label
                        else "SUSPICIOUS"
                    )

                    row = {
                        "filename": image_path.name,
                        "path": str(image_path.relative_to(ROOT)),
                        "original_folder": actual_label,
                        "predicted_label": predicted_label,
                        "confidence": round(confidence * 100, 2),
                        "status": status
                    }

                    all_results.append(row)

                    if status == "SUSPICIOUS":
                        suspicious_results.append(row)

                    total += 1

                except Exception as error:
                    errors += 1
                    print(f"Could not process {image_path.name}: {error}")

                if index % 500 == 0:
                    print(
                        f"  Processed {index}/{len(images)} images"
                    )

    RESULTS.mkdir(exist_ok=True)

    all_file = RESULTS / "dataset_audit_all.csv"
    suspicious_file = RESULTS / "dataset_audit_suspicious.csv"

    columns = [
        "filename",
        "path",
        "original_folder",
        "predicted_label",
        "confidence",
        "status"
    ]

    for output_file, rows in [
        (all_file, all_results),
        (suspicious_file, suspicious_results)
    ]:

        with open(output_file, "w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=columns)
            writer.writeheader()
            writer.writerows(rows)

    print("\n========== AUDIT COMPLETE ==========")
    print(f"Images processed: {total}")
    print(f"Processing errors: {errors}")
    print(f"Agreement: {total - len(suspicious_results)}")
    print(f"Suspicious images: {len(suspicious_results)}")

    print(f"\nAll results: {all_file}")
    print(f"Suspicious results: {suspicious_file}")


if __name__ == "__main__":
    main()
